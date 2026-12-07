# OCR 子系统

OCR（光学字符识别）在知识库里有三个用途：把业务文档里的截图变成可检索正文；
把用户现场提供的报错截图转成文本再走签名检索（请求期 `/ocr`）；以及给主 OCR
结果做第二意见复核。这页说明引擎怎么选、复核怎么走，以及独立服务与并行流水
的设计。

## 引擎选择（provider）

OCR 引擎可插拔，由 images 来源的 `ocr_provider` 字段决定：

| provider | 形态 | 置信度来源 |
|---|---|---|
| `api` + mode `custom` | 外部 HTTP 服务，`POST {ocr_api_base}/ocr`，收 base64 图片返回 `{text, confidence}` | 服务端返回 |
| `api` + mode `openai` | OpenAI 兼容视觉模型（vLLM 部署的 paddleocr-vl / DeepSeek-OCR 等），置信度取响应 logprobs | 模型 |
| `paddle` | 本地 PaddleOCR（仅在构建期可用，不进服务端） | 引擎逐行平均 |
| `none` | 占位，跳过 OCR | 无 |
| `ask` | 默认值：有 api_base 走 api，否则交互询问 | — |

置信度遵守"单一来源"原则：一份结果只用一个来源的分数，不做多源融合或启发式
二次打分，保证回溯时能说清分数出处。置信度达到 `ocr_min_confidence`（默认 0.6）
的文本注入正文参与检索；低置信或自报异常的只留签名线索并进审核队列。

## 独立 PP-OCR 服务

Paddle 全家桶（paddlepaddle/paddleocr/opencv）与知识库主链路的依赖互斥：paddle
链要求 numpy<2，lancedb 链要求 numpy>=2。容器化部署把这个冲突拆成两个镜像解决——
主镜像零 paddle 依赖，PP-OCR 独立成一个 FastAPI 服务（`docker/ppocr/`）。

服务实现 custom 协议（与上表第一行一致），kb 侧用两个字段接线：

- `ocr_api_base` 指向它：把它当主 OCR 用（CPU，速度一般，适合没有 GPU 视觉模型
  的环境）；
- `ocr_pp_base` 指向它：把它当第二意见复核用（与 vLLM 视觉主引擎搭配，全栈
  compose 的默认形态，见 [deployment.md](deployment.md)）。

第二意见复核的判定：PP 对低置信结果重新识别，与主结果做归一化文本比对。一致度
达到 `ocr_cross_threshold`（默认 0.85）的自动翻案采纳，不再进人工队列；有分歧
的进审核队列做三选一（采纳主结果/采纳 PP/手工编辑）。高置信结果不受影响——
PP 不审版面，对侧栏、目录类取舍的分歧是预期误报。复核结果按图片 sha256 与引擎
指纹幂等缓存，人工审评锁定（sha256 主键）优先于任何引擎重跑。

设置 `ocr_pp_base` 后，kb 主进程对 PP 的调用走 HTTP，天然带超时；历史上
"独立 venv + 子进程管道"的隔离方式（`ocr_pp_python`）仍保留，供不用容器时选用。

## 并行流水

入库期 OCR 的逐图处理是易并行结构（每图独立缓存文件，无共享写），当前的并行
空间分两层：

- **服务端并行**：ppocr 容器用 `--workers N` 起 N 个 worker 进程，每个进程独立
  一份引擎与模型内存（每份约 200~400MB），吞吐近似线性扩展。引擎冷启动约 10 秒
  （首次请求或启动预热时付一次）；单图推理约 1~2 秒，700 张图单 worker 约 20
  分钟，4 worker 约 5 分钟。进程内推理串行（paddle 引擎非线程安全），并行只靠
  多进程。
- **客户端并行**（规划中）：kb 侧 ImageSource 目前逐张串行调用，改成线程池并发
  可以把网络等待与 CPU 推理重叠起来。尚未实施的原因是 provider 回退状态机
  （API 失败询问本地、切 provider）与限流语义需要先重新设计，避免首轮全量重算
  时打挂外部 OCR 服务。实施前，服务端多 worker 已能覆盖绝大多数吞吐需求。

主 OCR 走 vLLM 视觉模型时，批量吞吐由 vLLM 的持续批处理承担，kb 侧的
`ocr_timeout` 建议 300 秒（大图与密集图实测会超 60 秒默认值）。

## 请求期通路

AI 助手在用户贴截图时调用 `client.py ocr <图片路径>`，走检索 API 的 `POST /ocr`：
图片以 base64 直传 OCR 服务，返回文本与报错签名后继续 signature/search 流程。
这条通路只读、不落盘、不审计，要求服务端 `ocr_provider=api`；OCR 服务不可用时
返回 503 并说明原因，不静默降级——调用方应如实告知用户改用文字粘贴。
