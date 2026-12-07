# 快速开始

本文带你从零把 vllm-kb 跑起来，直到能向 AI 助手提问故障问题。整个过程只依赖 Docker，
不在裸机上安装 Python 环境——知识库组件之间的依赖冲突（paddle 与 lancedb 对 numpy
版本的要求相反）统一由容器隔离解决。

部署完成后的日常操作见[运维手册](operations.md)，各组件的原理见
[wiki](wiki/index.md)。

## 准备

你需要：

- 一台 Linux 主机（x86_64 或 aarch64），装好 Docker 与 compose v2 插件。磁盘留给
  数据至少 6GB（全量构建约 4~6GB）。
- 一个 GitHub token（用于采集 issues/PRs），在 GitHub 设置里生成即可。
- 一个向量嵌入服务：OpenAI 兼容的 `/v1/embeddings` 端点和它的 API key。可以是
  部署在其他服务器上的 vLLM（推荐 bge-m3 模型），也可以是商业 API。全栈部署会
  在本机栈内启动一个 vLLM embedding 服务，此时只需要一个任意非空的 key。

## 准备配置文件

在仓库根目录：

```bash
cp config.example.json config.json
cp docker/.env.example docker/.env
```

编辑 `docker/.env`，填入 `GITHUB_TOKEN` 和 `EMBEDDING_API_KEY`。

再编辑 `config.json`，按你选择的部署形态调整一处：

- **kb 单栈**（embedding 用外部服务）：把 `embedding.base_url` 改成你的嵌入端点，
  例如 `http://10.0.0.5:8000/v1`。
- **全栈**（embedding 由栈内 vLLM 提供）：不用改，compose 会用环境变量把
  `embedding.base_url` 覆盖为栈内服务地址，config 里的默认值不影响。

如果你还需要 OCR 能力（截图转文字检索、双模型审评），在 `config.json` 的
`sources` 里启用 images 来源：

```json
{
  "id": "images",
  "type": "image",
  "ocr_provider": "api",
  "enabled": false
}
```

`ocr_provider` 必须是 `api`（OCR 在外部服务执行）。全栈部署下主 OCR 与 PP-OCR
复核服务的地址由 compose 接线，无需写在 config 里。`enabled` 设为 `true` 时
入库流水线也会对导入图片跑 OCR；只想用请求期 `/ocr` 的话保持 `false` 即可。

## 一键拉起

kb 单栈（知识库检索功能本身）：

```bash
docker compose -f docker/docker-compose.kb.yml up -d
```

全栈（知识库 + vLLM embedding + vLLM OCR 主引擎 + PP-OCR 复核服务）：

```bash
docker compose -f docker/docker-compose.full.yml up -d
```

拉起后有四个常驻入口：

| 服务 | 地址 | 作用 |
|---|---|---|
| kb-api | `http://<主机>:8000` | 只读检索 API，AI 助手经 skill 调用 |
| kb-review | `http://<主机>:8010` | 审核工作台（人工确认、标签治理、API 配置中心） |
| vllm-embedding / vllm-ocr | 仅全栈 | 向量嵌入、OCR 主引擎（首次启动要下载模型，耗时较长） |
| ppocr | 仅全栈 | PP-OCR 第二意见复核（CPU，无需 GPU） |

vLLM 服务默认需要 GPU（NVIDIA 设备；昇腾环境把镜像换成 vllm-ascend 并挂卡，
见 `docker-compose.full.yml` 内注释）。kb 本身只用 CPU。

## 首次构建数据

刚拉起时知识库是空的。先跑一次全量构建（拉取 GitHub 社区数据、嵌入、建索引、
建图），这是一个可以中断重跑的长任务：

```bash
docker compose -f docker/docker-compose.kb.yml run --rm kb-build deploy
```

构建完成后重启一次 kb-api，让它加载新建的图数据：

```bash
docker compose -f docker/docker-compose.kb.yml restart kb-api
```

以后每天的更新用 `update` 代替 `deploy`，它不停服务，见[运维手册](operations.md)。

## 验证

服务健康（`/health` 会显示 embedding 与 OCR 的配置状态）：

```bash
curl http://127.0.0.1:8000/health
```

用仓库自带的零依赖客户端查一条（在任意有 Python 3.10+ 的机器上执行，数据在
服务器、本地只发 HTTP 请求）：

```bash
python skills/vllm-kb/client.py --base http://<服务器IP>:8000 search "vllm-ascend:0.23.0 PD分离 P节点挂死"
```

## 把检索能力装进 AI 助手

API 启动后，把下面这句话发给你的 AI 编程助手，它就会读取技能文件并固化服务器地址：

> 读取 skills/vllm-kb/SKILL.md 并安装 Skill，然后把 skills/vllm-kb/client.py 中的
> 默认 API 地址 DEFAULT_BASE 改为 http://<服务器IP>:8000

之后就可以直接问它 "vllm-ascend 0.23.0rc1 GLM5.1 PD 分离 P 节点挂死，知识库里有
类似问题吗"，或贴一段报错让它走签名精确检索。

## 没有 Docker 的机器：离线演示

只想在没有 Docker 的开发机上验证流程是否走得通，可以用内置的离线演示配置
（echo 嵌入 + 纯 Python 向量后端，效果粗糙，仅用于跑通链路）：

```bash
pip install -r requirements.txt
python scripts/seed_demo.py
python scripts/build_kb.py --config config.offline.json --skip-pull
python scripts/verify.py --config config.offline.json --version 0.6.1
```

正式部署不支持裸机运行——依赖冲突与环境差异是过去排障的主要来源，统一由
Docker 隔离解决。

## 常见首启问题

- **启动报错找不到 config.json**：compose 会把不存在的挂载源创建成目录。确认
  `config.json` 文件已在仓库根创建后再 `up -d`。
- **`/health` 显示 embedding 不可用**：嵌入端点没配好，此时检索自动降级为全文
  检索（仍可用，向量召回缺失）。检查 `embedding.base_url` 与 key。
- **图查询返回引导提示**：数据还没构建或图未重建，跑一次 `deploy` 或在停机窗口
  跑 `graph`。
- 更多排查项见[运维手册](operations.md)的故障排查一节。
