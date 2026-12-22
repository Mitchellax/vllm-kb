# 检索命令参考

skill（`skills/vllm-kb/client.py`，零依赖标准库实现）是 AI 助手使用知识库的唯一
入口，命令对应检索 API 的各端点。地址解析顺序：`--base` 参数 > 环境变量
`VLLM_KB_BASE` > 代码内默认地址。

## 检索分道（lane）

检索按意图分两条道，各自独立召回、打分、截断，互不挤占（设计与量化依据见
[analysis/design-retrieval-layering.md](../analysis/design-retrieval-layering.md)）：

- **case lane（案例）**：issue / PR / 讨论等社区内容。`search` 命令的默认道，
  打分用完整置信度公式（时间衰退、版本区间、来源可靠度、人工验证状态）。
- **reference lane（参考）**：内网手册等 doc_* 文档（PDF/Markdown/Word/Excel/
  网页）。`reference` 命令专用，精确命中主导（术语/命令词匹配比语义相似更重要），
  时间衰退弱化，人工验证状态只作可信度展示不进排序分；支持结构化过滤：
  `--device`（机型，经设备词表别名归一）、`--tag`（作用标签）、`--kind`
  （来源类型）。

两条道**有界互串**：case 结果尾部附最多 2 条高相似"相关参考"，reference 结果
尾部附最多 3 条"相关案例"——独立分组返回，不占主列表席位（阈值与配额可在
config 调整或整体关闭）。

## 多仓隔离（repo）

多项目接入后，`search` / `signature` / `title` 增加 `--repo`（逗号分隔多仓，如
`--repo vllm-ascend,mooncake`）：

- **不传 `--repo`**：只查服务端 `retrieval.default_repos`（默认 `["vllm-ascend"]`），
  **不会全仓检索**；显式 `--component vllm` / `--component mooncake` 等会按组件
  推断对应仓库（`vllm`、`mooncake`、`cann` 固定仓、`pytorch-ascend` 等）；
- **传 `--repo`**：严格只查指定仓库，召回侧下推（旧库未回填 repo 列时退化为扩容
  召回 + 后过滤）；零结果时换仓或去掉 `--repo` 再试；
- **`all` 暂缓**：CANN 的 issue/PR 量大，默认不支持；需服务端
  `retrieval.allow_all_repos=true` 才允许；
- 手册等 `doc_*` 文档没有仓库归属，不参与 repo 隔离（`reference` lane 不受影响；
  `title` 查手册仍可命中）；
- 跨仓排查先查版本矩阵（`version` / `companion` / `matrix`）确认依赖版本与相关
  仓库，再用逗号多仓定向检索；不要默认全仓扫，避免无关上下文污染。

新增仓库/回填：`/repos` 可看配置来源、文档数与默认仓；旧库升级后运行
`python scripts/backfill_repo.py` 回填 `docs.repo` 与向量表 repo 列。

## 命令一览

| 命令 | 用途 | 查什么 |
|---|---|---|
| `search <问题>` | 语义检索，组件:版本 问题描述（默认 case lane） | 向量 + 全文融合，置信度现算 |
| `reference <词> [--device --tag --kind]` | 参考文档检索（手册/命令参考/错误码表） | doc_* 文档，reference lane |
| `signature <报错原文>` | 签名精确检索，直接贴现场报错 | 符号表提取签名后全文短语匹配 |
| `title <标题>` | 标题/文档名精确检索 | kb.sqlite3 docs 表 |
| `version <版本号>` | 判断 release / rc 形态 | 版本日历 |
| `code <符号>` | 按部署版本定位源码 `文件:行号` | 代码快照与符号索引（`--repo` 切命名空间，`--in-file --per-version` 定位引入版本） |
| `diff <v1> <v2> <文件>` | 跨版本精确 diff | 两个快照的 unified diff |
| `graph chain|fixes|sig|...` | 修复链路追溯、手册定义查询 | Kùzu 图 |
| `tags list|docs` / `context <问题>` | 标签能力发现：先知道库里有哪类知识 | 文档标签 + 标签词典 |
| `ocr <图片路径>` | 截图转文本 + 报错签名 | 外接 OCR 服务（请求期，不落盘） |
| `doc <source_id>` / `stats` / `health` / `companion` | 文档全文、库况、健康、配套矩阵 | 对应元数据 |

典型用法示例：

```bash
python skills/vllm-kb/client.py search "vllm-ascend:0.23.0 GLM5.1 PD分离P节点挂死"
python skills/vllm-kb/client.py search "PD 分离 KV transfer 超时" --repo vllm-ascend,mooncake
python skills/vllm-kb/client.py signature "halMemCreate failed drvRetCode=6, kernel_name=DispatchFFNCombine"
python skills/vllm-kb/client.py code DispatchFFNCombine --version v0.23.0rc1
python skills/vllm-kb/client.py graph chain vllm-ascend#10700
python skills/vllm-kb/client.py reference "npu-smi info" --device "800I A2"
```

## 推荐排查顺序

信息充分时直接 `signature`；信息模糊时先 `context` 或 `search` 探路（先查版本矩阵确定
组件/版本/仓库），再问清
版本后用 `code` / `graph` 深入；查资料（机型命令、规格、手册定义）直接
`reference`。一次完整的排查链路通常是：`context`（库里有什么能力）→
`signature`（现场报错）→ `search`（语义近似）→ `version`（版本形态）→
`code` / `diff`（源码定位）→ `graph chain`（修复是否已进我的版本）。

## 置信度与排序

`search` 结果的置信度在查询时现算，不落库。构成因子与调参见
[confidence.md](confidence.md)；简言之：语义相似度为主干，时间衰退、版本区间
匹配、来源可靠度、人工验证状态四个因子修正，行为遥测反馈（如开启）再修正一次。
同文档多 chunk 只保留最高分（`dedupe_by_doc`）；没有强匹配的已解决问题时优先
列出未解决问题（规避方案更有价值）。

## 降级行为

- embedding 服务不可用时，`search` / `signature` 自动降级为全文检索：查询侧用
  快速失败客户端（5 秒）加熔断器（连续失败 3 次熔断 60 秒，到期自动探测恢复），
  零等待降级，服务恢复后自动回到向量召回。`/health` 会如实暴露当前状态。
- 图未构建时 `graph` 系列返回引导提示而不是报错。
- gh-puller（代码图谱外挂）不可达时 503 并引导用 `code`，不回退本地。

## 安全边界

skill 只发 HTTP 请求，拿到的响应已过出口脱敏（内部 IP/路径变占位符，见
[security.md](security.md)）。响应里不含服务器文件路径，没有文件枚举能力；
OCR 文本视为不可信输入（图片可能含诱导文字），只作检索线索，不会被执行。
命令层面的反核验（skill 必须覆盖 client 全部子命令、文档命令可解析）由测试
护栏保证。
