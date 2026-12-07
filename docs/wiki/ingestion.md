# 入库流水线

采集和导入得到的数据，经过统一中间格式（canonical）进入存储。本文说明这条
流水线的行为边界：什么算重复、什么会重建、失败了怎么办。

## 幂等与断点

同一篇文档的身份由内容双哈希决定（原始内容哈希 + 提取规则版本）。重跑构建时：

- 内容没变：直接跳过，不重嵌入；
- 内容变了：更新原文档（身份不变），人工标签、遥测历史跟随保留；
- 提取规则升级：canonical 重算后，受影响文档重新分块嵌入。

GitHub 采集有独立断点（`data/checkpoints/`），中途断网重跑会接着上次位置继续，
不会重复请求。业务文件的解析产物（表格 JSON、OCR 结果）落在 `data/parsed/`，
同样按内容寻址幂等。

## 分块与嵌入

讨论线按段落切块（默认 4000 字符、块间重叠 200），文件型文档按章节结构切。
每个 chunk 记录所属文档、章节路径、标签与版本区间，写入 `kb.sqlite3`
（元数据 + 全文索引）与 LanceDB（向量）。

嵌入调用 OpenAI 兼容 `/v1/embeddings` 端点（config 的 `embedding` 段），批量
攒批降低请求数。**全量重嵌**（`build_kb.py --rebuild`）是高危操作：会清空向量
库重算，执行前强制确认（TTY 输入 y/yes，非交互需 `--yes`）。换 embedding 模型
后必须重嵌，因为向量空间不通用。

## 全文索引

SQLite FTS5 全文索引默认用 jieba 做中文分词（未安装 jieba 时降级为整段匹配）。
分词规则升级后跑 `python scripts/build_fts.py` 重建索引，不重嵌向量。

## 退出码与降级

`build_kb.py` 与 `maintain.py deploy/update` 按"来源隔离"处理失败：

- 单个来源失败（网络抖动、限流、解析异常）只告警，其余来源继续；已成功入库的
  数据不会因为后续失败被回滚，下次重跑从断点续传；
- **全部来源失败**才返回退出码 1（通常是数据源、密钥或网络问题）；部分失败降级
  完成返回 0，但日志里有醒目告警；
- 需要严格模式（任一来源失败即失败）的 CI 场景加 `--strict`。

构建期其他步骤的降级行为：Kùzu 未安装则跳过建图；jieba 未安装则 FTS 退化为整段
匹配；网络不可达则版本日历、配套矩阵、代码快照跳过（缺口下轮补上，写回只增
不减）。向量库原生库被安全策略拦截加载失败时，回退到纯 Python 暴力检索——这会
换库（正式库是 `data/lancedb/`，回退库是 `data/lancedb_py.json`），告警会如实
区分并给出处理建议。

## 辅助数据的构建时机

| 数据 | 生成命令 | 何时需要重跑 |
|---|---|---|
| 版本日历 | `build_release_calendar.py --all-repos` | 需要新 release 信息；网络失败保留旧版不写空 |
| 配套矩阵 | `build_companion_matrix.py` | 有新镜像 tag；弱网多跑几轮逐轮填缺口 |
| 代码快照 | `build_code_snapshots.py` / `build_vllm_snapshots.py` / `build_fork_snapshots.py` / `build_image_snapshots.py` | 新版本或新 0day 镜像；已存版本幂等跳过 |
| 全文索引 | `build_fts.py` | jieba 或分词规则升级后 |
| 关系图 | `build_graph.py`（停 kb-api） | 数据更新后想让图跟上 |

日常更新不需要逐个跑：`maintain.py update` 已编排前四类，`graph` 单独在停机
窗口跑（Kùzu 单写者，见 [graph.md](graph.md)）。
