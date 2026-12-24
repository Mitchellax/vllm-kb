# 配置参考

配置的唯一入口是项目根的 `config.json`（从 `config.example.json` 复制）。密钥
不写在 config 里，走环境变量或审核工作台写入的 `data/secrets.local.json`。
这页按段说明 config 与环境变量。

## config.json 各段

| 段 | 作用 |
|---|---|
| `project` | 项目名与数据根目录（默认 `data`，相对路径基于项目根） |
| `sources` | 数据来源列表（顺序即构建优先级），见 [sources.md](sources.md)；图片 OCR 字段见 [ocr.md](ocr.md)。**每个来源类型认识的配置键**以适配器的 `CONFIG_KEYS` 声明为准（`vllm_kb/sources/` 各模块，如 github 23 键、image 15 个 `ocr_*` 键）——config 里出现未声明键会在构建时打"可能是拼写错误"告警 |
| `embedding` | 向量嵌入端点（OpenAI 兼容 `/v1/embeddings`）：地址、模型（默认 bge-m3）、维度、批量与超时；`concurrency`（并发批数，默认 4）、`max_requests_per_minute` / `max_tokens_per_minute`（主动限流，0=不启用；按 provider 控制台留余量，如 SiliconFlow L0 bge-m3 2000 RPM/500k TPM 可配 1800/450000）；多批并发但结果按序返回 |
| `chunking` | 分块尺寸与重叠（默认 4000/200 字符） |
| `storage` | 各存储产物的路径（向量库、SQLite、canonical、代码仓、图、审核库、缓存） |
| `code` | 代码快照来源仓与版本策略：`repos[]` 多仓 profile（`id/host/repo/min_version/include_rc/main_ref/index_dirs` 等；**最早版本**下限，不用最近 N；`vllm-ascend` 含 rc，其余只 release；每仓常驻 `main` 分支）；旧 `repo/versions/download_workers` 兼容保留 |
| `code_graph` | gh-puller 代码图谱外接（默认关闭），见 [graph.md](graph.md) |
| `confidence` | 置信度各因子权重与阈值，见 [confidence.md](confidence.md)；`lanes` 段按检索分道覆盖参数（见 [retrieval.md](retrieval.md)） |
| `retrieval` | 召回数量（向量/全文各 50、终排 10）、同文档去重、未解决问题优先；`lanes` 段按分道覆盖互串配额/召回扩容/FTS 上限；`default_repos`（repo 未指定时的默认仓，默认 `["vllm-ascend"]`，不默认全量）、`allow_all_repos`（默认 false，`repo=all` 需显式允许，all 暂缓） |
| `api` | 检索服务监听地址与端口（默认 127.0.0.1:8000） |
| `verify` | 验收脚本使用的查询样例 |
| `logging` | 总日志：打屏默认开，落盘按 10MB 分卷滚动 |
| `tags` | 标签词典（两级分类）、设备词表（机型别名归一，参考检索的机型轴）、停用词、候选长度规则 |
| `sanitize` | 出口脱敏白名单（保留路径前缀/保留 IP/启用来源），见 [security.md](security.md) |

config 允许尾部注释字段（`_comment_*` 键）存在，模板里的长注释就是各字段的
权威说明；本页只列用途，字段细节以模板注释与 [各主题页](index.md) 为准。

**来源配置键的权威声明在各适配器的 `CONFIG_KEYS`**（`vllm_kb/sources/` 各模块，
如 github 24 键、image 15 个 `ocr_*` 键）——config 里出现未声明键会在构建时打
"可能是拼写错误"告警。运行时参数（如 `--quick` 切窗口传输、`--since` 覆盖窗口
起点）优先于配置，属于一次性操作不落 config。

## 环境变量

### 密钥

| 变量 | 用途 |
|---|---|
| `GITHUB_TOKEN` | GitHub 采集（未认证限流 60 次/小时） |
| `GITCODE_TOKEN` | GitCode/AtomGit 采集 PAT（匿名共享限流，采集必须带；默认 400/分、4000/时） |
| `EMBEDDING_API_KEY` | 嵌入服务 key（变量名可由 `embedding.api_key_env` 改） |
| `OCR_API_KEY` | OCR 服务 key（可选，custom/openai 模式带 Bearer 头） |

### 数据与服务位置

| 变量 | 用途 |
|---|---|
| `VLLM_KB_DATA_ROOT` | 数据根目录重定向（存算分离：API 服务器上把 `data/*` 指到远程目录） |
| `VLLM_KB_BASE` | skill 客户端寻址远程 API（`--base` 参数的默认值来源） |
| `VLLM_KB_OCR_TIMEOUT` | OCR HTTP 超时秒（默认 60；VLM 类大图建议 300） |

### 检索分道（config 内配置，非环境变量）

`confidence.lanes.<lane>` 覆盖单道的置信度参数（gamma / half_life_days /
time_floor / verification_in_score）；`retrieval.lanes.<lane>` 覆盖互串配额
（crossover_enabled/top_n/threshold/recall）、向量召回扩容倍数（recall_multiplier，
旧向量库无 lane 列时的补偿）与 FTS 相似度上限（fts_sim_cap）。空配置 = 代码级
默认（reference：gamma 0.75 / 手册不过时 / verification 不进排序分 / 互串 3 条；
case：互串 2 条 / FTS 上限 0.5）。存量向量库跑一次
`python scripts/backfill_lane.py` 回填 lane 列后，召回侧即可下推过滤。

### 部署期覆盖（容器编排）

下列变量在 config 加载时覆盖对应字段，只覆盖显式设置的项；用途是让同一份
config.json 在不同部署形态间复用（URL 随 compose 拓扑变化时不必改 config）。
compose 全栈已内置接线，见 [deployment.md](deployment.md)。

| 变量 | 覆盖目标 |
|---|---|
| `VLLM_KB_EMBEDDING_BASE_URL` | `embedding.base_url` |
| `VLLM_KB_OCR_API_BASE` / `_API_MODE` / `_API_MODEL` | images 源的主 OCR 地址/模式/模型 |
| `VLLM_KB_OCR_PP_BASE` | images 源的 `ocr_pp_base`（PP-OCR 独立服务） |

### 内网与弱网

| 变量 | 用途 |
|---|---|
| `VLLM_KB_INSECURE` | 跳过 SSL 证书校验（自签环境；`--insecure` 参数同义） |
| `VLLM_KB_GITHUB_BASE` / `VLLM_KB_QUAY_BASE` | GitHub / quay 内网镜像前缀 |
| `NO_PROXY` | 强制指定域名直连（绕过系统代理探测） |
| `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` | 指定业务侧根证书（显式设置后不再自动叠加 certifi） |

## 密钥存放优先级

同一密钥可能在多处出现，生效优先级从高到低：环境变量（`.env` / compose 注入）>
`data/secrets.local.json`（审核工作台写入）> config.json 里的明文字段（不推荐）。
`data/` 整体被 .gitignore 排除，config.json 也不入库，密钥不会进 git。
