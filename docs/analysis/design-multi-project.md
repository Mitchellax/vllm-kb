# 设计评估：多项目扩展（Mooncake / memcache / CANN）——v2

状态：**评估提案，待确认仓库范围与决策点**（2026-12-22 修订）。v1 的结论有三处被
新事实推翻：memcache 与 CANN 在 **GitCode/AtomGit**（不是 GitHub）；代码缓存改为
**各仓偏全量**、版本矩阵只做**依赖查询**；检索接口增加**目标仓库显式隔离**。
另补充镜像 `build-info.json` 的直接证据调研。

## 0. 结论摘要

- **平台**：Mooncake 在 GitHub（`kvcache-ai/Mooncake`）；memcache 原仓在 GitCode
  （`Ascend/memcache`，GitHub `HMS-lab/memcache` 只是滞后镜像）；CANN 是 GitCode 的
  **`cann` 组织**（101 个仓、77k issues/170k PRs），**不存在单个 "CANN" 仓**，必须定范围。
- **GitCode 采集可行**：`api.gitcode.com/api/v5`（AtomGit 同源）有 issues/PR/评论/关联
  PR/tags/search 接口，支持 `since` + 分页，结构与 GitHub 大体同构；**没有 timeline/
  cross-referenced 事件**，用 issue↔PR 关联接口替代；匿名可读但共享限流（实测 429），
  必须带 PAT（默认 400/分、4000/时）。代码用 `git clone/ls-remote`（公开仓可匿名）。
- **代码缓存**：改为 repo profile + **偏全量缓存**（版本策略：全部 tag/全部 release/
  最近 N/精选），不再由版本矩阵决定下载哪些版本；GitHub 走 zip、GitCode 走 git 浅克隆。
- **版本矩阵**：定位改为**依赖查询表**，不再驱动下载。镜像里已有官方采集产物
  **`/usr/share/vllm-ascend/build-info.json`**（schema v2），直接给出 cann/vllm/
  vllm_ascend/torch/torch-npu/mooncake/memfabric/memcache/flash-*/deep-* 的版本与
  commit；另有 layer 内 `*.dist-info` 与 pip 命令可作旁证。矩阵据此重写证据链，并
  泛化为通用 `components` map（保留旧列兼容、支持反查）。
- **检索隔离**：**建议做**。`/search` 增加 `repo`（默认 `all`；指定则严格隔离并召回
  下推）；`all` 或省略才全仓。跨仓根因用显式 `related`（独立分组）或多仓列表，不
  默认混入。`component` 保持主题/版本上下文语义不变。
- **检索层级**：lane（case/reference）不动；repo/project 做**分面**；隔离要生效必须先
  做召回侧下推（否则 top-50 被 vllm 占满，过滤后误伤为空）；版本按项目隔离。

## 1. 事实核查（2026-12-22）

### 1.1 仓库与平台

| 项目 | 平台/仓库 | 观察 |
|---|---|---|
| Mooncake | GitHub `kvcache-ai/Mooncake` | C++ 为主，~83MB，41 个 tag，Releases 含 `v0.3.x` 与 `npu-v0.3.x`（NPU 专用 wheel 单独发版）；`v0.3.14.post1` 与镜像 build-info 吻合 |
| memcache（mmc） | GitCode `Ascend/memcache` | C++，基于 MemFabric 的分布式 KVCache；11 分支、**16 tags**（`v1.0.1`…`v1.3.1`、`memcache_release_0.1.0`）、**39 issues/32 PRs**；PyPI 包 `memcache-hybrid`；GitHub `HMS-lab/memcache` 仅 15 issues、0 tag，**应以 GitCode 原仓为准** |
| CANN | GitCode `cann` 组织 | 101 个仓、77.32K issues、170.06K PRs；核心仓：`hccl`/`hcomm`/`hixl`/`shmem`/`runtime`/`driver`/`ge`/`metadef`/`ops-nn`/`ops-math`/`ops-transformer`/`ops-cv`/`asc-devkit`/`pyasc`/`pypto`/`pto-isa`/`catlass`/`asc-tools`/`amct` 等；**需选定 repo 列表**，全组织采集不可行（仅评论一轮就 77k+ 调用，按 4000/h 要 19h+） |

### 1.2 镜像里的直接版本证据（实测）

vllm-ascend 镜像在构建末尾运行 `tools/image_versions/collect.py`（vllm-ascend 仓内，
schema v2），把快照写到镜像内 **`/usr/share/vllm-ascend/build-info.json`** 并打印到
构建日志（README 明示：`docker run --rm --entrypoint cat "$IMAGE" /usr/share/vllm-ascend/build-info.json`）。

实测 `ascend/vllm-ascend:v0.35.0rc1-a5`（manifest `sha256:458bf486…`）：build-info 位于
最后一个 0.1MB 小层（`usr/share/vllm-ascend/build-info.json`），无需拉整镜像，内容含：

```json
{"schema_version": 2, "build": {"dockerfile": "Dockerfile.a5"}, "architecture": "x86_64",
 "components": {
   "cann": {"version": "9.3.0.P253"},
   "vllm": {"version": "0.35.0+empty", "commit_sha": "4cc0dd4c…"},
   "vllm_ascend": {"version": "0.35.0rc1", "commit_sha": "4ec48886…"},
   "torch": {"version": "2.13.0+cpu"},
   "framework_pt_adapter": {"version": "2.13.0.post1+dev20261216"},
   "triton_ascend": {"version": "3.6.0+dev20261215"},
   "mooncake": {"version": "0.3.14.post1"},
   "memfabric": {"version": "1.3.1"},
   "memcache": {"version": "1.3.1"},
   "flash_linear_attention_npu": {"version": "26.11.0.dev20261210+…"},
   "flash_attn_npu": {"version": "0.6.0.post2+…"},
   "deep_gemm_ascend": {"version": "not found"}, …}}
```

`commands.json` 的采集清单：`cann`、`vllm`、`vllm_ascend`、`torch`、
`framework_pt_adapter`（torch-npu）、`triton_ascend`、`mooncake`、`memfabric`、`memcache`、
`flash_linear_attention_npu`，以及 Dockerfile 条件项 `flash_attn_npu`/`deep_gemm_*`/
`deep_ep_ascend`/`deep_select_ascend`/`flash_mla_ascend`/`tile_kernels`/`deep_jit_cache_a5`。

旁证：镜像 layer 的 pip 安装命令里也有精确 pin（如 layer 16：
`pip install "mooncake-transfer-engine-npu===0.3.14.post1"`；`ASCEND_INDEX_URL=https://repo.huaweicloud.com/ascend/repos/pypi`），
且层 tar 内存在 `*.dist-info/METADATA`（实测 `ml_dtypes-0.7.0.dist-info` 等）——即
**PyPI 包版本可直接从层读出**。但 build-info 已是机器可读的聚合快照，优先级最高；
dist-info/pip 命令作为兜底与校验。

### 1.3 GitCode / AtomGit 接口与社区工具

- 平台：`gitcode.com` 与 `atomgit.com` 互为入口；API host `api.gitcode.com` /
  `api.atomgit.com`，前缀 `/api/v5`。PAT 在 AtomGit「个人访问令牌」创建；`Authorization:
  Bearer`、`PRIVATE-TOKEN` 或 `access_token` 查询参数三选一。默认限流 **400/分、4000/时**；
  公开读允许匿名但共享账号限流（实测无 token 直接 429 `p_repoRobot`），采集必须带 token。
- 关键接口（均支持匿名读，带 token 更稳）：
  - `GET /repos/{owner}/{repo}/issues`：`state=all|open|closed`、`sort=created|updated`、
    `direction`、`since`（更新时间）、`updated_after/before`、`created_after/before`、
    `labels`、`search`、`page`、`per_page<=100`；
  - `GET /repos/{o}/{r}/issues/{n}/comments`；**`GET /repos/{o}/{r}/issues/comments`**
    （仓库级评论，支持 `since`/分页，可大幅减少 N+1）；
  - `GET /repos/{o}/{r}/issues/{n}/pull_requests`（issue 关联 PR）；
    `GET /repos/{o}/{r}/pulls/{n}/issues`（PR 关联 issue）；
  - `GET /repos/{o}/{r}/pulls`（`state=all|open|closed|merged`、`sort=updated`、`since`、
    `page`/`per_page`）；`GET /pulls/{n}/comments`；
  - `GET /repos/{o}/{r}/tags`（name/commit sha/date）；`GET /search/issues`（`q`、`repo`、
    `state`，`per_page<=50`）；`GET /repos/{o}/{r}/contents/{path}`、tree/blob；
  - **没有** GitHub 式 timeline / cross-referenced 事件接口，也没有 v5 Releases 列表；
    → 图的 REFERENCES 改由正文引用 + 关联接口构建；日历由 tags（含 commit 日期）生成。
- 代码：`git ls-remote --tags https://gitcode.com/Ascend/memcache.git` 与
  `git clone` 公开仓均可用（实测）；web 的 ZIP/archive 链接需登录且限流
  （`raw.gitcode.com/.../archive/refs/tags/v1.3.1.zip` 实测返回 404 页），**不要用
  archive URL，改用 git 浅克隆/本地 bare 仓 `git archive`**。
- 社区工具/skill（供借鉴，不建议作为采集运行时依赖）：
  - **CANN 官方 skills** `gitcode.com/cann/cannbot-skills`：`infra/gitcode-toolkit`
    （`references/gitcode-api.md` 22KB、`gitcode_client.py`、`fetch_pr_context.py`、
    clone/checkout 约定）、`infra/gitcode-issue-gen`（提单/PR 关联、token/URL/回查
    坑位）——是最贴近的参考，但面向"写"与单 PR 上下文；
  - 官方 **`atomgit-cli/cli`**（npm `atomgit-cli`，命令 `gitcode`/`gc`，类 `gh`）：
    `gitcode issue list -R o/r --json --paginate --per-page 100`、`pr list`、
    `gitcode api ...`、`auth login`——适合快速验证/人工操作；
  - 官方 MCP `gitcode-org-com/gitcode-mcp`（Go）、社区 `kylezhang/AtomGit-MCP-Server`、
    `kaiyuanxiaobing/atomgit-mcp-server`、DSH 插件 `hust-open-atom-club/dsh-plugin-atomgit-cli` /
    `xiongjiamu/dsh-atomgit`（atomgit skills + `ag-cli` + 平台托管 MCP）；Python SDK
    `Trenza1ore/GitCode-API`（含 CLI/MCP）。
  - 结论：**借鉴 `gitcode-toolkit` 的接口/鉴权/克隆约定，在仓内实现独立
    `GitcodePuller`（REST + git）**；MCP 适合 agent 交互，不适合批量入库。

## 2. 现有代码的两仓假设（改动依据）

| 层 | 现状（file:line） | 多仓/GitCode 后果 |
|---|---|---|
| 组件推断 | `default_component_for_repo` 只认 vllm-ascend/cann/pytorch/vllm，其余回落 `owner-repo`（`components.py:64-77`） | `Ascend/memcache` → `ascend-memcache`；需显式 `component` + 规格 |
| 版本提取 | 正文只提取 6 个组件（`components.py:13-28`）；标签版本正则只认 `0.x`（`github_pull.py:50`、`:1117-1123`） | memcache `1.x`、CANN `9.x`、Mooncake `0.3.x`/`npu-` 需补；CANN label 版本会丢 |
| 日历/上界 | `_calendar_for` 只认两个 source_id 前缀（`search.py:381-397`）；`--all-repos` 只列两仓（`build_release_calendar.py:223-224`）；`maintain update` 不含日历 | 新仓无 `span_max`；GitCode tags 需生成日历 |
| 配套矩阵 | vllm-ascend 行键 + 固定六列宽表（`companion.py:40-58`、`:74-80`）；来源仅 env/build history（`build_companion_matrix.py:177-246`、`:318-340`）；层只用于 fork SHA | 无法容纳新组件；看不到 build-info/dist-info；矩阵驱动下载（见 §5） |
| 代码仓 | `VersionedCode` 路径半通用（`code_index.py:86-106`），但索引目录固定 `csrc`/`vllm_ascend`（`:67`、`:392-393`）；grep 只扫 `.py/.cpp`（`:341-343`）；构建脚本仅 GitHub zip（`build_code_snapshots.py:86`） | 新仓索引不到；GitCode 需 git 获取；C++ 覆盖弱 |
| API/CLI | `api_code._code_index_for` 白名单仅两仓+fork/img（`api_code.py:45-47`）；`repo=all`/diff 前缀写死（`:91-99`、`:191-213`） | 新仓 503；`--repo` 需动态 |
| 图 | 节点带 `repo`、跨仓 FIXES、日历扫描（`graph.py:105-110`、`:408-418`；`graph_rels.py:116-140`）；`_doc_id` 固定 `github:` 前缀（`graph.py:105-110`） | GitCode 源需 `gitcode:` 命名空间；无 timeline 需改用关联接口 |
| 检索 | 过滤在召回后（`search.py:146`、`:534-558`）；`component` 兼任来源与主题；vllm 占存量 79% | 隔离不生效则误伤为空；跨仓淹没；"vllm-ascend 里的 Mooncake"归属问题 |
| 标签 | 56 标签（40 domain/16 purpose），仅 5 篇 PDF 有标签；issue 不打标 | 不能当项目轴；新增主题需自动打标（后置） |

## 3. 采集层：GitCode 适配

新增 source type `gitcode`（`GitcodeSource`/`GitcodePuller`），与 GitHub 并列：

```json
{"id": "memcache", "type": "gitcode", "repo": "Ascend/memcache",
 "token_env": "GITCODE_TOKEN", "component": "memcache",
 "include_prs": true, "fetch_comments": true, "max_issues": 0,
 "issue_state": "all", "deletion_policy": "keep", "enabled": true}
```

- `source_id`：`gitcode:{owner}-{repo}:issue:{n}` / `:pr:{n}`；`extra.repo` 存
  `owner/repo`；URL 用 `https://gitcode.com/{owner}/{repo}/issues/{n}`。
- 拉取：复用 GitHub 的水位线/窗口/断点续传模型（`since` 按 updatedAt、`sort=updated`、
  `direction=desc`）；issues 列表 `per_page=100`；PR 走 `/pulls`；评论优先用仓库级
  `/issues/comments?since=`（按 `target` 归属 issue），必要时逐 issue 补；**不做 GraphQL**。
- 关联：`issues/{n}/pull_requests` 与 `pulls/{n}/issues` 直接产出 FIXES 证据（优于
  正文正则）；`fetch_timeline` 对 GitCode 无效，改为 `fetch_associations`（默认开）。
- 限流与重试：401 换 token、429 读 `Retry-After`/指数退避；默认并发 1~2，按 400/分、
  4000/时预算；全量回填按 repo 估算页数；CANN 先定 repo 清单。
- 版本：`components.py` 增加 mooncake/memcache 规格；标签版本正则按组件选择
  （vllm 系 `0.x`，memcache `1.x`，CANN `9.x`）；正文提取继续用组件别名。
- 日历：GitCode 无 Releases API → `build_release_calendar` 增加 `--source gitcode`
  路径，用 `/tags`（name + commit.date）生成 `release_calendar.{repo}.json`；
  `classify_version` 识别 `rc/beta/pre`。
- 图：`_doc_id` 支持源命名空间（`github:`/`gitcode:`）；跨仓引用需解析 host
  （`gitcode.com/cann/hccl#123` vs GitHub），同仓 refs 沿用当前 repo；FIXES 由关联
  接口 + 正文共同产出；MERGED_IN 用 PR 所属仓日历（GitCode 日历来自 tags）。
- 范围建议：先接 `Ascend/memcache`（39 issues/32 PRs）与 Mooncake（GitHub）；CANN 先选
  与 vllm-ascend 故障域最相关的 6~10 个仓（如 `hccl`/`runtime`/`ge`/`ops-transformer`/
  `ops-nn`/`asc-devkit`/`hixl`/`shmem`），其余按需扩；全组织 77k issues 不作为首期目标。

## 4. 项目/仓库维度与检索隔离

### 4.1 模型

- 新增 **`repo`**（外部命名，= 来源项目/仓库；内部可叫 `project`）：`vllm-ascend` /
  `vllm` / `mooncake` / `memcache` / `cann-*`（CANN 多仓时用 repo 全名或 `cann/hccl`
  规范 id）。来源文档写 `extra.repo_id`，`ingest` 落 `docs.repo` + chunk meta +
  LanceDB 列；存量从 `source_id` 回填（`github:`/`gitcode:` 前缀 → source 配置）。
- `component` 继续做**主题/组件**（版本上下文、companion）；`repo` 做**来源/范围**。
  文档可同时 `repo=vllm-ascend, component=vllm-ascend`，Mooncake 相关问题在 vllm-ascend
  仓里的归属仍是 `repo=vllm-ascend`；Mooncake 仓文档 `repo=mooncake`。
- 兼容：旧 `component` 硬过滤语义不变；`component:version` 前缀照旧；文件型文档
  `repo=""`（不进 repo 过滤）。

### 4.2 接口：显式隔离（推荐）

```text
POST /search   repo: str = "all"        # "all" | 单个 repo id | 逗号分隔多仓
               related: bool = false    # 指定 repo 时，另附相关仓分组
               component / filters.component 语义不变
               返回 repo、repo_counts（可选）、related_repos（related=true 时）
POST /signature-search、GET /title   增加 repo（默认 all）
GET  /repos（新）  列出 repo 及文档数、版本/日历状态、相关仓
GET  /version、/companion、/tags     支持 repo/组件；/reference 可忽略 repo（doc_*）
```

**语义（按你的方向）**：

- `repo` 省略或 `all` → 全仓检索（现状 + 结果带 repo 字段）；可选
  `retrieval.repo_quota`/`diversify` 防 vllm 占满 top_k。
- `repo=vllm-ascend` → **严格只查该仓**；显式、可预期、无跨仓串味；召回侧下推。
  零结果时提示"移除 repo 或加 related"。
- 跨仓根因：`repo=vllm-ascend --related`（相关仓命中放独立 `related_repos` 分组，
  不混入主列表）或 `repo=vllm-ascend,mooncake` 多仓；**不默认自动混入**。
- 自然语言里的项目词只做 `detected_repos` 提示，不自动隔离（"Mooncake" 可能是
  Mooncake 仓，也可能是 vllm-ascend 的 Mooncake Connector）。
- `component` 与 `repo` 可叠加：先按 repo 限定范围，再按 component 主题/版本；查询
  前缀 `vllm-ascend:0.23.0` 仍按 component 硬过滤（兼容旧行为），若同时传 repo 则两者
  都生效。

**为什么建议隔离**：当前 vllm 占存量 79%，`component` 过滤又在召回后；不隔离/不下推时
新仓必被淹没、显式过滤会"误伤为空"。显式 repo 让 agent/用户可先定位"哪一侧的问题"，
再用 related/多仓补跨仓根因；代价是可能漏跨仓证据，用 `--related` 与 skill 引导兜底。

**前提**：`repo` 过滤必须召回侧下推（LanceDB `repo` 列 + FTS JOIN docs 前置过滤；
旧库扩容兜底 + 回填脚本），否则隔离本身会引入召回不足。`repo` 与 `component` 两个
结构化列都建议建；`filters` 其他键保持现有后过滤。

### 4.3 版本与置信度

- `target_version` 只作用于同 repo 文档；禁止跨版本线回退；`version_sigma`/
  `half_life_days` 可做项目级覆盖（先共用，后校准）。
- 日历按仓（GitHub Releases / GitCode tags）生成；`_calendar_for` 改为从 `repo_id`
  解析；`maintain update` 加日历步。
- `reliability` 共用；repo 匹配用隔离/分组表达，不进 `w_rel`；`w_hist` 按 `doc_id`
  已隔离。
- 标签仍作主题补充（Mooncake/KV transfer/CANN/HCCL）；issue 自动打标后置。

## 5. 版本矩阵：改为依赖查询表

### 5.1 定位变化

旧：矩阵（vllm-ascend 镜像）→ 决定拉哪些 vllm/fork/镜像代码版本。
新：**各仓代码偏全量缓存，矩阵只回答"哪些版本配套/依赖"**。好处：矩阵缺行/滞后不再
导致源码缺失；全量缓存覆盖未入矩阵的版本；矩阵可专注做证据与反查。

### 5.2 证据链（优先级从高到低）

1. **镜像 build-info.json**（首选）：`/usr/share/vllm-ascend/build-info.json`，schema v2，
   含各组件 version/commit_sha（实测覆盖 cann/vllm/vllm_ascend/torch/torch-npu/
   triton/mooncake/memfabric/memcache/flash-*/deep-*）。取法：manifest → config/history →
   定位含 `collect.py` 的层（或扫描末尾小层）→ 取 0.1MB 层 tar 读文件；**无需拉整镜像**，
   缓存按 manifest digest。`docker run --rm --entrypoint cat` 可作人工兜底。
2. **镜像层包元数据**：`*.dist-info/METADATA`、pip 安装命令中的 `pkg===ver` pin
   （实测 `mooncake-transfer-engine-npu===0.3.14.post1`）；用于无 build-info 的旧镜像与
   交叉校验。
3. 现有 env / buildkit history（`CANN_VERSION`、`VLLM_TAG`、`VLLM_REPO`/`COMMIT`）：
   旧镜像兜底；精度低于 build-info（如 env `9.3.0` vs build-info `9.3.0.P253`）。
4. GitHub/GitCode release notes、repo requirements/pyproject（vllm-ascend 的
   requirements 对 vllm/torch 的约束）：无镜像证据时的兼容关系来源。
5. 人工覆盖（保留 `source` 字段，标注证据来源）。

### 5.3 矩阵模型

- 行：镜像/tag（含 `dockerfile`/`platform`、`image_digest`、`image_created`），主键仍可
  按 `vllm-ascend` 版本聚合；保留旧固定列（vllm/cann/pytorch/...）供旧客户端。
- 新增通用 **`components: {name: {version, raw_version, commit_sha}}`** 与
  `evidence: [...]`/`confidence`；`CompanionRow` 加可选字段，`_iter_versions` 遍历
  固定列 + 通用 map；未知组件不再静默丢弃。
- 版本规范化：去 `+local`（`0.35.0+empty`→`0.35.0`、`2.13.0+cpu`→`2.13.0`）、保留
  `raw_version`；CANN `9.3.0.P253`、`9.3.0-beta.2` 保留；`torch-npu 2.13.0.post1+dev…`
  保留可比较核心。
- 反查：`companion?component=mooncake&version=0.3.14.post1` → 含该版本的
  vllm-ascend 行；`/matrix` 返回通用 components；`/version` 按 repo 读日历。
- 构建器：`fetch_image_config` 增取 build-info；`build_rows` 以 build-info 为主填
  `components`，旧字段回退；gap 报告区分"缺 build-info 的旧镜像"与"build-info 标 not
  found"；`--refresh-cache` 按 manifest 缓存。fork SHA 仍可保留镜像层扫描（特殊路径）。
- 行粒度：同一 vllm-ascend 版本有 a2/a3/a5/openeuler 多 tag，build-info 可能不同
  （flash-attn/deep-* 平台项）；建议存平台维或每 tag 一行、查询时按版本聚合，避免
  用一个平台代表全部。

## 6. 代码缓存：偏全量 + repo profile

### 6.1 策略

- `code.repos[]` 每项：`id`、`host`（`github`/`gitcode`）、`repo`、`component`、
  `versions_policy`（`all_tags`/`all_releases`/`recent:N`/`curated`）、`versions`、
  `index_dirs`、`exclude_dirs`、`extensions`、`symbol_rules`、`max_total_mb`。
- 参考规模（2026-12-22 实测 tag 数）：vllm-ascend 57、Mooncake 41、memcache 16、
  vllm 233；release-like 分别约 7/16/16/101（rc/post 多）。"偏全量"建议：
  - vllm-ascend：全部 tag（~57，历史体量小）；
  - Mooncake：全部 tag（41，含 `npu-v*`；仓库 ~83MB）；
  - memcache：全部 tag（16，小）；
  - vllm：先全部 release + 最近 N 个 rc，或全量 233（需评估磁盘/时间预算）；
  - CANN：按选定 repo，全部 release tag 或最近 N；全组织不做；
  - fork/img 0day 命名空间保留现状（矩阵/镜像驱动），不并入 repo 全量。
- 存储：`data/code/repos/{id}/`（vllm-ascend 根、vllm 旧目录保留兼容）；zip/tar +
  `index.sqlite3` + `symbols.json`；快照按需解压，或"解压→索引→清理快照"省盘；
  设每仓 `max_total_mb`/版本上限与清理策略；索引构建幂等。
- 版本来源：GitHub tag zip（codeload）或 release asset；GitCode 用
  `git ls-remote --tags` + 浅克隆（`git clone --depth 1 --branch <tag> --single-branch`）
  或本地 bare 仓 + `git archive`；不使用 GitCode archive URL（实测 404/限流）。
  memcache/CANN 的日历也由 tags 生成。
- 全量后，`code --version` 可查任意 tag；矩阵只用于回答"这个 vllm-ascend 版本配套哪些
  组件版本"。

### 6.2 代码检索与索引

- `VersionedCode` 按 repo profile 取 `index_dirs`/`extensions`；默认 `grep` 补
  `.h/.hpp/.cc/.cxx/.c/.rs`；C++ 符号/报错字面量增强（`LOG(ERROR)`/`TORCH_CHECK`/
  `ACL_LOG`/`throw`）；环境变量/算子模式按 profile 配（`MOONCAKE_*`、`ASCEND_*`、
  `CANN_*`、`MEMCACHE_*`、`HCCL_*`）。
- CANN 大仓按 `index_dirs` 收敛（如 `hccl`/`runtime`/`ops-transformer` 核心目录），
  避免全仓索引；C++ 语义级索引（ctags/tree-sitter/clangd）按需后置。
- 符号表按仓隔离（带 repo 标记）；`symbols.json` 先保留 vllm-ascend 主表；新仓表先
  服务 `code`，再评估是否进签名提取。
- API/CLI：`api_code` 白名单/`repo=all`/diff 前缀动态；`code --repo <id>`；help 同步。

## 7. 图与日历

- 图结构已支持多仓；补：GitCode 源命名空间（`_doc_id` 带 host）、关联接口 FIXES、
  GitCode tags 日历、`build_graph` 传 `cfg` 日历、`Version` 节点加 repo/domain
  （防同名版本混节点）、客户端简写映射从 repo 表生成。
- GitCode 无 timeline：REFERENCES 从正文引用（同仓/跨仓/URL）+ issue↔PR 关联构建；
  完整度低于 GitHub timeline，需在图文档注明。
- 日历：GitHub 走 Releases API；GitCode 走 tags（commit date）；无日历仓 `w_ver`
  退化为无上界，不误读其他仓日历。

## 8. 分阶段与工作量（修订）

| 阶段 | 内容 | 估算 |
|---|---|---|
| P0 平台与项目底座 | `GitcodePuller` + source type（issues/PR/评论/关联/tags 日历）；repo 字段与回填；`_calendar_for` 通用化；`components` 规格；检索 `repo` 参数（先下推后过滤兜底）；`/repos`；skill `--repo` | 6~9 人日 |
| P1 检索隔离与质量 | LanceDB/FTS 的 repo+component 下推与回填；`related` 分组、配额/检测；版本隔离；`/version`/`/signature-search`/`/title`/`/tags` repo 支持 | 5~8 人日 |
| P2 代码全量缓存 | repo profile；GitHub zip + GitCode git 抓取；版本策略/预算/清理；索引目录与 C++ 基础增强；API/CLI 动态化；符号表隔离 | 5~8 人日 |
| P3 矩阵证据化 | build-info 抓取与解析；通用 components/证据/反查；`companion`/`/matrix`/`/version` 扩展；旧镜像回退 | 3~5 人日 |
| P4 可选 | CANN 范围扩展、issue 自动打标、项目级置信度参数、C++ 语义索引、GitCode 关联完善 | 按需 |

不含：三仓全量 issue/评论回填与嵌入时间、CANN 全组织、大仓磁盘扩容。

## 9. 开工前必须确认

1. **CANN 范围**：`cann` 组织 101 仓，首期选哪些 repo（建议按 vllm-ascend 故障域先选
   6~10 个：hccl/runtime/ge/ops-transformer/ops-nn/asc-devkit/hixl/shmem 等）？是否接受
   只采选定仓的 issues/PR/tags？
2. **memcache**：确认以 GitCode `Ascend/memcache` 为源（非 GitHub 镜像）；是否同时采
   `Ascend/memfabric_hybrid`（memcache 依赖）？
3. **全量缓存预算**：vllm 233 tags 是否全量（或 release+最近 N）？磁盘/时间上限？
   CANN 大仓是否只缓存选定目录/版本？
4. **矩阵粒度**：同一 vllm-ascend 版本多平台 tag（a2/a3/a5/openeuler）是否分行保存？
   旧镜像（无 build-info）是否继续用现有启发式？
5. **检索隔离细节**：`repo` 命名用 `vllm-ascend`/`mooncake`/`cann/hccl` 还是全仓 slug？
   `related` 默认关是否可接受？`all` 时是否需要每仓配额？
6. **验收查询**：如 `vllm-ascend:0.23.0 PD 分离 KV transfer 超时`、`mooncake 0.3.14
   transfer engine RDMA timeout`、`memcache DRAM_cache OOM`、`CANN 9.3.0 hccl timeout`。

## 10. 风险

- CANN 组织规模大（77k issues/170k PRs）、仓库多，范围不清会拖垮采集与索引；
- GitCode 无 timeline、无 v5 Releases：图引用与日历完整度弱于 GitHub；评论需验证
  `target` 结构与 PR 评论是否包含在 issue comments 中；
- 全量缓存磁盘/时间：vllm 233 tags、Mooncake 41 tags、CANN 大仓需预算与清理；
- 隔离若不做召回下推会"误伤为空"；`related` 默认关可能漏跨仓根因，需 skill 引导；
- 矩阵 build-info 仅新镜像有；旧镜像回退会保留旧误差；平台差异需行粒度；
- 版本线混杂（vllm 0.x、memcache 1.x、CANN 9.x、Mooncake 0.3.x/npu-v）——禁止跨线
  比较；版本规范化要保留 raw。
