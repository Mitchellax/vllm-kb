# 设计评估：多项目扩展（Mooncake / memcache / CANN）——v3

状态：**方案修订（2026-12-22 晚）**。按用户确认的口径更新：CANN 固定仓缓存、
GitCode 采集、只拉 release（vllm-ascend 看护 rc）、每仓 `main` 分支与日期返回、
镜像 build-info 作为矩阵主证据、缺失诚实、检索显式 repo 隔离（默认仓可配置、逗号多仓、
暂不做 all/related）。

## 0. 结论摘要

- **平台**：Mooncake 在 GitHub；memcache 原仓在 GitCode `Ascend/memcache`；CANN 是 GitCode
  `cann` 组织（101 仓）。采集需新增 `GitcodePuller`（REST + git），CANN 固定仓列表。
- **CANN 固定仓建议**（旧包映射见 §1.3）：第一批 `hccl`、`hixl`、`runtime`、`ge`、
  `ops-transformer`、`ops-nn`、`opbase`、`asc-devkit`；诊断加 `asc-tools`、`oam-tools`；
  第二批 `hcomm`、`shmem`、`metadef`、`ops-math`、`Ascend/pytorch`（跨 org，可选）。
- **版本矩阵**：镜像内 `build-info.json` 为主证据（实测覆盖 mooncake/memfabric/memcache 等）；
  **build-info 有就以其为准，层里没写/not found 就缺失，不跨平台、不跨证据回填**；
  旧镜像（无 build-info）才走 history/env/requirements 回退并标注证据。矩阵只做依赖查询，
  不再驱动代码下载。多平台 tag 已实证分开（CI matrix + build-info 差异），按镜像/tag 存行。
- **代码缓存**：各仓偏全量 + `main` 分支常驻。vllm-ascend 含 rc；vllm / Mooncake /
  memcache / CANN 固定仓只拉 release（`.post` 算 release）；每仓 `main` 快照每次更新；
  检索结果返回版本/分支对应的日期（tag 发布日或 commit 日期）。
- **memfabric**：`memfabric-hybrid`（`Ascend/memfabric_hybrid`）是 MemCache 的底座；
  Mooncake 的 MemFabric Transport 是**另一层**（TENT transport，dlopen `libmf_smem.so`，
  要求兼容的 MemFabric revision；A3 旧镜像实际走 Ascend Direct/HIXL）。矩阵里拆开记录，
  不把镜像的 `memfabric: 1.3.1` 当成 Mooncake 的 memfabric 版本。
- **检索隔离**：`/search` 增加 `repo`（逗号分隔多仓）；**未指定 → 可配置默认仓集合**
  （不默认全量）；`all` 暂缓（CANN 量大、配额压不住，需另议）。不加 `related` 分组；
  SKILL 引导 agent **先查版本矩阵，再按 repo 定向检索**，减少无关上下文。
- **早期 Mooncake**：公开 release 镜像中 v0.11–v0.22 是**源码构建**（git clone 公开
  `kvcache-ai/Mooncake` + cmake `-DUSE_ASCEND_DIRECT=ON`），v0.23+ 才是 PyPI
  `mooncake-transfer-engine-npu`；公开镜像未见到"私仓 fork"，如指内部/0day 镜像需给 tag 再核。

## 1. 实证与范围

### 1.1 平台与仓库

| 项目 | 平台/仓库 | 观察 |
|---|---|---|
| Mooncake | GitHub `kvcache-ai/Mooncake` | C++ 为主，~83MB，41 tags；Releases 含 `v0.3.x` 与 `npu-v0.3.x`；`npu-v0.3.14.post1` 与镜像 build-info 一致 |
| memcache | GitCode `Ascend/memcache` | C++，16 tags（`v1.0.1`…`v1.3.1`、`memcache_release_0.1.0`），39 issues/32 PRs；PyPI `memcache-hybrid`；依赖 `memfabric-hybrid` |
| CANN | GitCode `cann` 组织 | 101 仓、77.32K issues/170.06K PRs；核心仓见 §1.3；需固定仓，不做全组织 |
| memfabric | GitCode `Ascend/memfabric_hybrid` | PyPI `memfabric-hybrid`；MemCache 底座；Mooncake TENT 的 MemFabric transport 也 dlopen 它的 `libmf_smem.so`（需兼容 revision） |

GitCode 关键接口：`GET /repos/{o}/{r}/issues`（`state=all`、`sort=updated`、`since`、
`page`、`per_page<=100`、`search`）；`/issues/{n}/comments`；仓库级
`/issues/comments?since=`；`/issues/{n}/pull_requests` 与 `/pulls/{n}/issues`；
`/pulls`（`state=all/open/closed/merged`、`since`、`sort=updated`）；`/tags`（name/commit
date）；`/search/issues`。**无 timeline、无 v5 Releases**。PAT 必需（匿名实测 429；
默认 400/分、4000/时）。代码用 git（`ls-remote`/浅克隆；archive URL 实测 404）。

### 1.2 镜像 build-info（矩阵主证据）

vllm-ascend 构建末尾运行 `tools/image_versions/collect.py`，写
`/usr/share/vllm-ascend/build-info.json`（schema v2）并打印到构建日志。实测
`v0.35.0rc1` / `-a3` / `-a5` 的 build-info 都在最后 0.1MB 小层，无需拉整镜像，含：

- `cann 9.3.0.P253`、`vllm 0.35.0+empty`（commit `4cc0dd4c…`）、
  `vllm_ascend 0.35.0rc1`（commit `4ec48886…`）、`torch 2.13.0+cpu`、
  `framework_pt_adapter 2.13.0.post1+dev20261216`、`triton_ascend 3.6.0+dev20261215`、
  `mooncake 0.3.14.post1`、`memfabric 1.3.1`、`memcache 1.3.1`、
  `flash_linear_attention_npu 26.11.0.dev…`、`flash_attn_npu 0.6.0.post2+…`；
  a5 额外 `deep_gemm_*`/`deep_ep_ascend`/`deep_select_ascend`/`deep_jit_cache_a5`
  （部分 `not found`）；a3 history 有 `flashinfer-ascend-a3`。
- 采集清单来自 `commands.json`；`probes` 含 `cann_version.py`、
  `python_package_version.py`、`git_commit.sh`。
- 旧镜像（如 v0.18.0/v0.22.1rc1/v0.23.0）**没有** build-info，需回退 history/env。

### 1.3 CANN 旧包 → 现仓映射与固定仓建议

| 旧包 | 现仓（GitCode `cann/`） | 建议 |
|---|---|---|
| `hccl` | `cann/hccl`；相关 `hcomm`（通信域/资源管理）、`hixl`（单边通信）、`shmem`（共享内存）、`asc-comm` | **必选** `hccl`、`hixl`；`hcomm`/`shmem` 第二批 |
| `hixl` | `cann/hixl`（PD 分离、RL 参数切换、单边 D2D/D2H/H2D） | **必选**（问题频发） |
| `runtime` | `cann/runtime`（设备/流/内存、性能采集、算子 dump、日志）；`cann/driver` 驱动 | **必选** `runtime`；`driver` 按需 |
| `opp` | 拆分：`ops-transformer`（attention/MoE）、`ops-nn`（matmul/activation）、`ops-math`（数学/转换）、`opbase`（算子基础框架/调度） | **必选** `ops-transformer`、`ops-nn`、`opbase`；`ops-math` 第二批 |
| `opp_kernel` | 无独立仓；对应 `ops-*` kernel 实现 + `asc-devkit`（Ascend C） | 由 `ops-*` + `asc-devkit` 覆盖 |
| `compiler` | 无独立开源仓（Bisheng 未开源）；相关 `ge`（图编译/执行）、`asc-devkit`（编译工具链）、`pypto`/`atvoss` | **建议** `ge` + `asc-devkit` |
| `toolkit` | `asc-tools`（CPU 调试、ELF/源码检查）、`oam-tools`（故障信息收集、AI core error 分析、性能采集） | **建议** `asc-tools` + `oam-tools` |
| `opensdk` | 无一对一；接口层散在 `asc-devkit`/`asc-comm`/`atvoss` | 首期不单独看护 |
| `fwkplugin` | PyTorch 适配在 `Ascend/pytorch`（Ascend org）；`cann/tensorflow`/`torchtitan-npu` | 若允许跨 org，优先 `Ascend/pytorch`；否则首期不选 |

**第一批建议（8 仓）**：`hccl`、`hixl`、`runtime`、`ge`、`ops-transformer`、`ops-nn`、
`opbase`、`asc-devkit`。
**诊断工具（2 仓，建议一起）**：`asc-tools`、`oam-tools`。
**第二批候选**：`hcomm`、`shmem`、`metadef`、`ops-math`、`atvoss`、`catlass`、
`Ascend/pytorch`（跨 org）。
说明：CANN 无 `Ascend/cann` 单仓；`compiler`/`opp_kernel`/`opensdk`/`fwkplugin` 均无
一对一现仓，按上表映射；最终名单需用 token 统计各仓 issues/PRs 后再冻结。

### 1.4 多平台 CI 实证

`vllm-ascend` 的 `schedule_image_build_and_push.yaml` 按平台矩阵构建：
`Dockerfile`（A2）、`Dockerfile.openEuler`（A2 openeuler）、`Dockerfile.a3`、
`Dockerfile.a3.openEuler`、`Dockerfile.a5`、`Dockerfile.a5.openEuler`、
`Dockerfile.310p`、`Dockerfile.310p.openEuler`，suffix 分别为
`''`/`openeuler`/`a3`/`a3-openeuler`/`a5`/`a5-openeuler`/`310p`/`310p-openeuler`；
`_nightly_image_build.yaml` 按 `a2`/`a3`/`a5` 单独构建；镜像 tag 带平台后缀。

实测同版本 `v0.35.0rc1`（Dockerfile）、`-a3`、`-a5`：
- **核心组件版本一致**（cann/vllm/vllm_ascend/torch/torch-npu/triton/mooncake/memfabric/
  memcache/flash-linear-attention/flash-attn）；
- **平台专属项不同**：a5 有 `deep_gemm_*`/`deep_ep_ascend`/`deep_select_ascend`/
  `deep_jit_cache_a5`，a3 有 `flashinfer-ascend-a3`（history 可见），FLA 包按
  `flash-linear-attention-npu-a2/a3/a5` 区分。
→ 多平台 tag 差异**实证存在**；矩阵必须按镜像/tag 存行，平台缺失不互填。

### 1.5 早期 Mooncake 安装方式（实证）

公开 release 镜像 history：
- `v0.18.0`、`v0.22.1rc1`：`git clone --depth 1 --branch ${MOONCAKE_TAG}
  https://github.com/kvcache-ai/Mooncake /vllm-workspace/Mooncake` +
  `mooncake_installer.sh` + `cmake .. -DUSE_ASCEND_DIRECT=ON` + `make install`；
  `MOONCAKE_TAG=v0.3.9`（更早 v0.11–v0.17 为 v0.3.7.post2/v0.3.8.post1）。
- `v0.23.0`：`pip install mooncake-transfer-engine-npu==0.3.11.post1`。
- `v0.35.0rc1`：`pip install mooncake-transfer-engine-npu===0.3.14.post1`。
- `v0.9.x`/`v0.10.x` Dockerfile 未出现 mooncake。

结论：**"早期不是 PyPI、而是源码构建"属实**；但公开镜像里 clone 的是**公开**
`kvcache-ai/Mooncake`（不是私仓 fork）。若内部/0day 镜像用了 fork 私仓，请给 tag/URL，
矩阵记录 `install_method=source`、`source_url`、`MOONCAKE_TAG`。旧镜像无 pip dist-info，
build-info 的 mooncake probe 会 `not found`，版本只能来自 history。

## 2. 检索隔离（最终口径）

```text
POST /search   repo: str | None      # 逗号分隔多仓；省略 → search.default_repos
               component / version / filters 语义不变
               返回每条结果的 repo、日期；响应带 scope.repos
```

- **未指定 `repo`** → 使用配置 `search.default_repos`（默认集合，另行讨论；建议先
  `["vllm-ascend"]`）。**不默认全量**。
- **`repo=a,b`** → 严格只查这些仓（逗号分隔）；召回侧下推（LanceDB repo 列 + FTS JOIN
  docs 前置过滤），零结果提示换仓。
- **`all`**：暂缓。CANN issues/PRs 量大，配额压不住；需要时可做成显式 fan-out + 每仓
  上限/截断，另行设计。
- **不加 `related`**：避免隐式跨仓污染；跨仓问题由 agent 通过矩阵/多仓列表显式选择。
- **提示词引导**：SKILL 流程改为"先查版本矩阵（`companion`/`version`/`matrix`）确定
  组件与版本 → 再按 `repo` 定向 `search`"；例如 vllm-ascend 版本 → 矩阵看到 mooncake/
  memcache/cann 版本 → 决定是否加 `repo=mooncake,...`。
- `repo` 命名：`vllm-ascend`、`vllm`、`mooncake`、`memcache`、`cann/hccl` 等；与
  `code --repo`、`/repos` 共用同一套 id（存储路径做安全 slug）。
- 结果日期：`/search` 已有 `created_at`/`resolved_at`，补 `updated_at` 与 `repo`；
  `/code/*` 返回 `version`、`commit`、`date`；`/version`/`/companion` 返回发布/镜像日期。
- 隔离前提：`repo`/`component` 结构化列 + 回填 + 下推（旧库扩容兜底）。

## 3. 版本矩阵（依赖查询表）

### 3.1 规则

1. **build-info 优先且权威**：有 build-info 的镜像，只填其中出现的组件；`not found`/
   缺失 → 缺失（null），**不跨平台、不用 env/history/其他镜像回填**。
2. **旧镜像回退**（无 build-info）：env/build history → release notes/requirements →
   人工；`evidence` 标注来源；源码构建的 mooncake 取 history `MOONCAKE_TAG` +
   `source_url`，不用 pip 包名硬套。
3. **行 = 镜像/tag**：`platform`/`dockerfile`、`image_created`、`tag`、`image_digest`；
   同版本多平台各自成行，不合并；查询按 vllm-ascend 版本返回平台行/聚合视图。
4. **组件键**：`cann`、`vllm`、`vllm_ascend`、`torch`、`torch_npu`、`triton_ascend`、
   `mooncake`、`memfabric_hybrid`（build-info 的 `memfabric` 字段；**不叫 mooncake 的
   memfabric**）、`memcache`、`flash_*`、`deep_*` 等；保留旧固定列兼容。
5. **版本规范化**：去 `+local`（`0.35.0+empty`→`0.35.0`、`2.13.0+cpu`→`2.13.0`），
   保留 raw；CANN `9.3.0.P253`、`9.3.0-beta.2` 保留；`v0.3.14.post1` 保留。
6. **反查**：`companion?component=mooncake&version=0.3.14.post1` → 含该版本的
   vllm-ascend 镜像行；`/matrix` 返回通用 components + evidence。
7. **memfabric 拆分**：`memfabric_hybrid`（包 `memfabric-hybrid`，MemCache 底座）与
   Mooncake TENT 的 MemFabric Transport 分开；后者是 Mooncake 的 transport 选项，
   依赖兼容的 `libmf_smem.so`，A3 旧镜像实际 `-DUSE_ASCEND_DIRECT=ON`（HIXL），
   不能把 `memfabric: 1.3.1` 当作 Mooncake 的 memfabric 版本。若 A3 有独立/定制
   memfabric 包，作为独立键并记录证据（待确认具体包名/镜像 tag）。

### 3.2 维护

- `fetch_image_config` 增取 build-info：manifest → config/history → 定位
  `collect.py` 层（或末尾小层）→ 读 0.1MB 层 tar；按 manifest digest 缓存。
- `build_rows`：build-info 填 `components`；无 build-info 走旧回退；gap 报告区分
  "旧镜像无 build-info"与"build-info 明确 not found"。
- 矩阵不再驱动 `build_*_snapshots` 的版本选择；只服务依赖查询/版本对照。

## 4. 代码缓存：偏全量 + `main` + 日期

- `code.repos[]`：`id`、`host`、`repo`、`component`、`versions_policy`
  （`release`/`release+rc`/`curated`）、`main_ref`、`index_dirs`、`exclude_dirs`、
  `extensions`、`max_total_mb`。
- **版本策略（按确认）**：
  - `vllm-ascend`：**release + rc**（看护 rc；排除 nightly/dev；repo tags 实测 57）；
  - `vllm`：**只 release**（实测 233 tags，release-like ~101；预算/上限另行确认）；
  - Mooncake：**只 release**（41 tags；含 `npu-v*.post*`，`.post` 算 release）；
  - memcache：**只 release**（16 tags，`v1.0.1`…`v1.3.1`）；
  - CANN 固定仓：**只 release**（排除 rc/beta/pre；按仓 tags 统计）；
  - 0day fork/img 命名空间保留现状，不并入 repo 全量。
- **`main` 分支**：每个 repo 维护默认分支快照（`main` 或 `master`；快照键可用
  `main` 别名 + meta 记实际分支）；每次更新刷新 HEAD；`code --version main` 可查；
  用于验证 vllm-ascend 未合入 PR/最新代码。
- **日期返回**：
  - tag 快照：`date` = release 发布日期（GitHub）或 tag/commit 日期（GitCode）；
  - `main` 快照：`date` = HEAD commit 日期，`commit` = sha；
  - `/code/versions` 返回 `versions:[{version,date,commit}]` + `branches:[{name,commit,
    commit_date,is_default}]`；`/code/search`、`/code/file`、`/code/diff` 返回
    `version`/`commit`/`date`；
  - 文档/issue 检索已有 `created_at`/`resolved_at`，补 `updated_at`/`repo`。
- **获取**：GitHub 用 codeload zip（tag/分支）；GitCode 用 `git ls-remote` + 浅克隆
  （`--depth 1 --branch <tag>` 或本地 bare 仓 `git archive`）；不用 GitCode archive URL。
- **索引**：repo profile 化 `index_dirs`/`extensions`；grep 补 `.h/.hpp/.cc/.cxx/.c/.rs`；
  C++ 报错字面量/环境变量模式按 profile 配；CANN 仓按目录收敛；符号表按仓隔离。
- **API/CLI**：`code --repo <id>`、`code --version main`、`code-versions` 带日期；
  `_code_index_for`/`repo=all`/diff 前缀动态。

## 5. 采集实现（GitCode）

- 新 source type `gitcode`：`id`、`repo: "Ascend/memcache"`、`token_env: GITCODE_TOKEN`、
  `component`、`include_prs`、`fetch_comments`、`issue_state`、`deletion_policy`。
- `source_id`：`gitcode:{owner}-{repo}:issue:{n}` / `:pr:{n}`；图 `_doc_id` 支持源前缀；
  跨仓引用解析 host。
- 增量：`sort=updated&direction=desc&since=...` 窗口 + 水位线；评论用仓库级
  `/issues/comments?since=`（按 `target` 归属），必要时逐 issue 补；PR 用 `/pulls`；
  FIXES 用 `/issues/{n}/pull_requests` + `/pulls/{n}/issues` + 正文；无 timeline →
  REFERENCES 由正文/关联构建。
- 限流：PAT、400/分、4000/时；401 换 token、429 退避；CANN 固定仓。
- 日历：GitCode `/tags`（commit date）生成；GitHub Releases 照旧；`main` 日期来自 git。
- 范围：先接 `Ascend/memcache`、Mooncake；CANN 按 §1.3 固定仓。

## 6. 分阶段（修订）

| 阶段 | 内容 | 估算 |
|---|---|---|
| P0 | GitcodePuller + 固定 CANN 仓 + memcache/Mooncake；repo 字段/回填；`repo` 逗号隔离 + 默认仓配置；SKILL 先矩阵后检索；`main` 快照与日期 | 6~9 人日 |
| P1 | 召回下推（repo/component 列 + FTS JOIN + 回填）；`/repos`；`/code/*` 日期/分支；`/version`/`/signature-search`/`/title` repo 支持 | 5~8 人日 |
| P2 | repo profile 全量缓存（release/rc 策略、GitHub zip/GitCode git、预算/清理）；CANN 仓索引收敛；C++ 基础增强；符号表隔离 | 5~8 人日 |
| P3 | build-info 矩阵（抓取/通用 components/证据/反查/平台行）；旧镜像回退；memfabric 拆分；`companion`/`/matrix` 扩展 | 3~5 人日 |
| P4 | 第二批 CANN 仓、issue 自动打标、C++ 语义索引、`all` 可行性 | 按需 |

## 7. 待确认

1. CANN 固定仓名单（§1.3 第一批 8 + 诊断 2 是否同意；`hcomm`/`shmem`/`Ascend/pytorch` 是否进第二批）。
2. `search.default_repos` 默认值（建议 `["vllm-ascend"]`；`vllm` 是否默认带上）。
3. vllm release tags 全量（~101）还是最近 N；磁盘/时间预算。
4. A3 "两个 memfabric" 的具体包名/镜像 tag（若指独立/定制 lib，作为新组件键记录）。
5. 旧镜像/内部镜像是否确实存在 Mooncake 私仓 fork（给 tag/URL；公开镜像未见到）。
6. 矩阵平台行是否按镜像 tag 一行（建议），以及 rc 镜像是否也入矩阵（建议入）。

## 8. 风险

- CANN 固定仓 issues/PRs 仍需先统计（org 77k/170k，10 仓可能 7k~17k+）；
- GitCode 无 timeline/Releases：REFERENCES 与日历完整度弱于 GitHub；
- 早期源码构建的 Mooncake 无 dist-info；矩阵必须按 history 证据回退，不能硬套 PyPI；
- 多平台 build-info 平台专属项不同，聚合会失真；必须按镜像/tag 存行；
- `main` 快照与 tag 快照需区分日期语义（commit date vs release date）；
- 默认仓配置不当会让 agent 漏掉 vllm/CANN 问题；靠矩阵先行 + 显式 repo 列表兜底。
