# 设计评估：多项目扩展（Mooncake / memcache / CANN）——v4

状态：**方案修订（2026-12-22 晚，含确认项）；P0 已实现**。v4 变化：CANN 第一批加入 `shmem` 与
`Ascend/pytorch`（torch_npu）；版本选择改为**可配置最早版本**（不用最近 N）；明确
0.18 已使用 Mooncake 主仓、更早历史不看护；`memfabric` 只记录 build-info 的
`memfabric-hybrid`，Mooncake 侧 memfabric 是环境变量不单独建模；默认检索仓配置为
`vllm-ascend` 并在文档说明。

## 0. 结论摘要

- **平台**：Mooncake 在 GitHub；memcache 在 GitCode `Ascend/memcache`；CANN 是 GitCode
  `cann` 组织（101 仓）；`Ascend/pytorch`（TorchNPU）在 `Ascend` 组织；`memfabric_hybrid`
  在 `Ascend` 组织。采集需新增 `GitcodePuller`（REST + git）。
- **CANN 固定仓**：第一批 10 个——`hccl`、`hixl`、`runtime`、`ge`、`ops-transformer`、
  `ops-nn`、`opbase`、`asc-devkit`、`shmem`、`Ascend/pytorch`（torch_npu）；诊断工具
  `asc-tools`、`oam-tools` 建议同批（共 12）；第二批 `hcomm`、`metadef`、`ops-math`、
  `Ascend/op-plugin` 等。
- **版本矩阵**：镜像 `build-info.json` 为主证据；**build-info 有就以其为准，缺失/
  not found 就缺失，不跨平台/不跨证据回填**；旧镜像才走 history/env/requirements。
  行 = 镜像/tag（含 platform）；**rc 镜像也入矩阵**；矩阵只做依赖查询，不驱动下载。
- **代码缓存**：**可配置最早版本**（不是最近 N），从 0.18 起；`vllm-ascend` 看护 rc，
  vllm / Mooncake / memcache / memfabric / CANN 固定仓 / torch_npu 只拉 release；
  每个仓维护 `main` 分支；检索返回 tag 发布日或 commit 日期。
- **0.18 与 Mooncake 主仓**：v0.18.0 镜像从公开 `kvcache-ai/Mooncake`（v0.3.9）源码
  构建；v0.11–v0.18 均为主仓。更早：v0.9.0-dsv3.2 安装本地 `mooncake*.whl`（来源非
  主仓）、v0.9.1/v0.10 无 mooncake。因此 **0.18 起看护，0.18 之前不看护**；文档如实
  说明早期版本可能不在主仓；若把 `min_version` 配到 0.18 之前，mooncake 可能缺失。
- **memfabric**：`memfabric` 只记录 build-info 的 `memfabric`（包 `memfabric-hybrid`）；
  Mooncake 侧 memfabric 是环境变量/transport 配置，不是独立包，不建模。
- **检索隔离**：`repo` 逗号多仓；未指定 → 默认仓（先配置 `vllm-ascend`，文档说明）；
  `all` 暂缓；不加 `related`；SKILL 引导"先矩阵、后定向检索"。

## 1. 实证与范围

### 1.1 平台与仓库

| 项目 | 平台/仓库 | 观察 |
|---|---|---|
| Mooncake | GitHub `kvcache-ai/Mooncake` | C++ 为主，~83MB，41 tags；Releases 含 `v0.3.x` 与 `npu-v0.3.x` |
| memcache | GitCode `Ascend/memcache` | C++，16 tags（`v1.0.1`…`v1.3.1`、`memcache_release_0.1.0`），39 issues/32 PRs；PyPI `memcache-hybrid` |
| memfabric | GitCode `Ascend/memfabric_hybrid` | PyPI `memfabric-hybrid`；MemCache 底座；1.3.1 与镜像 build-info 一致 |
| torch_npu | GitCode `Ascend/pytorch` | TorchNPU 适配插件；**1293 issues/2061 PRs、266 tags、master**；另有 `Ascend/op-plugin`（算子适配） |
| CANN | GitCode `cann` 组织 | 101 仓、77.32K issues/170.06K PRs；需固定仓，不做全组织 |

GitCode 关键接口：`GET /repos/{o}/{r}/issues`（`state=all`、`sort=updated`、`since`、
`page`、`per_page<=100`、`search`）；`/issues/{n}/comments`；仓库级
`/issues/comments?since=`；`/issues/{n}/pull_requests` 与 `/pulls/{n}/issues`；
`/pulls`（`state=all/open/closed/merged`、`since`、`sort=updated`）；`/tags`（name/commit
date）；`/search/issues`。**无 timeline、无 v5 Releases**。PAT 必需（匿名实测 429；
默认 400/分、4000/时）。代码用 git（`ls-remote`/浅克隆；archive URL 实测 404）。

### 1.2 镜像 build-info（矩阵主证据）

vllm-ascend 构建末尾运行 `tools/image_versions/collect.py`，写
`/usr/share/vllm-ascend/build-info.json`（schema v2）。实测 `v0.35.0rc1` / `-a3` /
`-a5` 的 build-info 在最后 0.1MB 小层，无需拉整镜像，含：

- `cann 9.3.0.P253`、`vllm 0.35.0+empty`（commit `4cc0dd4c…`）、
  `vllm_ascend 0.35.0rc1`（commit `4ec48886…`）、`torch 2.13.0+cpu`、
  `framework_pt_adapter 2.13.0.post1+dev20261216`、`triton_ascend 3.6.0+dev20261215`、
  `mooncake 0.3.14.post1`、`memfabric 1.3.1`、`memcache 1.3.1`、
  `flash_linear_attention_npu 26.11.0.dev…`、`flash_attn_npu 0.6.0.post2+…`；
  a5 额外 `deep_gemm_*`/`deep_ep_ascend`/`deep_select_ascend`/`deep_jit_cache_a5`
  （部分 `not found`）；a3 history 有 `flashinfer-ascend-a3`。
- 采集清单来自 `commands.json`；`probes` 含 `cann_version.py`、
  `python_package_version.py`、`git_commit.sh`。
- 旧镜像（v0.18.0/v0.22.1rc1/v0.23.0）**没有** build-info，需回退 history/env。

### 1.3 CANN / torch_npu 旧包 → 现仓映射与固定仓

| 旧包 | 现仓 | 建议 |
|---|---|---|
| `hccl` | `cann/hccl`；相关 `hcomm`（通信域/资源管理）、`shmem`（共享内存）、`asc-comm` | **必选** `hccl`、`shmem`；`hcomm` 第二批 |
| `hixl` | `cann/hixl`（PD 分离、RL 参数切换、单边 D2D/D2H/H2D） | **必选**（问题频发） |
| `runtime` | `cann/runtime`（设备/流/内存、性能采集、算子 dump、日志）；`cann/driver` | **必选** `runtime`；`driver` 按需 |
| `opp` | `ops-transformer`（attention/MoE）、`ops-nn`（matmul/activation）、`ops-math`、`opbase`（算子基础框架/调度） | **必选** `ops-transformer`、`ops-nn`、`opbase`；`ops-math` 第二批 |
| `opp_kernel` | 无独立仓；`ops-*` kernel 实现 + `asc-devkit` | 由 `ops-*` + `asc-devkit` 覆盖 |
| `compiler` | 无独立开源仓（Bisheng 未开源）；`ge`（图编译/执行）、`asc-devkit`（编译工具链） | **建议** `ge` + `asc-devkit` |
| `toolkit` | `asc-tools`（CPU 调试、ELF/源码检查）、`oam-tools`（故障信息收集、AI core error 分析、性能采集） | **建议** `asc-tools` + `oam-tools` |
| `opensdk` | 无一对一；`asc-devkit`/`asc-comm`/`atvoss` | 首期不单独看护 |
| `fwkplugin` | PyTorch 适配即 `Ascend/pytorch`（TorchNPU）；算子插件 `Ascend/op-plugin` | **必选** `Ascend/pytorch`；`op-plugin` 第二批 |

**第一批（10 个）**：`hccl`、`hixl`、`runtime`、`ge`、`ops-transformer`、`ops-nn`、
`opbase`、`asc-devkit`、`shmem`、`Ascend/pytorch`（torch_npu）。
**诊断工具（2 个，建议同批）**：`asc-tools`、`oam-tools`（合计 12 个）。
**第二批候选**：`hcomm`、`metadef`、`ops-math`、`Ascend/op-plugin`、`atvoss`、`catlass`。
说明：`torch_npu` 的仓是 `Ascend/pytorch`（不是 `cann/` 下）；它 1293 issues/2061 PRs、
266 tags，体量不小，`min_version` 必须配置；`op-plugin` 是算子适配插件，按需再加。

### 1.4 多平台 CI 实证

`vllm-ascend` 的 `schedule_image_build_and_push.yaml` 按平台矩阵构建：
`Dockerfile`（A2）、`Dockerfile.openEuler`、`Dockerfile.a3`、`Dockerfile.a3.openEuler`、
`Dockerfile.a5`、`Dockerfile.a5.openEuler`、`Dockerfile.310p`、`Dockerfile.310p.openEuler`，
suffix 对应 `''`/`openeuler`/`a3`/`a3-openeuler`/`a5`/`a5-openeuler`/`310p`/
`310p-openeuler`；nightly 另按 a2/a3/a5 单独构建；镜像 tag 带平台后缀。

实测 `v0.35.0rc1`（Dockerfile）、`-a3`、`-a5`：
- 核心组件版本一致（cann/vllm/vllm_ascend/torch/torch-npu/triton/mooncake/memfabric/
  memcache/flash-linear-attention/flash-attn）；
- 平台专属项不同：a5 有 `deep_gemm_*`/`deep_ep_ascend`/`deep_select_ascend`/
  `deep_jit_cache_a5`，a3 有 `flashinfer-ascend-a3`（history），FLA 包按
  `flash-linear-attention-npu-a2/a3/a5` 区分。

→ 多平台 tag 差异**实证存在**；矩阵按镜像/tag 存行，平台缺失不互填。

### 1.5 0.18 与 Mooncake 主仓（实证）

| 版本 | 镜像 history 证据 |
|---|---|
| v0.9.0-dsv3.2 | `if [ -f ./mooncake*.whl ]; then pip install ./mooncake*.whl; fi`（本地/非主仓构建产物） |
| v0.9.1、v0.10.x | 无 mooncake |
| v0.11.0–v0.14.x | `git clone --depth 1 --branch v0.3.7.post2 https://github.com/kvcache-ai/Mooncake` + `cmake -DUSE_ASCEND_DIRECT=ON` |
| v0.15.0–v0.17.x | 同上，`MOONCAKE_TAG=v0.3.8.post1` |
| **v0.18.0** | 同上，`MOONCAKE_TAG=v0.3.9`，**已是公开主仓** `kvcache-ai/Mooncake` |
| v0.22.1rc1 | 同上，`MOONCAKE_TAG=v0.3.9` |
| v0.23.0 | `pip install mooncake-transfer-engine-npu==0.3.11.post1` |
| v0.35.0rc1 | `pip install mooncake-transfer-engine-npu===0.3.14.post1` |

结论：**0.18 已切回/使用 Mooncake 主仓**；0.11 起即主仓，0.9.0-dsv3.2 是本地 wheel。
因此 **0.18 起看护，0.18 之前不看护**；文档如实写"早期版本（<0.18）可能使用非主仓
构建或无 mooncake；历史不看护；若 `min_version` 配到 0.18 之前，mooncake 可能缺失"。
配置校验在 `min_version < v0.18.0` 时打警告。

### 1.6 memfabric（按确认简化）

- 镜像 build-info 的 `memfabric` 字段来自 `memfabric-hybrid`（`Ascend/memfabric_hybrid`），
  MemCache 的底座；矩阵只记录这个 `memfabric`。
- Mooncake 侧的 memfabric 是 Mooncake 的**环境变量/transport 配置**，不是独立包，不单独
  作为组件版本建模，也不与 `memfabric-hybrid` 混淆。

## 2. 检索隔离（最终口径）

```text
POST /search   repo: str | None      # 逗号分隔多仓；省略 → search.default_repos
               component / version / filters 语义不变
               返回每条结果的 repo、日期；响应带 scope.repos
```

- **未指定 `repo`** → 使用 `search.default_repos`；**先配置 `["vllm-ascend"]`**，文档
  明确：默认只查 vllm-ascend；需要 vllm/CANN/其他仓时显式传 `repo`。**不默认全量**。
- **`repo=a,b`** → 严格只查这些仓（逗号分隔）；召回侧下推；零结果提示换仓。
- **`all`**：暂缓（CANN 量大、配额压不住；可行性另议）；文档说明当前不支持默认全量。
- **不加 `related`**：避免隐式跨仓污染；跨仓由矩阵 + 显式多仓列表决定。
- **SKILL 引导**：先查版本矩阵（`companion`/`version`/`matrix`）确定组件/版本/依赖，
  再按 `repo` 定向 `search`。
- `repo` 命名：`vllm-ascend`、`vllm`、`mooncake`、`memcache`、`memfabric`、
  `Ascend/pytorch`、`cann/hccl` 等；与 `code --repo`、`/repos` 共用（存储做安全 slug）。
- 日期返回：`/search` 已有 `created_at`/`resolved_at`，补 `updated_at`/`repo`；
  `/code/*` 返回 `version`/`commit`/`date`；`/version`/`/companion` 返回发布/镜像日期。

## 3. 版本矩阵（依赖查询表）

### 3.1 规则

1. **build-info 优先且权威**：有 build-info 的镜像只填其中出现的组件；`not found`/
   缺失 → 缺失（null），**不跨平台、不用 env/history/其他镜像回填**。
2. **旧镜像回退**（无 build-info）：env/build history → release notes/requirements →
   人工；`evidence` 标注来源；源码构建的 mooncake 取 history `MOONCAKE_TAG` +
   `source_url`，不用 pip 包名硬套；v0.18 之前不保证 mooncake（见 §1.5）。
3. **行 = 镜像/tag**：`platform`/`dockerfile`、`image_created`、`tag`、`image_digest`；
   同版本多平台各自成行，不合并；**rc 镜像也入矩阵**。
4. **组件键**：`cann`、`vllm`、`vllm_ascend`、`torch`、`torch_npu`、`triton_ascend`、
   `mooncake`、`memfabric`（`memfabric-hybrid`）、`memcache`、`flash_*`、`deep_*` 等；
   保留旧固定列兼容。
5. **版本规范化**：去 `+local`（`0.35.0+empty`→`0.35.0`、`2.13.0+cpu`→`2.13.0`），
   保留 raw；CANN `9.3.0.P253`、`9.3.0-beta.2` 保留；`v0.3.14.post1` 保留。
6. **反查**：`companion?component=mooncake&version=0.3.14.post1` → 含该版本的
   vllm-ascend 镜像行；`/matrix` 返回通用 components + evidence。
7. **memfabric**：只记录 build-info 的 `memfabric`（`memfabric-hybrid`）；Mooncake 的
   memfabric 环境变量不建模（见 §1.6）。

### 3.2 维护

- `fetch_image_config` 增取 build-info：manifest → config/history → 定位
  `collect.py` 层（或末尾小层）→ 读 0.1MB 层 tar；按 manifest digest 缓存。
- `build_rows`：build-info 填 `components`；无 build-info 走旧回退；gap 报告区分
  "旧镜像无 build-info"与"build-info 明确 not found"。
- 矩阵不再驱动 `build_*_snapshots` 的版本选择；只服务依赖查询/版本对照。

## 4. 代码缓存：最早版本 + `main` + 日期

- `code.repos[]`：`id`、`host`、`repo`、`component`、`min_version`（**可配置最早版本**，
  不用最近 N）、`include_rc`（仅 vllm-ascend）、`main_ref`、`index_dirs`、
  `exclude_dirs`、`extensions`、`max_total_mb`。
- **选择规则**：版本 >= `min_version` 的 tag；vllm-ascend 含 rc（同 core 的 rc 也纳入），
  其他仓只 release（排除 rc/beta/pre/dev；`.post` 算 release）。**不按时间窗口/最近 N**；
  实际使用时，版本往往跟着业务和模型走，而不是按时间统一淘汰，所以用最早版本下限
  （`min_version`），而不是"最近 N 个"。`min_version` 配到 0.18 之前时告警
  （mooncake 可能缺失）。
- **初始 `min_version` 建议**（逐仓可配，待 0.18 行 build-info 回填确认）：
  - vllm-ascend：`v0.18.0`（含 0.18 线 rc）；
  - vllm：`v0.18.0`（release）；
  - Mooncake：`v0.3.8.post1`（覆盖 0.18.0rc1）或 `v0.3.9`（覆盖 0.18.0 release）；
  - memcache：`v1.0.4`（v0.18 requirements 的 `memcache_hybrid==1.0.4`）；
  - memfabric：`v1.0.8`（v0.18 requirements 的 `memfabric_hybrid==1.0.8`）；
  - `Ascend/pytorch`、CANN 固定仓：按 v0.18+ 镜像里出现的最低版本回填。
- **`main` 分支**：每个 repo 维护默认分支快照（`main`/`master`；meta 记实际分支与
  HEAD commit）；每次更新刷新；`code --version main` 可查；用于验证 vllm-ascend 未合入 PR。
- **日期返回**：tag 快照 `date` = release 发布日或 tag/commit 日；`main` 快照
  `date` = HEAD commit 日；`/code/versions` 返回 `versions:[{version,date,commit}]` +
  `branches:[{name,commit,commit_date,is_default}]`；`/code/search`、`/code/file`、
  `/code/diff` 返回 `version`/`commit`/`date`；文档/issue 补 `updated_at`/`repo`。
- **获取**：GitHub codeload zip（tag/分支）；GitCode `git ls-remote` + 浅克隆（或本地
  bare 仓 `git archive`）；不用 GitCode archive URL。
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
- 限流：PAT、400/分、4000/时；401 换 token、429 退避；CANN 固定仓；`Ascend/pytorch`
  体量大（1293 issues/2061 PRs），先按 min_version 窗口与固定仓预算评估。
- 日历：GitCode `/tags`（commit date）生成；GitHub Releases 照旧；`main` 日期来自 git。
- 范围：`Ascend/memcache`、`Ascend/memfabric_hybrid`、`Ascend/pytorch`、Mooncake、CANN
  固定仓。

## 6. 分阶段（修订）

| 阶段 | 内容 | 估算 |
|---|---|---|
| P0 | GitcodePuller + 固定仓（CANN 10/12、memcache、memfabric、Ascend/pytorch、Mooncake）；repo 字段/回填；`repo` 逗号隔离 + 默认仓配置（vllm-ascend）；SKILL 先矩阵后检索；`main` 快照与日期 | 7~10 人日 |
| P1 | 召回下推（repo/component 列 + FTS JOIN + 回填）；`/repos`；`/code/*` 日期/分支；`/version`/`/signature-search`/`/title` repo 支持 | 5~8 人日 |
| P2 | repo profile 全量缓存（min_version 规则、GitHub zip/GitCode git、预算/清理）；CANN 仓索引收敛；C++ 基础增强；符号表隔离 | 5~8 人日 |
| P3 | build-info 矩阵（抓取/通用 components/证据/反查/平台行/rc）；旧镜像回退；`companion`/`/matrix` 扩展 | 3~5 人日 |
| P4 | 第二批仓、issue 自动打标、C++ 语义索引、`all` 可行性 | 按需 |

## 7. 待确认/已确认

- 已确认：第一批加 `shmem`、`Ascend/pytorch`；默认仓 `vllm-ascend`（文档说明）；
  最早版本可配（不用最近 N）；Mooncake 0.18 主仓、早期不看护；`memfabric` 简化；
  rc 入矩阵；矩阵按镜像行。
- 待定：`Ascend/pytorch` 是否同时带 `Ascend/op-plugin`；CANN 固定仓最终名单与
  `min_version` 初始值（待 0.18 行 build-info/requirements 回填）；`all` 可行性。

## 8. 风险

- CANN 固定仓 + `Ascend/pytorch` 的 issues/PRs 体量仍需 token 统计；12 个仓可能上万条；
- GitCode 无 timeline/Releases：REFERENCES 与日历完整度弱于 GitHub；
- 早期源码构建的 Mooncake 无 dist-info；0.18 前不看护；`min_version` 配早会缺 mooncake；
- 多平台 build-info 平台专属项不同，聚合会失真；必须按镜像/tag 存行；
- `main` 快照与 tag 快照日期语义不同（commit date vs release date）；
- 默认仓只配 vllm-ascend 时，vllm/CANN 问题需 agent 显式切仓；靠 SKILL 引导兜底。
