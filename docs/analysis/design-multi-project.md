# 设计评估：多项目扩展（Mooncake / memcache / CANN）

状态：**评估提案，待确认仓库事实与决策点**（2026-12-22）。本文回答两件事：
把开源仓从 vllm + vllm-ascend 扩到再加 Mooncake / memcache / CANN，现有代码与接口
要怎么改；检索层级上有没有优化空间。

## 0. 结论摘要

- **采集**：GitHub 源本身是 repo 参数化的，加 `sources` 即可拉 issues/PR/评论/time­line
  入库；但**组件推断、版本提取、日历上界、配套矩阵、代码仓白名单、图版本实体**都还是
  两仓假设，不补会得到"能搜到但版本/源码/链路半残"的数据。
- **检索**：最大风险不是 lane 不够，而是**缺"项目/仓库"维度**。`component` 兼任
  "来源仓"与"问题主题"，多仓后两者分离；lane 仍保持 case / reference 两条，项目做成
  **分面（project）**而不是第三条 lane。当前 component 过滤在召回后执行——vllm 占存量
  79%，新仓再加进来会被淹没，必须**召回侧下推 + 项目配额/相关项目组**。
- **版本**：引入**版本域**（一个项目一条版本线，日历按仓生成）；现有
  vllm-ascend 星形配套矩阵保持不动，**不要把 Mooncake/memcache 硬塞成矩阵列**；
  "主题相关"用 `related_projects` 单独表达。
- **代码缓存**：`VersionedCode` 路径半通用，但索引目录、构建脚本、API 白名单写死
  vllm 系；需 repo profile + 通用快照构建器 + C++ 索引增强。CANN 的托管来源与仓库规模
  是前置风险（见 §1 事实核查）。
- **图**：Issue/PR/Release 节点与 FIXES/REFERENCES/MERGED_IN 已天然多仓（带 `repo`）；
  补每仓日历即可让 issue→PR→release 链路生效；`Version` 实体缺 repo/domain 需补。
- **工作量**（不含 CANN 非 GitHub 适配与 C++ 语义级索引）：约 10~18 人日，分四段。

## 1. 先核实的事实（2026-12-22）

| 项目 | GitHub 仓 | 观察 | 对设计的影响 |
|---|---|---|---|
| Mooncake | `kvcache-ai/Mooncake` | C++ 为主（含 Python、Rust 子目录），仓库 ~83MB；有 Releases：`v0.3.14`、`npu-v0.3.14.post1`（NPU 专用 wheel 单独发版） | 版本线有两条（通用 `v0.3.x` + `npu-v0.3.x`）；代码快照需覆盖多个子目录；`classify_version` 把 `post` 判成 pre，但 GitHub `prerelease=false`，应以 Releases 标记为准 |
| memcache | `HMS-lab/memcache`（描述：Fork of `gitcode.com/Ascend/memcache`） | C++，~9.7MB；**无 tag、无 Release**；GitHub 上有 15 个 open issue，6 个 fork；另有 `HMS-lab/memcache-wiki` | 若只认 GitHub，则 issues 可采、代码只能按分支/commit 快照、没有日历；原始仓在 GitCode，issue 是否都在 GitHub 需确认 |
| CANN | **GitHub 上没有 `Ascend/cann`**（Ascend 组织下 `cann*` 仅 `cann-container-image`、`canncamp`、`cann_op_contrib`；gitcode.com/Ascend/cann、gitee.com/ascend/cann 均 404） | 未找到官方 GitHub 主仓；CANN 代码/issue 可能在 GitCode/Gitee 或内部镜像 | **当前 `GithubPuller` 无法采集非 GitHub 托管**；CANN 需先确认仓库 URL/平台与可用 API，或另写 source adapter |

> 结论：Mooncake 可直接按 GitHub 源接入；memcache 需要确认是接 GitHub 镜像还是 GitCode
> 原仓（后者要新适配器）；CANN 是前置阻塞项，不能按"再加一个 GitHub 仓"估。

## 2. 现有代码的两仓假设（改动依据）

| 层 | 现状（file:line） | 多仓后果 |
|---|---|---|
| 组件推断 | `default_component_for_repo` 只认 vllm-ascend/cann/pytorch/vllm，其余回落 `owner-repo`（`components.py:64-77`） | `kvcache-ai/Mooncake` → `kvcache-ai-mooncake`，与查询 `component:version` 失配 |
| 版本提取 | 正文只提取 `COMPONENTS` 六个组件的版本（`components.py:13-28`）；标签版本正则只认 `0.x`（`github_pull.py:50`、`:1117-1123`） | Mooncake/memcache/CANN 无 `version_span.min`；CANN `8.x` 标签被忽略 |
| 查询期版本上界 | `_calendar_for` 只认两个 source_id 前缀（`search.py:381-397`）；`--all-repos` 只列两仓（`build_release_calendar.py:223-224`） | 新仓 `span_max` 永远空，旧 issue 不随版本衰减 |
| 配套矩阵 | 以 vllm-ascend 为行键的固定六列宽表（`companion.py:40-58`、`:74-80`）；来源是 quay 镜像（`build_companion_matrix.py:136-142`） | 新仓无字段；加列也不生效，且语义会退化成"镜像里碰巧装了什么" |
| 代码仓库 | `VersionedCode` 任意 repo 名可映射到 `data/code/{repo}`（`code_index.py:86-106`），但索引目录固定 `csrc`/`vllm_ascend`（`:67`、`:392-393`）；grep 只扫 `.py/.cpp`（`:341-343`）；符号表/构建脚本只服务 vllm 系（`build_code_snapshots.py:139-169`、`build_vllm_snapshots.py:37`） | 新仓放进去也索引不到；`--repo` 白名单仅两仓 + fork/img（`api_code.py:33-55`），`repo=all`、diff 前缀均写死（`:91-99`、`:191-213`） |
| 图 | Issue/PR/Release 带 `repo`，FIXES 支持跨仓 `owner/repo#N`，MERGED_IN 按 PR 所属仓日历（`graph.py:105-110`、`:408-418`）；`load_release_calendars` 扫描全部 `release_calendar*.json`（`graph_rels.py:116-140`） | 结构已就绪；只缺新仓日历；`Version` 实体无 repo/domain（`graph.py:51-67`） |
| 标签 | 56 个标签（40 domain / 16 purpose），且只有 5 篇 PDF 有标签；GitHub issue 不打标 | 不能当项目轴；新增 Mooncake/CANN 主题标签后也需先让 issue 能打标 |
| 检索过滤 | component 过滤在召回后执行（`search.py:146`、`:534-558`）；lane 只按 `doc_*` 分（`config.py:276-278`） | 显式 component 过滤可能被 top-50 占满而"误伤"；新仓更易被 vllm 淹没 |

## 3. 目标模型：project 与 component 分离

新增**项目/仓库维度 `project`**，与 `component` 分工：

| 维度 | 语义 | 取值 | 用途 |
|---|---|---|---|
| `project` | 文档的**来源项目**（provenance） | `vllm-ascend` / `vllm` / `mooncake` / `memcache` / `cann`（= GitHub 源 id）；文件型文档为空 | 项目过滤、日历、代码仓、互串范围、配额 |
| `component` | 文档主**组件/主题** | 现有六组件 + `mooncake`/`memcache` | 版本上下文（companion）、兼容查询、可选过滤 |
| 主题标签 | 交叉主题 | Mooncake / KV transfer / HCCL 等 | 跨项目主题关联，不承担项目归属 |

实现建议：

1. **project 值 = GitHub source id**（已有 `vllm-ascend`/`vllm`，新增源直接用 `mooncake`/
   `memcache`/`cann`）。source 同仓可另配 `component`（缺省=项目），`source_id` 不变。
2. 文档写 `project`：`GithubPuller._to_doc` 写 `extra.project = self.id`；`ingest`
   落 `docs.project` 列 + chunk meta `project`（`ingest.py:32-49`、`:199-222`）。
   存量 73k 文档回填：`github:<repo_slug>:` → source 配置映射；文件型为空。
3. 检索期兼容：`filters.project` 精确/`projects` any-of；旧 `component` 语义保持不变
   （仍是硬过滤），但**组件名等于 project 值时同时视为项目范围**（vllm-ascend 兼容）。
4. 别名与相关项目放配置（`projects` 段，可缺省）：
   ```json
   "projects": {
     "aliases": {"mooncake": ["mooncake", "transfer engine", "mooncake-transfer-engine"],
                 "cann": ["cann", "ascend cann"]},
     "related": {"vllm-ascend": ["mooncake", "memcache", "cann"],
                 "mooncake": ["vllm-ascend"], "memcache": ["vllm-ascend"],
                 "cann": ["vllm-ascend", "vllm"]}
   }
   ```
   `related` 表达**主题相关**，与配套矩阵（版本兼容）不是一回事。

> 为什么不能把 Mooncake 作为 vllm-ascend 的 component 硬过滤：存量 vllm-ascend 里
> 标题含 Mooncake 的 issue 有 271 篇；Mooncake 仓加入后，这类问题既会来自 Mooncake 仓，
> 也会来自 vllm-ascend 集成代码。单值 component 无法同时表达两个来源，必须让 project
> 与主题分离。

## 4. 检索层级优化空间

### 4.1 分层：lane 不动，project 做分面

- **lane**（case / reference）继续按 `source_type` 派生，不加第三条 lane。
- **project** 是正交分面：
  - 显式 `project`/`projects` 或 `component:version` 指向某项目 → 主结果硬过滤到该项目
    （保持旧行为），**并在响应中增加 `related_projects` 分组**：从 `related` 项目取
    高相似少量命中（如 3 条，阈值 0.6~0.75，独立分组不占主列表），解决
    "vllm-ascend 的 KV transfer 问题要看 Mooncake 仓"；
  - 查询文本含项目词（aliases）→ `detected_projects` 仅作提示/轻量加权，**不自动硬过滤**
    （"Mooncake" 既可能是 Mooncake 项目，也可能是 vllm-ascend 的 Mooncake Connector）；
  - 无项目查询 → 全项目参与；可选 `retrieval.project_quota` 或每项目保底席位，防止
    vllm 占满 top_k。
- **相关项目组**复用 lane 互串机制（`search_layered` 已做 `related_references`/
  `related_cases`），新增 `related_projects` 字段；跨项目命中**不套用目标项目的
  version_ref**（避免拿 vllm-ascend 版本压 Mooncake 文档）。

### 4.2 过滤下推（比调权更确定）

当前 component/项目过滤只在召回后（`search.py:534-558`）。多仓后必须：

- LanceDB 向量表增加 `project`、`component` 结构化列（`vectorstore.py:184` 的 `_row`、
  `:240-255` 的 `search` 加 where）；旧库无列时沿用 lane 的"扩容召回 + 后过滤"兜底，
  回填脚本类似 `backfill_lane.py`；
- FTS 在 SQL 内 JOIN docs 按 `project`/`component` 过滤，且在 LIMIT 前（`search.py:459-474`
  已有 lane 下推先例）；
- `filters` 的显式项目/组件过滤全程下推；未下推的旧库走扩容倍数，行为正确但费召回。

### 4.3 版本按项目隔离

- `target_version` 只作用于**同项目**文档；禁止回退到其他项目的 `target_version`
  （现有 `search.py:288-293` 的回退在多版本线下会拿 vllm 版本打 CANN/Mooncake 分）。
- 日历按仓生成（`_calendar_for` 改为从 source_id 解析 repo + source 配置，不再 if/elif）；
  `--all-repos` 从启用的 GitHub 源派生；**`maintain.py update` 也应带日历步**（当前
  update 不含日历，仅 deploy 含）。
- 版本形态：`classify_version` 优先信任 GitHub `prerelease` 标记（`npu-v0.3.14.post1`
  当前会被判成 pre，但它是正式 NPU 发布）；CANN `8.1.RC2` 的 rc 语义要保留。
- 版本权重参数（`version_sigma`/`half_life_days`）可做项目级覆盖；先默认共用，观察
  Mooncake 快迭代与 CANN 长周期差异后再标定。
- 配套矩阵：保留 vllm-ascend 星形矩阵（CANN 已是其中一列）；**Mooncake/memcache 不做
  矩阵列**，其跨项目版本兼容若需要，另建 `compat_edges`/版本域（P2）。

### 4.4 置信度与标签

- `reliability` 按 source_type/status 共用，无需按项目拆表；**项目匹配不进 `w_rel`**
  （权威≠相关），用分面/配额/独立 `project_prior` 表达。
- `w_hist` 已按 `doc_id`（含 repo）隔离；反馈开闸时再补 per-lane/project n_min。
- 标签：新增 Mooncake / Memcache / KV transfer / CANN 主题 domain 标签，但**issue 当前
  不打标**；若要做主题轴，需先在 GitHub 来源启用"标题/正文命中词典"的轻量自动打标
  （现有自动打标只在文件型来源）。项目轴不应塞进 tag tier（会破坏 `/tags` 契约）。

### 4.5 接口层（全部加性）

```text
POST /search  新增 project / projects、filters.project、filters.projects；
              返回 project、detected_projects、related_projects、可选 facets.projects
POST /reference  可选 project（参考文档仍以 doc_* 为主，project 低优先）
GET  /projects  新增：项目列表（id/repo/component/文档数/版本/related）
GET  /version   支持 project 简名或完整 repo；无日历返回 calendar_loaded=false，不错读
GET  /tags      保留 groups 结构；新增 projects 统计（可选）
GET  /tags/{tag}/docs、POST /tags/match  可选 project
POST /signature-search、GET /title  可选 project（component 现有语义不变）
GET  /code/*    repo 白名单从 code profile 动态生成；repo=all 动态；diff 前缀动态
```

- 兼容性红线：不改 `component` 现有硬过滤语义、不改 `/tags` 的 `groups` 结构、不把
  `filters` 未知键改为报错、不删旧字段。
- skill：`search`/`reference` 增加 `--project`；`tags docs`/`context` 可选 `--project`；
  `fmt_search` 显示 project / related_projects；`code --repo` 接受项目 id；SKILL.md
  的触发词与分流示例补 Mooncake / memcache / CANN，并明确"项目 vs 组件 vs 版本前缀"。
- 查询语义文档化：`--component` 是硬过滤；`组件:版本` 前缀是版本上下文+配套；
  `--project` 是来源范围；`--version` 仅在与 component/project 联用时参与打分。

## 5. 代码缓存改造

1. **repo profile**（`config.code.repos[]`）：`id`（= project/`--repo` 名）、`repo`、
   `component`、`versions` 或 `versions_source`（`tags`/`releases`/`branch`/`companion`）、
   `index_dirs`、`exclude_dirs`、`extensions`、`symbol_rules`。
2. **存储**：新仓放 `data/code/repos/{id}/`（避免与 `forks/`、`images/`、`vllm/` 撞名）；
   `vllm-ascend`（根）与 `vllm`（`data/code/vllm`）保持原位，兼容现有数据。
3. **构建**：通用 `build_repo_snapshots.py --repo-id <id>`（tag/分支快照 + 索引 +
   符号表）；`build_vllm_snapshots.py` 退化为 vllm profile 适配器。memcache 无 tag →
   `versions_source=branch`（快照 key 用分支或 `branch@sha12`，meta 记 commit）。
   CANN 若不在 GitHub，需先解决来源（GitCode/Gitee adapter 或镜像）。
4. **索引**：`VersionedCode` 按 profile 取 `index_dirs`/`extensions`；默认 `grep` 补
   `.h/.hpp/.cc/.cxx/.c`；符号提取：Python AST 保留，C++ 补 `namespace/class` 限定、
   `ACL_LOG`/`TORCH_CHECK`/`LOG(ERROR)`/`throw` 等报错字面量；环境变量/算子模式按
   profile 配。CANN 大仓按 `index_dirs` 收敛，避免全仓索引（zip 也不宜全量解压）。
5. **符号表**：按仓隔离（或带 repo 标记）；`symbols.json` 目前供签名提取，先保持
   vllm-ascend 主表；新仓表先服务 `code`，验证后再决定是否合并进签名提取。
6. **API/CLI**：`api_code._code_index_for` 动态白名单（profile id + 保留命名空间）；
   `repo=all`/`_split_repo_version`/`code-versions` 动态；`client --repo` 帮助更新；
   `--file`、`diff`、`--per-version` 对新仓自动可用。
7. **版本排序**：`available_versions` 用统一 `version_sort_key`；CANN/Mooncake/npu-v
   混合 tag 不按字典序。

## 6. 版本/日历/配套/图

- **日历**：`build_release_calendar --all-repos` 从启用 GitHub 源生成；`classify_version`
  以 `prerelease` 为准；无 Releases 仓（memcache）可只生成 tags 日历或跳过（版本形态
  返回未知），不要用空日历覆盖旧数据；`maintain update` 加日历步（或并入 update 的
  companion 步附近）。
- **配套**：`companion` 继续回答"vllm-ascend 镜像里各组件版本"；Mooncake/memcache 的
  版本兼容关系另建（`related_projects` 仅主题相关）。CANN 已有矩阵列保留。
- **图**：无需结构改造；补日历后 `MERGED_IN` 自然出现；`build_graph` 应把 `cfg` 传给
  `load_release_calendars`（数据根重定向场景）；`Version` 实体加 `repo`/`domain`
  （避免 vllm 与 vllm-ascend 同名版本混节点）；`fixed_by owner/repo#N` 可补；客户端
  `_resolve_graph_doc` 的简写映射从项目表生成；`client graph chain <project>#<n>`。

## 7. 分阶段建议与工作量

| 阶段 | 内容 | 估算 |
|---|---|---|
| P0 数据与项目底座 | 确认仓库→加 sources/component→`project` 字段与回填→日历与 `_calendar_for`→version 隔离→`/projects`→skill `--project`；测试保持旧契约 | 4~6 人日 |
| P1 检索质量 | project/component 下推（LanceDB 列 + FTS JOIN + 回填）→相关项目组→项目配额/检测→`/version`、`/signature-search`、`/title` 项目支持→文档 | 5~8 人日 |
| P2 代码缓存 | repo profile → 通用快照构建 → 索引目录/扩展名/C++ 基础增强 → API/CLI 动态化 → 符号表隔离 | 4~7 人日 |
| P3 质量增强（按需） | issue 自动打标/主题标签、项目级置信度参数、C++ 语义索引（ctags/tree-sitter）、版本域/bundle 矩阵 | 3~8 人日 |

不含：三仓 issues 全量回填与嵌入、CANN 非 GitHub 适配、CANN 全仓索引/硬件资源评估。

## 8. 开工前必须确认

1. **三个仓的准确 URL/托管平台**：
   - Mooncake 是否就是 `kvcache-ai/Mooncake`（含 `npu-v*` 发布）？
   - memcache 是 `HMS-lab/memcache`（GitHub 镜像、无 tag）还是 GitCode 原仓？issue 采哪边？
   - CANN 指哪个仓/平台（GitHub 无官方主仓；是 GitCode/Gitee 的某个仓，还是内部镜像）？
     若不在 GitHub，需要新增非 GitHub source adapter（或上游镜像）。
2. **版本形态**：Mooncake 是否要同时覆盖 `v0.3.x` 与 `npu-v0.3.x`？memcache 版本从哪来
   （tag/分支/commit/标签）？CANN 的版本是 8.x 发布线还是随安装包？
3. **代码快照取舍**：Mooncake/memcache 是否全仓快照？CANN 是否只索引指定目录、是否接受
   按分支/commit 快照（无 tag 时）？
4. **跨项目关系**：`related_projects` 默认关系（vllm-ascend ↔ mooncake/memcache/cann）是否
   符合预期？Mooncake/memcache 与 vllm-ascend/CANN 的版本兼容关系是否有权威来源（否则
   不做配套矩阵列）？
5. **验收查询**：请给 3~5 条目标查询（例如 "vllm-ascend:0.23.0 PD 分离 KV transfer 超时"、
   "mooncake 0.3.14 transfer engine RDMA timeout"、"memcache DRAM_cache OOM"），作为
   分道/相关项目/版本隔离的回归集。

## 9. 风险

- **CANN 来源不在 GitHub**：当前采集/代码快照全依赖 GitHub API，直接加配置不可行；
- **vllm 存量占比 79%**：不做下推/配额时新仓很容易被淹没；只加项目过滤又会把
  "vllm-ascend 里的 Mooncake 问题"排除，必须同时做相关项目组；
- **版本误配**：不按项目隔离 target_version 时，一个 vllm 版本会被拿去比 CANN 8.x /
  Mooncake 0.x，压低或抬高不相关项目；
- **标签/主题**：issue 未打标、注册表演化不足，不能把 topic 当项目轴；
- **C++ 索引质量与规模**：现有 `_CPP_DEF_RE` 仅粗定位；CANN 大仓全量索引成本高，需先
  评估仓库规模与子目录范围；
- **兼容性**：`component` 语义、`/tags` 结构、旧客户端 payload 需保持；改动走加性字段。
