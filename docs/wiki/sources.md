# 数据来源

知识库的数据来自两个方向：GitHub / GitCode 社区自动采集，以及业务侧的人工导入。两者在
`config.json` 的 `sources` 列表里声明，列表顺序即构建优先级（vllm-ascend 是主
知识库，排第一）。每个来源有独立的 id，决定它的原始数据目录与断点文件位置。

## GitHub 来源

`type: github` 的来源按仓库采集 issues、PRs、评论与 timeline 事件。常用字段：

- `max_issues: 0` 表示全量；`issue_state: all` 同时收 open 与 closed；
- `fetch_comments` / `fetch_timeline` 控制评论与页面提及事件的采集（timeline
  事件是建图 REFERENCES 边的原料）；
- `token_env` 指定读取 token 的环境变量名（默认 `GITHUB_TOKEN`）。

拉取只有**一个口子**：`build_kb.py`（或 `maintain.py` 编排）——范围判断内部完成，
按水位线状态自动分派，无需选择模式：

- **水位线缺失**（首次拉取/检查点重建）→ 全量枚举（CREATED_AT desc，游标断点
  续传，马拉松式），干净走完自动建立水位线；
- **水位线存在**（日常同步）→ 时间窗增量：窗口 = updatedAt ≥ 水位线，从最新往回
  翻，越过窗口下界即停；新增条目 + 状态同步（关闭、重开、正文变化会重拉覆盖）；
- **水位线只在干净走完时推进**——游标卡死、网络中断等中途失败不推进，下次拉取
  原窗口重试（已拉条目幂等跳过）；增量窗口本身支持断点续传（checkpoint 记窗口
  起点与游标）；
- `--since <ISO8601>` 显式覆盖窗口起点，用于水位线修复或历史补采；建议比预期
  缺口起点再早几天以覆盖边界条目；
- `--quick` 本次窗口走查切 GraphQL 大页（内联评论，REST 配额消耗最小）——
  大窗口补采（常与 `--since` 搭配）加速用，不改 `incremental_transport` 配置；
  文件型来源忽略；
- `--incremental` 是兼容别名（无行为差异——增量即默认行为）。

两个修复动词不走范围判断：`--pull-missing`（对账审计：从头枚举全历史，跳过
raw/checkpoint 已有编号，只拉缺失）与 `--numbers 9749`（REST 定向补拉，无需
GraphQL token）。

窗口走查的传输默认按来源配置 `incremental_transport` 选择：`rest`（默认，
issues+PRs 一条端点统一服务端过滤，候选枚举轻量，仅新增/重拉条目才逐条完整
获取）或 `graphql`（内联评论大页）。`--quick` 是它的运行时覆盖（优先于配置，
不改文件）；大窗口补采切 graphql、稳态增量走 rest——传输声明见适配器的
`CONFIG_KEYS`（`vllm_kb/sources/github.py`）。

维护统一用 `maintain.py`（deploy/update 已编排好模式选择），细分脚本仅在需要
精确控制时使用。弱网调优字段（重试预算 `transport_retries`、分页大小等）写在
来源配置里，中途调整不会让断点失效。

## GitCode 来源（AtomGit）

`type: gitcode` 的来源采集 GitCode（`gitcode.com`，与 AtomGit 同源）仓库的
issues、PRs、评论与关联关系。字段与 GitHub 来源大体对应：

- `repo`：`owner/name`（如 `Ascend/memcache`、`cann/hccl`、`Ascend/pytorch`）；
- `token_env`：读取 PAT 的环境变量名（默认 `GITCODE_TOKEN`）；匿名可读但共享限流，
  采集必须带 token（默认 400 次/分、4000 次/时）。**令牌需具备仓库/Issue/PR 读取
  权限**：实测旧令牌（`read_*` scope，且「配置访问令牌的生效范围」非空）`/user`
  返回 200、但所有 `/repos/...` 返回 403；新令牌（`all_repository/all_issue/all_pr`
  等 `all_*` scope，生效范围留空「未选择」）后 `Ascend/memcache`、`cann/hccl`、
  `Ascend/pytorch` 均 200。遇到 403 先查 `X-OAuth-Scopes` 与令牌生效范围，不是换 header；
- **令牌的「生效范围」与 repo 路径命名空间是两回事**：令牌页「配置访问令牌的生效
  范围（选择组织/个人）」是令牌可见范围；实测选定组织/个人后，对域外**公开**仓的
  API 请求仍会 403，与页面「令牌始终可以读取所有公开的项目」的提示不一致。
  建议令牌生效范围留空「未选择」，并给 `all_*` 读权限；
- **`repo` 必须是 `owner/name`**（如 `Ascend/memcache`、`cann/hccl`、`Ascend/pytorch`）：
  GitCode API 路径的命名空间不能省，省掉会 404 `Route Not Found`，不是权限问题；
- 主动限速 `max_requests_per_minute` / `max_requests_per_hour`：默认 **180/分、
  2400/时**（官方上限 400/分、4000/时的 60~70%，留余量给重试与其他工具）；
  0=关闭（不建议）；429 仍走退避重试；
- `include_prs`、`fetch_comments`、`fetch_associations`（issue↔PR 关联，建图
  FIXES/REFERENCES 用；GitCode 没有 GitHub 式 timeline）；
- `max_issues`、`issue_state`、`deletion_policy` 同 GitHub 来源。

拉取同样走水位线：首次全量枚举（issues + PRs，分页 `per_page=100`），之后按
`updated_at` 时间窗增量；评论/关联按条目补拉；干净走完才推进水位线。GitCode 没有
v5 Releases 列表，版本日历由 `/tags` 的 commit 日期生成（`scripts/build_release_calendar.py`）。

固定采集仓（CANN / torch_npu / MemCache / MemFabric / Mooncake）见
`docs/analysis/design-multi-project.md` 与 `config.example.json` 的 sources 段；
默认 `enabled: false`，按需打开。`memfabric` 只记录镜像 build-info 的
`memfabric-hybrid`；Mooncake 侧的 memfabric 是环境变量，不单独建模。

**Triton-Ascend**（2026-12 新增，强需求）：活跃仓是 GitHub
`triton-lang/triton-ascend`（source id `triton-ascend`，component
`triton-ascend`）；GitCode `Ascend/triton-ascend` 已迁移并停止更新，仅历史参考。
代码 profile `min_version=v3.2.0`（当前 release v3.2.0~v3.6.0.post4）；检索用
`--repo triton-ascend`。

## 业务来源导入

文件型来源把"一个文件"当作"一篇文档"，统一约定：文件被发现后复制进
`data/assets/`（内容寻址、不可变），解析产物进 `data/parsed/`，入库身份由路径
指纹决定——同名路径内容变化会更新原文档，人工标签跟随。文件型文档默认
`verification=unverified`（含 PDF）：来源可信度由置信度模型的官方文档基线承担，
"expert 认证"回归人工本义，需在审核工作台补标（见
[review-console.md](review-console.md)）。

| type | 放置目录 | 说明 |
|---|---|---|
| markdown | `data/imports/md/` | 正文入库，图片自动收集为资产并走 OCR |
| pdf | `data/imports/pdf/` | 文字层 + 表格结构化（表格进关系图供手册定义查询） |
| word | `data/imports/word/` | docx/docm：标题样式转章节、表格转结构化 JSON、内嵌图片走资产 + OCR |
| excel | `data/imports/engineer/…xlsx` | 登记表按行入库，schema-free（任意 sheet/列序）；表头键值对自动拼接 |
| html | `data/imports/html/` | 浏览器另存的网页：正文去噪、表格与图片收割进图，保留来源 URL |

导入操作统一是三步：把文件放进对应目录、在 config 启用对应来源、跑一次
`maintain.py update`（或 `build_kb.py`）。之后可以在审核工作台的"文档管理"页
确认入库结果。

## 图片与 OCR 来源

`type: image` 的来源不产生文档，它只声明"库里有哪些图片要 OCR"，以及 OCR 引擎
怎么选（provider、置信度阈值、超时）。OCR 的完整机制（provider 体系、双模型
审评、独立服务）单独成页：[ocr.md](ocr.md)。

文档内嵌图片（Markdown/Word/网页里的图）不走这个来源，由各文件型来源自动收集，
OCR 结果注入所属文档正文。

## 删除语义：keep 与 mirror

文件型来源的 `deletion_policy` 决定"源文件消失"时知识库怎么办：

- **keep**（默认）：增量语义，从不自动删除。文件消失只记一条偏离告警，库里数据
  保留。适合"文件可能临时移走"的场景。
- **mirror**：本地原始数据优先，快照对账。连续两次构建缺席的文档自动进入回撤
  流程——备份记录后四层删除（文档、分块、向量、图），并留下墓碑与"待实际删除"
  审核项（可撤回）；文件重新出现则解除墓碑恢复入库资格。首轮启用时会做一次全量
  对账，清掉开启前就已缺失的历史滞留。设计动机与取舍见
  [archive/DESIGN-audited-git-source.md](../archive/DESIGN-audited-git-source.md)。

无论哪种策略，**人工删除都是显式操作**：审核工作台"文档管理"页删除文档时，会
登记墓碑（`deleted_docs`），此后任何构建路径都不会让它复活；撤回删除后才恢复
入库资格。删除只动数据库记录，`data/assets/` 里的原始文件保留。

## 新增一种来源（开发者）

适配器层位于 `vllm_kb/sources/` 包（`base.py` 抽象基类、`file_base.py` 文件型
中间层、各来源一个模块；设计与评估记录见
[analysis/design-adapter-layer.md](../analysis/design-adapter-layer.md)）。接入步骤：

1. **文档型来源**继承 `FileSource`：声明 `kind`（在 `doc_kinds.KINDS` 注册种类——
   source_type/资产子目录/后缀/分块策略的唯一事实源）、`pull_noun`、`parsed_subdir`，
   实现 `canonicalize()`；采集（导入目录发现 → 资产层复制 → 登记）由中间层的统一
   `pull()` 提供，不需要自己写。
2. **网络型来源**继承 `BaseSource` 并覆写能力方法：`pull(limit)` /
   `pull_incremental(limit, since)` / `pull_missing(limit)` / `pull_numbers(...)`。
   文件型来源不覆写——基类默认实现回落到全量重扫（幂等重扫导入目录）。
3. 声明 `CONFIG_KEYS`（key → 一句话说明）：这是该来源配置键的唯一权威，构造时
   对未知键打告警；同时在 `config.example.json` 的 `sources` 注释里同步说明。
4. 注册 `type`（`sources/__init__.py` 的 `_REGISTRY`）。
5. 跑护栏测试：`test_doc_kinds`（声明表一致性）、`test_sources`（注册表/能力契约）。

pipeline 按调用意图直接分派拉取（numbers > missing > incremental > 全量），
不按来源类型分支——来源不支持的能力继承默认实现即可，不需要自己写占位方法。
`from vllm_kb.sources import XSource` 的旧导入路径全部保持可用（包 `__init__`
re-export）。
