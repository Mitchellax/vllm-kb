# 设计：审核工作台 v2（标签域统一 + 决策事件化 + 队列重构）

状态：**已评审通过；A1 逻辑侧已实现（2026-12-02，实现状态见 §9）；A2/A3
（分诊台交互、抽查闭环）按用户要求后置单独做**——数据层与前端交互解耦，
现有 review_ui 端点契约保持不变。本文针对审核域的三个痛点——人工负担过重、
标签数据存储分散不可读、机器决策不可追溯——给出整体重设计方案。
文中【决策点】均已确认。

## 1. 问题诊断（按现状代码）

### 1.1 存储分散：标签治理数据在 7 处

config.json `tags.registry`（词典"唯一事实源"）、config.json `tags.devices`
（机型词表）、kb.sqlite3 `doc_tags` / `doc_verification`（覆盖层）、
`docs.extra`（一个大 JSON 混装 verification/候选/证据/资产）、review.sqlite3
`review_items`（队列 + 候选收件箱 + 裁决痕迹混用）、`data/tag_candidates_manual.json`
（TF-IDF 导出，人工贴回 config）。可读性差不是审美问题，有实际代价：

- payload/result/auto_snapshot/docs.tags 全是 JSON 字符串列，任何过滤都要
  全表 json.loads；
- "哪些词面是同一个概念"无法回答——同义收敛只存在于运行时的 tag_key 归一
  （大小写/连字符/空白），词典与库上**不落盘任何别名映射**；改一次名就是一次
  全库替换，旧词不留痕迹；
- 无聚合视图：候选 seed、标签计数、外源文档列表全靠全表扫描；
- 审计字段分散四处（review_items.result / doc_tags.reviewer /
  doc_verification.reviewer / ocr_reviews），没有统一的决策日志。

### 1.2 机器决策不可追溯（含一处数据风险）

- **seed 清过期 doc_verification 会静默删除人工认证**（review.py:1584-1615）：
  文档内容变更时直接回退 canonical 状态，不写任何事件，管理员只能从"它重新
  出现在队列里"间接察觉；
- OCR 复核一致自动翻案（cross_confirmed）：痕迹只在 ocr.json 字段里，无决策
  日志，**无撤销工具**（只能手改文件）；
- 词典变体自动归一 normalize_tag_variants：直改 config.json + 全库替换标签，
  无记录；
- config.json 是"读文件→改→整文件重写"，无锁无版本比对：批量采纳 2000 条
  候选 = 2000 次全量重写，UI 线程池并发时可丢更新；rename 先写 config 后改
  kb，中途失败两边不一致。

### 1.3 人工负担的结构性来源

- verification_pending **全量**未验证文档入队（seed_verification_pending
  :1543-1653）——规模与库同比线性增长，而其中绝大多数可能从未被查询过；
- tag_candidate 业务积压 2000+，单条采纳要 2 次点击 + 全量重拉队列；
- 队列无影响排序：先审哪个纯看 ID 序，与"哪些文档真的被用"无关；
- UI 无键盘流、无列表内操作（详情页外不能裁决）、每个动作后 `loadQueue()`
  重拉 5000 条全量渲染。

另有三个休眠类别（ocr_mismatch / equivalence_candidate / table_join_candidate
无 seed 无写入方），是僵尸 UI 面。

## 2. 设计原则

1. **人只裁决三类事**：真实性（这条内容可信吗 → verification）、内容（两个
   引擎打架听谁的 → OCR 三选一；两篇是否说同一件事 → 等价合并）、分类学
   （这个概念要不要进词典/谁是别名/这篇要不要删）。其余全部机器自动。
2. **机器默认做，人可以撤销**：机器决策必须落决策事件（append-only），每个
   事件可逆；撤销 = 追加逆事件，不是删除历史。
3. **队列按影响排序**：先审"被查得最多"的，没被查询过的文档不主动打扰人。
4. **交互为批量与键盘设计**：裁决应一次按键完成，页面局部刷新。

## 3. 数据层重构

### 3.1 标签域统一存储（全部进 review.sqlite3）

新表设计（可读性优先：一条标签一行，别名显式）：

```sql
-- 词典（唯一事实源；config.json 的 registry 变为导出产物）
tag_registry(name PK, tier, status, note, created_by, created_at)
-- 显式别名映射："哪些词面是同一个概念"的直接答案
tag_aliases(alias PK, canonical, created_by, created_at)
-- 机型词表（从 config.tags.devices 迁入，语义不变：alias→机型 + uses_chips）
device_terms(alias PK, device, chip)
-- 候选收件箱（替代 review_items 里的 tag_candidate 混用 + manual.json）
tag_candidates(tag_key PK, display, doc_count, doc_refs, first_seen, last_seen,
               status, decided_by, decided_at, decided_as)
```

- `tag_key` 归一规则不变（tagging.py:111-124），但从"运行时比较约定"升级为
  收件箱主键；display 保留首见原形；
- **改名 = 建别名**：`rename_tag` 不再全库替换后丢掉旧词，而是写一条
  `tag_aliases(old → new)`，旧词面在打标、候选聚合、检索输入归一时永久收敛到
  新名。是否同时做一次性历史数据迁移（docs.tags 里替换旧词）做成开关
  【决策点 3】；
- 采纳候选 = `registry.add` + `aliases.add(变体→canonical)` + 批量打标，
  一次事务、一条决策事件；
- **config.json 兼容**：`tags.registry` 保留但降级为导出产物（ingest 兼容期
  双读），由单一导出器在标签域变更后原子写（tmp + rename），加进程内锁。
  `tag_candidates_manual.json` 废除，历史文件一次性导入后归档。

### 3.2 决策事件表（append-only）

```sql
decision_events(id, ts, actor, role,        -- human | system
                entity_type, entity_id,     -- doc | tag | alias | ocr | item | device
                action,                     -- verify | tag_add | tag_exclude | adopt |
                                            -- reject | ocr_lock | revert | auto_flip | ...
                before, after,              -- JSON 快照
                reason)                     -- 人填的备注 / 系统规则标识
```

- 撤销不是删除事件，是追加逆事件（`before/after` 互换，action=revert）；
  当前状态 = 按实体折叠事件序列。现有 `undo_delete` 的 before 备份模式
  （review.py:471-502）是雏形，推广到全部写路径；
- 必须记事件的写点（按审计价值排序）：① seed 清过期 verification（目前
  **完全无痕**，最高优先）；② OCR cross_confirmed 自动翻案与人工锁定；③
  doc_tags / doc_verification 覆盖层写入；④ 词典/别名/候选裁决与 config 导出；
  ⑤ normalize 变体归一；⑥ mirror 自动回撤（已有审核项，补事件）；⑦ seed 的
  自动忽略/变体合并；
- 事件表不参与检索，只服务审计与撤销；`clear_category` 不再物理删裁决记录
  （队列项清理与事件保留分离）。

### 3.3 docs.extra 瘦身

`extra.tag_candidates`（各来源解析期写入的原始候选）迁入 tag_candidates 表，
extra 不再混装；`extra.verification` / `extra.evidence` 保留（检索与 seed 仍读，
避免大范围动 ingest）。seed 的"LIKE 预筛 + JSON 精确比对"随之退役。

## 4. 队列重构：什么必须人做

### 4.1 三类必人工（对应队列类别收敛）

| 类别 | 为什么必须人 | 动作 |
|---|---|---|
| verification（补标） | 认证直接提升检索可信度，机器没有"真懂这段内容"的依据 | tested / expert / 重置 |
| OCR 分歧三选 | 两个引擎打架，最终文本进检索正文 | vl / pp / edited |
| 分类学与删除 | 词典边界、删除不可逆（涉及墓碑与回撤） | 采纳/拒绝/别名归属/确认删除 |

### 4.2 机器自动 + 抽查（人不再逐条审）

- OCR 复核一致翻案：保持自动，但进决策事件 + **5% 抽查队列**（替代全量人工）；
- 变体合并、悬空候选自动忽略：已有，补事件；
- auto 标签：维持"excluded 覆盖"模型（人只做否定，不做肯定）；
- mirror 回撤：已有撤回闭环，维持。

### 4.3 降量的三个机制

1. **verification_pending 改按需生成**【决策点 4】：不再全量未验证文档入队。
   入队来源改为：(a) 影响排序 top-N——"最近 N 天被查询命中过的 unverified
   文档"（数据见 4.4）；(b) 每次构建新入库文档的增量；(c) 兜底低频抽样（防止
   冷门文档永远没人看）。其余 unverified 文档不进队列，仍可在文档管理页按需
   补标。这是队列规模最大的一项削减：从 O(库) 降到 O(被使用)。
2. **候选收敛**：收件箱按 doc_count 降序、支持"提及 ≥N 篇"批量采纳（已有），
   拒绝即沉淀为负决策（该 key 不再重生，已有 handled_keys 语义，迁入候选表），
   低频候选（doc_count=1 且 90 天无新增）自动休眠不入队。
3. **影响排序**：队列默认按影响排序（见下），人先处理热文档。

### 4.4 影响排序的数据来源

telemetry.query_events 已有 result_doc_ids，但无 doc 维度索引——离线聚合成
`doc_query_stats(doc_id, hit_count, miss_count, last_hit)`（复用 build_feedback
的会话管道，T0 质量修复后数据可信）。无遥测时的退化策略：doc_count（正文长度
分块数）、reliability 差值（认证后提升幅度大的优先）、staleness。

排序键在分页会话内**冻结**（防 Shift 区间选择跳变）；`/api/queue` 透出排序
依据字段，UI 显示"为什么排这里"。

### 4.5 休眠类别处置【决策点 5】

ocr_mismatch / equivalence_candidate / table_join_candidate 三个类别无 seed。
建议：等价合并由 graph 的 EQUIVALENT_TO 自动建边产物**抽样生成**复核项（这是
真实的质量风险面）；ocr_mismatch 保留类别但明确等待 OCR 审评闭环补 seed；
table_join_candidate 移除。不允许继续留没有生产者的僵尸类别。

## 5. 交互流程重设计

### 5.1 分诊台（单一工作页，替代现在的队列三页签）

每条待办渲染为一张卡片：**一行理由**（为什么进队列）+ 证据片段（正文预览/
diff/标签上下文）+ 建议动作 + **列表内 inline 按钮**（不进详情页即可裁决）。
键盘流：`j/k` 移动、`1/2/3` 三选（对应类别的主动作，如 tested/存疑/删除）、
`o` 进详情、`x` 选中进批量。动作后局部 PATCH 刷新该卡片，不再全量重拉。

### 5.2 标签域页（替代现在的"标签管理 + 候选页签"）

三块视图：词典表（name / tier / 别名数 / 提及文档数 / 最近使用）；候选收件箱
（聚簇卡片：词面变体组 + doc_count + inline 采纳/拒绝/归并为某词的别名）；
别名映射表（alias → canonical，可增删）。搜一个词能看到"它在词典/候选/别名/
哪些文档"的全部归属。

### 5.3 OCR 审评页

diff 三选保留；新增"自动采纳"区（cross_confirmed 列表，逐条可撤销）与
"抽查队列"（从自动采纳中按 5% 采样）。

### 5.4 决策日志页（新增）

按实体类型 / 操作者（human/system）/ 时间过滤，每条事件显示 before→after，
可撤销（revert）。这是"机器自动处理的部分怎么保证可修正"的直接答案：**能看
见、能追溯、能一键撤销**。

## 6. 一致性与迁移

- config.json 写路径收敛为单一导出器 + 原子写 + 进程锁，消除 2000 次全量重写
  与并发丢更新；rename 类操作改为"先事件与 DB，后导出"，失败可重放；
- 存量迁移：review_items 中已裁决的 tag_candidate 迁入 tag_candidates 表
  （handled_keys 语义保留）；doc_tags / doc_verification / ocr_reviews 结构
  不动；tag_candidates_manual.json 一次性导入 tag_candidates 后归档；
- 测试契约：test_review.py 约 30 个用例触碰 seed/store/reopen 路径，
  reopen 由"覆盖 result"改为"追加事件"会影响前端 resultSummary 读取，
  需同步改 review_ui 与测试。

## 7. 分阶段落地

| 阶段 | 内容 | 验收 |
|---|---|---|
| A1 存储与事件 | 三张标签域表 + decision_events + 写点接入 + config 导出器原子化 | 每个机器决策在日志页可见；清过期 verification 有事件；并发写无丢失 |
| A2 队列与交互 | verification 按需生成 + 影响排序 + 分诊台键盘流 + 局部刷新 | 队列规模 ≤ 现状 20%；单条裁决 ≤1 键；积压候选收敛 |
| A3 闭环 | 抽查队列 + 决策日志撤销打通 + 等价合并抽样 + 休眠类别处置 | 抽查发现率有统计；撤销闭环可用 |

工作量估计：A1 约 3~4 天（表迁移 + 7 处写点），A2 约 4~5 天（含 UI 重写
分诊台），A3 约 2~3 天。A1 与检索分层的 R1 可并行，互不阻塞。

## 8. 风险

- 双写过渡期（DB 为源、config 为导出）若导出失败，ingest 读旧 config——降级
  为旧词典语义，可接受；导出器加失败告警；
- 影响排序依赖遥测启用率，弱数据阶段退化策略先行（doc_count 排序也比 ID 序
  强）；排序必须冻结键，否则破坏批量选择心智；
- events 表增长：按实体折叠的"当前态"由查询时聚合，事件表保留全量（规模估算：
  每天裁决 + 自动决策数百条，一年 ~10 万行，SQLite 无压力）；
- 撤销跨实体连锁（撤销一个 rename 需要同时撤销别名与批量打标）——v1 先支持
  单事件撤销，连锁撤销标为 TODO。

## 9. 实现状态（A1 逻辑侧，2026-12-02）

A1（存储与事件）已全部落地，UI 交互重做（分诊台/键盘流）后置 A2。数据层与前端解耦：
现有 `scripts/review_ui.py` 端点请求/响应契约不变（仅新增字段）。

### 9.1 落地清单（file:line 为当前工作区行号）

| 设计条目 | 实现位置 |
|---|---|
| 五张新表（tag_registry / tag_aliases / tag_candidates / decision_events / doc_query_stats） | `vllm_kb/review_tags.py:28`（DDL）、`:98`（幂等建表）；`ReviewStore.__init__` 接入（`vllm_kb/review.py:190` 附近） |
| 存量迁移（config registry / 已终态候选 / manual.json → DB，幂等） | `vllm_kb/review_tags.py:431`（自举）、`:457`（迁移）、`:518`（manual.json 导入+归档 .imported）；`seed_all` 接入（`vllm_kb/review.py:2819`） |
| config.json 导出器（进程锁 + tmp + os.replace；失败降级不抛） | `vllm_kb/review_tags.py:582`；词典五函数全部改走 DB+导出（`vllm_kb/review.py:1577/1627/1653/1740/1760`） |
| decision_events（append-only）+ log_event + 逆事件 | `vllm_kb/review_tags.py:141`（log_event）、`:181`（list_events）、`:229/237`（get/revert） |
| 写点① seed 清过期 verification（verification_expired） | `vllm_kb/review.py:1865-1875` 附近（seed_verification_pending stale 循环） |
| 写点② 覆盖层（tag_add/tag_remove/tag_exclude/tag_restore/verify/verification_reset） | `set_doc_tags_conn:880`、`set_doc_verification_conn:1069`、`clear_doc_verification_conn:1102`（均可选 review_db 参数，未传跳过） |
| 写点③ OCR（ocr_lock/ocr_unlock/ocr_flag/ocr_unflag） | `upsert_ocr_review:2499`、`delete_ocr_review:2547`、`set_ocr_json_review:2624` |
| 写点④ 审核动作追加事件（approved/suspected/reopen/deleted/revert；item+tag 双实体） | `ReviewStore.review/reopen/mark_deleted/undo_delete`（`vllm_kb/review.py:420-620` 附近）+ `_log_candidate_decision:455` |
| 写点⑤ 采纳/拒绝/词典/变体归一事件 | `adopt_tag_candidate:2231`、reject（`_log_candidate_decision`）、`normalize_tag_variants:2731`（传 store 时走 DB+事件+导出） |
| 写点⑥ mirror 回撤 | 事件在 `mark_deleted` 内记（reviewer=source-sync → role=system），`source_sync.py` 无需改动 |
| 写点⑦ seed 自动忽略/变体合并/悬空忽略 | 经 `ReviewStore.review` 统一沉淀（ignore→reject、auto-ignore→auto_ignore + tag_candidates 负决策行） |
| rename → 持久别名 + migrate_existing + 一致性检验三查 | `rename_tag:1653`；检验 `check_rename_consistency`（`vllm_kb/review_tags.py:649`） |
| tagging 别名解析入口（ingest 默认路径不变） | `resolve_alias`（`vllm_kb/tagging.py:127`）；TagRegistry 可选 alias_map（contains/tier/match/add 前归一） |
| verification_pending 按需生成 + 存量收缩 + impact | `seed_verification_pending:1808`（资格 (a) 查询 top-50 / (b) 从未入队 / (c) 冷门抽样 5%≤20；批量 queue_deprioritized 事件）；`doc_query_stats` 只读 `load_query_stats`（`vllm_kb/review_tags.py:618`，telemetry 优先、review 库退化、缺表跳过）；`/api/queue` 透出 impact + 可选 `order=impact`（`scripts/review_ui.py:912` 附近） |
| OCR 自动翻案补事件（幂等，按 sha 查重） | `seed_ocr_auto_flip_events:2683`，接入 `seed_all` |

### 9.2 与设计的实现口径偏差（已确认/说明）

1. **冷门抽样 (c) 的可行实现**：(b) 已覆盖全部"从未入队"的 unverified 文档（相对
   现存 item_ref 的差集），字面"从未入队且未被查询"池为空集——(c) 实现为对**当前处于
   ignored 且未被查询**的 unverified 文档按 sha(source_id) 确定性抽 5%（上限 20），
   命中即重新激活（对应设计"冷门文档最终也会被看到"的意图）。
2. **候选迁移与运行期负决策的优先级**：tag_candidates 已有同 key 行（A1 运行期由
   reject/adopt 沉淀）时迁移跳过不覆盖——运行期数据比 approved→adopted 的映射更准确。
3. **OCR 保存产生成对事件**：`ocr_reviews` 行（ocr_lock）与 ocr.json review 字段
   （ocr_flag）各一条——两个真实写入位置各自留痕；删除对称（ocr_unlock/ocr_unflag）。
4. **事件目标显式传递**：覆盖层写函数（set_doc_tags_conn 等）经可选 `review_db` 参数
   记事件，未传则跳过——ingest 直调等无审核库上下文的路径不受影响，也不写事件。
5. **normalize 不写别名**：同 key 变体收敛仍靠 tag_key 运行时归一（与旧语义一致），
   事件记录归一对；显式别名只由 rename/adopt 产生。

### 9.3 测试与验收

- `python -m unittest tests.test_review tests.test_review_ui tests.test_tagging
  tests.test_doc_tags tests.test_source_sync tests.test_review_events` → 200 例全绿
  （新增 `tests/test_review_events.py` 15 例：事件写点/append-only/逆事件形态/导出器
  并发原子；`test_review.py` 扩展 15 例：按需生成四路径+缺表退化、rename 三查、迁移
  幂等；`test_tagging.py` 补 resolve_alias/别名 registry 单测；`test_review_ui.py` 补
  queue impact/order；`test_doc_tags.py` rename 用例按别名语义更新）。
- 并发导出（8 线程）后 config.json 仍为完整 JSON 且与 DB 一致（进程锁 + 原子替换）。
- A2 待办：分诊台键盘流/局部刷新、队列 impact 排序冻结键、候选收件箱 UI、决策日志页
  （`log_revert_event` 撤销通道已就绪，UI 后置 A3）。
