# 设计：检索分层与接口重设计

状态：**已评审通过，R1/R2 已实现（2026-12-02），R3 遥测灰度未实施**。
已实现：可靠性基线修复（doc_* 纳入官方分支）、doc_pdf 默认 verification 改
unverified、FTS 分道下推、lane 结构化列与召回下推（旧库用 `scripts/backfill_lane.py`
回填）、双 lane 打分（confidence.lanes / retrieval.lanes）、有界互串、
/reference 端点与 skill `reference` 子命令、遥测 lane 记录与 shadow 采集开关
（telemetry_enabled）与 doc_query_stats 聚合。未实现：probe 模糊化、会话内证据
归一、`_W_MISS_MED` 中负规则、开闸限幅（w_hist 夹 [0.85,1.15]）。
本文诊断"手册类参考文档挤占通用检索结果"的机制根源，提出按意图分道（lane）的
检索层与接口层重设计方案，以及遥测数据的消费路径。文中【决策点】均已确认。

## 1. 问题诊断

### 1.1 手册挤占 issue 的机制链

量化推演（同 sim、同时间、α=0.6/β=0.4/γ=0.6）：

- PDF 手册：入库默认 `verification=expert`（doc_kinds.py:59-61）→ verification
  max 融合（confidence.py:236-241）→ w_rel=0.95 → conf≈0.98；
- closed issue：w_rel=0.6 → conf≈0.84；
- sim=0.7 时手册 final≈0.801、issue≈0.753。closed issue 需要 sim≈0.776 才能追平
  ——手册自带约 0.076 的相似度等效领先。且手册无 created_at，不吃时间衰退，
  实际差距更大。

 deeper 的问题在语义：**"来源可信度"与"检索相关性"被混在一个分数里**。手册
 权威（内容不会错）不等于"对当前故障最相关"。expert 认证回答的是"这段话可信吗"，
 不是"这个问题该先看它吗"。把前者乘进全局排序，权威文档必然系统性前压。

### 1.2 同族不一致暴露模型缺陷

`reliability_score` 的官方文档分支只匹配 `source_type ∈ (doc, official_doc,
release_note)`（confidence.py:216），而实际手册的 source_type 是 `doc_pdf`/
`doc_markdown`/`doc_word`/`doc_excel`/`doc_html`——全部落入 else 分支拿 open=0.4。
结果：PDF 手册靠默认 expert 撑到 0.95；md/word/html 手册默认 unverified，只有
0.5，**比 closed issue（0.6）还低**。同为"内网参考手册"，命中分数差一倍。

这说明的不是"某个映射漏了"（补上即可修），而是：文档类来源在"为故障排查服务"
的置信度公式里本来就没有自然的位置。修映射只是把不匹配的模型继续错下去。

### 1.3 单池单截断

手册与 issue 混在一个召回池（向量 50 + FTS 50）、一个排序、一个 final_top_k=10
截断。两种查询意图在竞争同一批席位：

- **案例意图**："这个报错怎么修"——要的是相似 issue、根因、修复链路；
- **参考意图**："这个机型支持哪些命令 / 这个错误码在手册哪里定义"——要的是
  权威定义与规格，设备/命令词精确命中比语义相似更重要。

参考意图现在没有独立入口，只能混进 search；案例意图则被参考文档挤占。

另有排序层结构偏置：BM25 命中的相似度被硬上限 0.5（search.py:424-425），
纯 FTS 命中永远排不过向量命中——对"术语精确匹配"型参考查询尤其不利。

### 1.4 遥测：有数据、无消费

telemetry 已记录 query_normalized、result_doc_ids（≤50）、session、probe 打标
（telemetry.py:197-224）；build_feedback 有五条会话推断规则产出 w_hist
（feedback_model.py）。未消费的原因是噪声实在（代码可辨认的）：

- probe 启发式只做词面精确匹配，改述过的探测查询直接进入推断；
- 会话内批量命中无差别记正证据、无每会话归一——agent 探索性批量读文档被放大
  为批量 weak hit；
- 同 query 反复重查只落 unknown，改述重查才有负信号；
- 无 lane 字段，未来分层后反馈无法分道；
- rerank 之前的召回质量不可观测（result_doc_ids 只是终排）。

结论：不是"遥测没用"，是它还没经过质量治理，且从未有灰度验证路径。

## 2. 目标与非目标

目标：

1. 通用故障检索不再被参考文档挤占；参考检索有独立入口与结构化过滤；
2. 接口按意图分层，skill 对 agent 的引导随之分流；
3. 打分模型按 lane 分组，消除"手册权威≠相关"的混淆；
4. 遥测经过质量治理后进入灰度消费，最终反哺排序（有界）。

非目标：不换向量模型、不动入库格式主体、不做查询意图的 LLM 分类器（规则足够）、
检索 API 不做破坏性版本切换。

## 3. 方案：按意图分道（lane）

### 3.1 数据层：lane 字段

分道键用 `source_type` 前缀：`doc_*`（doc_pdf/doc_markdown/doc_word/doc_excel/
doc_html/doc_other）→ `reference`，其余（github_issue/github_pr/discussion…）
→ `case`。这个字段已在每个 chunk 与 docs 行上（doc_kinds.py:58-74），派生确定，
不依赖启发式标签。

- LanceDB：把 `lane` 提升为结构化列（vectorstore.py:174 `_row` + `_ensure_table`
  schema），`search()` 加 where 参数。存量库用 add_column + 回填（只写元数据，
  **不重嵌向量**）。
- FTS：`_fts_query` 内 JOIN docs 按 source_type 过滤，**过滤在 LIMIT 之前**
  （search.py:411-429）。
- 入库期同时为 doc_* 文档提取 `devices` 列（用 DeviceGlossary 归一后的机型名，
  来源：文件名/标题），供参考 lane 做机型精确过滤。机型词表
  （config.tags.devices）机制已在（tagging.py:359-479），只差落列。

### 3.2 检索层：双 lane 独立召回，有界互串

`SearchEngine.search()` 增加 lane 参数，每个 lane 独立走"召回 → 打分 → 去重 →
截断"，互不挤占：

- **case lane**：候选池排除 doc_*；打分沿用现行置信度公式（它的因子就是为
  issue 语义设计的：时间衰退、版本区间、状态可靠度）。
- **reference lane**：候选池仅 doc_*；打分换"参考匹配分"：
  - 主导项是精确命中：FTS/标题/签名/命令词命中权重高（sim 主导，γ 提高）；
  - 结构化过滤优先于语义排序：`--device`（机型归一）、`--tag`（purpose 标签：
    命令参考/错误码表/超时排查）、`--kind`（doc_pdf/doc_excel…）、`--component`；
  - 时间衰退弱化（手册不会过时，half_life 拉长或关闭）；
  - verification 保留原语义（认证可信度），但不再冒充来源基线（见 3.3）。
- **互串（crossover）**：case 结果尾部附最多 2 条"相关参考"（仅当其 sim 高于
  配置阈值，如 0.75）；reference 结果尾部附最多 3 条"相关案例"。配额与阈值进
  config，可整体关闭。互串段在响应里独立分组，不占主列表席位。

### 3.3 打分分组与 verification 语义归位

config 增加按 lane 的参数组（覆盖 gamma / reliability 基线表 / half_life /
final_top_k / min_similarity / 互串配额），`search.py:236` 处按 lane 取用。

【决策点 1】verification 与"来源基线"解耦，建议：

- `reliability_score` 把 `doc_*` 纳入官方文档基线（0.85），不再依赖
  verification 冒充；
- `doc_pdf` 的 `default_verification="expert"` 改为 `unverified`——expert 回归
  "人工认证过"的本义，PDF 不再因格式白得最高可信度；
- reference lane 的排序中 verification 只作可信度展示与平票裁决，不进主排序
  分（案例 lane 维持现状，认证仍提升 w_rel）。

影响：现存 PDF 手册的 confidence 会下降（约 0.98→0.85 基线），但它们在
reference lane 内部是同基线互比，秩序反而恢复；审核台的"补标"工作项相应增加
（PDF 也要人工认证才回 0.95）——这正是"哪些该人做"的重新划分，与设计二呼应。

### 3.4 接口层：四层 + lane

API 面按意图重组（全部加性演进，无 /v2 破坏）：

| 层 | 端点 | 语义 |
|---|---|---|
| 快查（确定性） | /signature-search /title /version /companion | 不变 |
| 案例 | /search（`lane` 参数，默认 case，行为兼容现状+互串段） | 修"挤占" |
| 参考 | **新增 /reference**（query + device + tag + kind + component + top_k） | 参考意图入口 |
| 深掘 | /code/* /graph/* | 不变 |

/search 返回体加 `lane` 字段与互串分组（`related_references` /
`related_cases`）。skill 侧：client.py 新增 `reference` 子命令；SKILL.md 指引
agent 分流——贴报错走 signature，查修法走 search，查命令/规格/手册走
reference，`context` 仍是能力发现入口。

【决策点 2】互串默认形态：建议"case 附参考"默认开（阈值高、配额 2），
"reference 附案例"默认开（配额 3）。若业务反馈仍嫌混，一键关。

### 3.5 遥测消费：先治质量，shadow 再开闸

**阶段 T0（只修数据，不碰打分）**：

- telemetry 记录 lane（`_extract_request_info` 补字段）；
- probe 启发式加改述容忍（行为特征：短会话、高频同构查询）；
- 会话内证据归一：每会话每 doc 至多 1 次（防探索批量放大）；
- 补 `_W_MISS_MED` 中负规则（"无 doc 命中后转 code/diff"已定义未实现，
  build_feedback.py 死常量）；
- 重复查询窗口判定（同 normalized 60s 内只计一次）。

**阶段 T1（零风险消费先行）**：w_hist 仍不参与排序，但两处先用起来——

- 审核队列按影响排序（"被查得最多的未验证文档"排前，见设计二）；
- 知识缺口报告按 lane 分组（knowledge_gaps 表已有，detect_gaps 补 lane）。

**阶段 T2（shadow）**：定期跑 build_feedback 产出反馈表，日志输出"若开启会
改变哪些排序"；用 verify.py 回归查询集对比开/关两版结果，人工抽检 20 条。

**阶段 T3（开闸，有界）**：`feedback_enabled=true`，但：

- w_hist 限幅（lb 夹到 [0.85, 1.15]——先当平票裁决者，不当主排序因子）；
- per-lane n_min（reference 证据更稀，阈值更高）；
- 灰度 ≥2 周，验收标准见 §5。

## 4. 改动落点（文件级）

| 阶段 | 文件 | 改动 |
|---|---|---|
| R1 止血 | confidence.py:216 | doc_* 纳入官方基线分支 |
| R1 | doc_kinds.py:61 / ingest | doc_pdf 默认 verification 改 unverified（【决策点 1】） |
| R1 | search.py:411-429 | FTS 下推 lane 过滤（JOIN docs，LIMIT 前） |
| R2 | ingest.py:199 / vectorstore.py:168,174,228 | lane 列 + where 参数 + 存量回填脚本 |
| R2 | search.py:135,236,282 | lane 参数 + per-lane cfg + 互串配额合并 |
| R2 | api_community.py | /reference 端点 + SearchRequest.lane |
| R2 | config.py / config.example.json | confidence.lanes / retrieval.lanes / crossover 配置组 |
| R2 | skills client.py + SKILL.md | reference 子命令 + 分流指引（测试护栏同步） |
| R3 | telemetry.py / build_feedback.py | T0~T3 各项 |

## 5. 验收标准与回滚

- 回归集：verify.queries 补充混合查询（同 query 既应命中 issue 也应能查到手册），
  每阶段跑对比：case lane 前 3 名中 doc_* 占比从现状降到 0（互串段除外）；
  reference 查询（机型+命令词）命中率显著提升；
- 互串关闭开关即回滚；lane 回填脚本可逆（列不参与旧逻辑）；feedback 开闸保留
  限幅开关。

## 6. 工作量估计

R1 约 1~2 天（止血：基线修复 + FTS 下推过渡版）；R2 约 3~5 天（lane 列迁移 +
双 lane 打分 + /reference + skill）；R3 约 2~3 天 + 2 周灰度观察。R1 可独立
先行发布，先解最疼的挤占问题。
