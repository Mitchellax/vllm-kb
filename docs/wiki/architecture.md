# 架构总览

vllm-kb 是一个面向 vLLM / vllm-ascend 故障处理的离线知识库。它自动采集 GitHub
社区数据（issues、PRs、评论、releases），也接受业务侧导入的文档（PDF、Markdown、
Word、Excel、网页、截图），统一整理后构建"向量 + 全文 + 版本化源码 + 关系图"
四位一体的存储，并通过只读 HTTP API 对外提供检索。

## 数据流

所有来源先汇入一个统一的中间格式（canonical），再由入库流水线写成各存储：

```
GitHub 社区（REST + GraphQL 采集）  ─┐
PDF / Markdown / Word / Excel / 网页 ─┤→ canonical（统一中间格式，可重放）
截图与文档内嵌图片（OCR）           ─┘
        │
        ▼
入库流水线（幂等：内容双哈希，重跑不重复）
        ├─ kb.sqlite3          文档元数据 + chunks_meta 分块 + chunks_fts 全文（jieba 分词）
        ├─ lancedb/            chunk 向量（bge-m3）+ 原文 + 元信息
        ├─ data/code/*         版本化源码快照 + 符号索引（官方 / fork / 镜像三套命名空间）
        ├─ compatibility/      版本日历 + 组件配套矩阵（查询时现算置信度用）
        └─ graph/              Kùzu 关系图（issue→修复 PR→落地 release 等）
```

查询侧是纯只读的：AI 助手调用 skill（`skills/vllm-kb/client.py`，标准库实现、
零依赖），skill 打 HTTP 到检索 API，API 按端点读对应存储，出口统一脱敏。

## 服务与存储的对应关系

| 检索能力 | 后端存储 | 说明 |
|---|---|---|
| `search` 语义检索 | lancedb + chunks_fts | 向量召回与全文召回融合排序，置信度查询时现算 |
| `signature` 签名检索 | symbols.json + chunks_fts | 现场报错提取签名后短语匹配 |
| `code` 源码定位 | data/code/index.sqlite3 + 快照 | 符号/报错字面量索引，未命中退 grep |
| `graph` 修复链路 | Kùzu graph/ | issue→PR→release 链路追溯、手册定义查询 |
| `version` 版本形态 | compatibility/ 版本日历 | release / rc 判断，置信度版本上界 |
| `companion` 配套矩阵 | compatibility/vllm-ascend.json | vllm-ascend 版本 → vllm / cann / torch 对应关系 |

## 容器拓扑

容器化部署时组件分为四类（详见 [deployment.md](deployment.md) 与
[快速开始](../quickstart.md)）：

- **kb-api**：只读检索 API（8000 端口）；
- **kb-review**：审核工作台 Web UI（8010 端口）；
- **kb-build**：构建/更新流水线，按需一次性运行（tools profile）；
- **支撑服务**：embedding（vLLM 部署 bge-m3）、OCR 主引擎（vLLM 部署视觉模型）、
  ppocr（PP-OCR CPU 独立服务，做第二意见复核与兜底 OCR）。

kb 主镜像只装 kb 自己的依赖；paddle 全家桶（与主链路 numpy 版本要求冲突）只存在于
ppocr 镜像里。这就是"环境冲突用容器隔离解决"的具体形态。

## 约束与不变量

理解系统行为时，有几条贯穿始终的规则：

1. **canonical 是唯一事实源**。所有下游存储（向量、全文、图）都由它派生；修复
   数据问题优先修 canonical 与原始快照，然后重放。
2. **入库幂等**。同一文档按内容双哈希判定，重跑不重复入库；采集有断点续传。
   人工治理数据（标签、验证状态、审核结论）以覆盖层形式存在，重建不冲掉。
3. **检索结构只读**。API 以 SQLite `mode=ro` 打开主库，向量库包只读包装，无写
   端点；写只能来自构建流水线（详见 [security.md](security.md)）。
4. **图库单写者**。Kùzu 打开写句柄后其他进程不能同时写，重建图必须先停 kb-api
   （详见 [graph.md](graph.md)）。
5. **出口脱敏**。内部 IP 与路径在 API 出口统一替换为占位符，白名单在 config
   （详见 [security.md](security.md)）。
