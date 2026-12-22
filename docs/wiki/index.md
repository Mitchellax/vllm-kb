# wiki 目录

wiki 按主题拆分，每页只讲清一件事。页与页之间不重复：同一主题的权威描述只出现在
一页里，其他地方只链接过去。

## 认识系统

- [architecture.md](architecture.md) — 组件与存储总览：数据从哪来、落到哪、谁读谁写。
- [security.md](security.md) — 只读姿态与出口脱敏：为什么 agent 改不了库、内部数据怎么保护。

## 数据侧

- [sources.md](sources.md) — 数据来源：GitHub 采集模式、五类业务文件导入、删除语义与墓碑。
- [ingestion.md](ingestion.md) — 入库流水线：幂等、分块、嵌入、全文索引与降级行为。
- [code-index.md](code-index.md) — 版本化代码仓：四套命名空间、符号索引、跨版本 diff。
- [graph.md](graph.md) — Kùzu 图：内容、单写者约束、重建流程；gh-puller 代码图谱见
  [gh-puller.md](gh-puller.md)。
- [ocr.md](ocr.md) — OCR 子系统：provider 体系、请求期通路、双模型审评、独立服务与并行流水。

## 查询侧

- [retrieval.md](retrieval.md) — 检索命令参考：各命令查什么库、置信度如何分解、何时降级。
- [confidence.md](confidence.md) — 置信度模型：公式、验证状态因子、行为遥测反馈。

## 运行侧

- [review-console.md](review-console.md) — 审核工作台：队列类别、动作语义、标签治理、文档管理。
- [configuration.md](configuration.md) — 配置参考：config.json 各段、环境变量、密钥存放。
- [deployment.md](deployment.md) — 部署形态：容器拓扑、挂载清单、存算分离、离线构建。

## 历史与案例

- [../analysis/](../analysis/) — 社区故障分析案例、数据模型设计记录，以及设计/实施记录：
  [检索分层与接口重设计](../analysis/design-retrieval-layering.md)、
  [审核工作台 v2](../analysis/design-review-console-v2.md)、
  [adapter 层重构](../analysis/design-adapter-layer.md)、
  [多项目扩展评估](../analysis/design-multi-project.md)。
- [../archive/](../archive/README.md) — 已完成使命的设计文档与验收记录（不再维护）。
