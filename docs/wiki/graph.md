# Kùzu 图

关系图（`data/graph/`，Kùzu 存储引擎）承载"修复链路"和"手册定义"两类查询：
issue 如何被哪个 PR 修复、修复进了哪个 release，以及某个错误码或命令在业务手册
的哪里定义。

## 图里有什么

节点：Issue、PR、Release、Doc（业务文档）、Interface（命令/接口定义）、
Operator、ErrorCode、Model、Tag。

边：FIXES（修复）、MERGED_IN（合入版本）、MENTIONS / REFERENCES（提及与引用，
来自 timeline 事件）、DOCUMENTS（文档记录）、CORROBORATES（跨来源互证）、
TAGGED_WITH（标签）。

业务文档的表格会提炼错误码与命令进图（ErrorCode / Interface 节点），这是
"错误码在哪个手册定义"查询的来源。

## 单写者约束

Kùzu 打开写句柄期间，其他进程不能同时写同一图库。检索 API 打开的是只读句柄，
但句柄常驻——**重建图之前必须先停 kb-api**，否则建图报冲突。这是运维上唯一的
停机窗口要求，流程见[运维手册](../operations.md)。

另一条实际约束：图库路径不能含中文等非 ASCII 字符（中文路径会打不开图库）。
数据根目录保持纯 ASCII。

## 重建与查询

重建（读 canonical + 解析产物 + 人工标签覆盖层，全量重写）：

```bash
docker compose -f docker/docker-compose.kb.yml stop kb-api
docker compose -f docker/docker-compose.kb.yml run --rm kb-build graph
docker compose -f docker/docker-compose.kb.yml start kb-api
```

重建后必须重启 kb-api 才加载新图。图更新是"最后一步"：日常 `update` 不碰图，
图短暂落后于其他存储是预期状态，停机窗口补上即可。

查询走 skill 的 `graph` 子命令：`chain`（issue→修复 PR→落地 release，回答
"这个修复进我的版本了吗"）、`fixes`、`sig`（按签名找关联）、`doc`、`tags`、
`evidence`（跨来源互证）。命令细节见 [retrieval.md](retrieval.md)。

## 代码图谱（gh-puller 外挂）

与本地版本化快照互补的还有一条外挂链路：gh-puller 服务提供调用链、数据流、
影响面与架构聚类的图谱检索，经 MCP Streamable HTTP 接入。config 的
`code_graph` 段启用后 API 才注册 `/code-graph/*` 端点；gh-puller 不可达时端点
返回 503 并引导用 `code` 命令，不回退本地（两者能力不重叠，回退无意义）。

对接契约、工具面与适配状态见 [gh-puller.md](gh-puller.md)。
