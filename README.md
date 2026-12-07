# vllm-kb

vLLM / vllm-ascend 故障知识库：自动采集 GitHub 社区数据（issues / PRs / 评论 /
releases），接受业务侧导入文档（PDF / Markdown / Word / Excel / 网页 / 截图），
构建向量 + 全文 + 版本化源码 + 关系图四位一体的离线知识库，为故障处理工程师和
AI 助手提供签名精确检索、语义检索、对应版本源码定位与修复链路追溯。

```
原始报错 ─▶ signature（签名精确检索）─▶ search（语义检索 + 置信度）
   │                                        │
   └────── version（版本形态判断）──────────┘
                    │
                    ▼
            code（对应版本源码定位）─▶ graph（修复链路：issue→PR→release）
```

## 核心能力

- 混合检索：LanceDB 向量 + SQLite FTS5 全文（jieba 中文分词）+ 标题精确匹配，
  置信度在查询时按时间衰退、版本区间、来源可靠度、人工验证状态现算；
  embedding 服务不可用时自动降级全文检索。
- 三层签名提取：源码符号表 + 结构化解析（堆栈/ACL 错误码）+ 社区信号词，
  新增算子只需重新索引代码仓，不手写正则。
- 版本化代码仓：预存 vllm-ascend / vllm 各版本源码快照与符号索引，另有 0day
  fork 仓与镜像内插件源码两套隔离命名空间，支持跨版本 diff 定位修复引入点。
- Kùzu 关系图：issue→修复 PR→落地 release 链路追溯（"这个修复进我的版本了吗"），
  手册表格提炼错误码/命令定义查询。
- 业务来源导入：五类文件 schema-free 入库，图片 OCR 高置信注入正文，双模型审评
  （主 OCR + PP-OCR 独立服务复核）三档分流，人工结论按图片 sha256 锁定。
- 审核工作台：人工确认统一入口（验证状态补标、OCR 审评、标签治理、文档管理、
  API 配置中心），人工标签与验证状态作为覆盖层，重建不冲掉。
- 结构只读与出口脱敏：检索 API 无写端点、SQLite mode=ro、向量库只读包装；
  内部 IP/路径在出口统一替换占位符。测试护栏覆盖文档命令一致性与路径泄漏审计。
- 存算分离：数据全量 4~6GB 放服务器，使用方只带零依赖 skill（两个文件）走
  HTTP 查询；容器化部署一键拉起，依赖冲突（paddle 与 lancedb 的 numpy 要求
  相反）由镜像分层隔离解决。

## 文档

| 文档 | 内容 |
|---|---|
| [快速开始](docs/quickstart.md) | Docker 部署、首次构建、装进 AI 助手，从零到能查询 |
| [运维手册](docs/operations.md) | 每日更新、快速重拉、定时任务、备份迁移、故障排查 |
| [wiki](docs/wiki/index.md) | 按主题拆分的机制与参考（架构、来源、入库、检索、置信度、OCR、图、部署……） |
| [故障分析案例](docs/analysis/) | 社区问题定位的实战记录（comm-bind / mte-repeat / port-65536 等） |
| [归档](docs/archive/README.md) | 已完成使命的设计文档与验收记录 |

## 仓库结构

```
vllm_kb/          核心库（来源适配、入库、检索、图、OCR、审核……）
scripts/          构建与维护脚本（maintain.py 是日常运维单入口；serve_api / review_ui 是服务）
skills/vllm-kb/   Agent 技能（SKILL.md + client.py，零依赖）
docker/           容器化部署（Dockerfile、compose 范例、ppocr 服务、更新/重拉脚本）
tests/            测试（python -m unittest discover tests）
docs/             文档（快速开始 / 运维手册 / wiki / 案例分析 / 归档）
```

数据目录 `data/` 与配置 `config.json` 不入 git（模板分别是内置样例数据与
config.example.json）；容器部署时二者以宿主机挂载方式进入容器，重建镜像不动数据。

## 开发与贡献

多开发者协作的分支与合并约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。开发自测：

```bash
python -m unittest discover tests
```

## 许可

MIT
