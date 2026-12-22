# 运维手册

本文面向部署和维护知识库的工程师，覆盖日常更新、服务重启、定时任务、备份迁移
与故障排查。首次部署见[快速开始](quickstart.md)，各机制原理见
[wiki](wiki/index.md)。

## 日常操作只有三个命令

维护统一走 `scripts/maintain.py`（容器内由 `kb-build` 服务承载），它把多步流水线
编排成单条命令，非核心步骤失败自动降级为告警，不中断整体流程。

| 命令 | 做什么 | 是否停检索服务 |
|---|---|---|
| `update` | 增量拉取 + 入库 + 配套矩阵 + 三仓代码快照 | 不停（不碰图库） |
| `graph` | 重建 Kùzu 关系图 | 要停（图库单写者） |
| `deploy` | 首次部署/全量重建：拉取 + 入库 + 建图 + FTS + 辅助数据 | 建议停 |

在容器部署下，`update` 与 `graph` 平时分开跑：白天随时 `update`（数据先跟上），
每天一次停机窗口跑 `graph`（图跟上并需要重启 kb-api 加载）。

手动执行方式：

```bash
docker compose -f docker/docker-compose.kb.yml run --rm kb-build update
docker compose -f docker/docker-compose.kb.yml run --rm kb-build graph    # 停机窗口内
docker compose -f docker/docker-compose.kb.yml run --rm kb-build deploy
```

`graph` 与 `deploy` 的完整流程是"停 kb-api → 执行 → 起回"：

```bash
docker compose -f docker/docker-compose.kb.yml stop kb-api
docker compose -f docker/docker-compose.kb.yml run --rm kb-build graph
docker compose -f docker/docker-compose.kb.yml start kb-api
```

`deploy` 支持 `--skip-graph --skip-fts --skip-calendar --skip-matrix
--skip-code-snapshots` 跳过对应步骤，`--all-code` 拉取全部代码版本（默认只拉
config 精选版本，全量数 GB）。内网自签证书环境加 `--insecure`，GitHub/quay 走内网
镜像时加 `--github-base` / `--quay-base`，这些参数会透传给所有子步骤。

## 每日更新

仓库提供现成脚本 `docker/scripts/daily-update.sh`（首次使用先
`chmod +x docker/scripts/*.sh`）：

```bash
docker/scripts/daily-update.sh                 # 数据段：不停服务
docker/scripts/daily-update.sh --with-graph    # 追加停机窗口建图（建议凌晨跑）
```

脚本内部就是上一节的 compose 命令编排，可用环境变量 `COMPOSE_FILE` 切换到全栈
compose（`docker/docker-compose.full.yml`），此时构建容器内的 embedding/OCR
接线自动指向栈内服务。

定时执行二选一：

**systemd timer**（推荐，错过可补跑）：

```bash
sudo cp docker/systemd/vllm-kb-update.* /etc/systemd/system/
sudo mkdir -p /var/log/vllm-kb
# 按注释把单元文件里的仓库路径改成实际路径
sudo systemctl daemon-reload && sudo systemctl enable --now vllm-kb-update.timer
```

**crontab**（通用）：

```
0 3 * * * cd /opt/vllm-kb && docker/scripts/daily-update.sh --with-graph >> /var/log/vllm-kb/update.log 2>&1
```

脚本不落盘日志，由调用方重定向；脚本本身幂等，中途断电重跑即可（采集有断点
续传，入库幂等，已成功部分不会重做）。

## 快速重拉

改代码、`git pull`、重建镜像之后，用 `docker/scripts/repull.sh` 一条命令完成
"拉代码 → 重建镜像 → 重建服务容器 → 等健康"（首次使用先
`chmod +x docker/scripts/*.sh`）：

```bash
docker/scripts/repull.sh               # git pull + 重建 + 重启
docker/scripts/repull.sh --no-pull     # 代码已就位，只重建镜像与容器
docker/scripts/repull.sh --full        # 连 ppocr 镜像一起重建
```

数据是宿主机挂载的 `data/` 目录与 `config.json`，镜像与容器重建不会碰它们，
已入库的知识、审核记录、向量库全部保留，不需要重新构建。这也是"git pull 后
需要重启服务"场景的标准动作。

只改了 `config.json` 时不需要重建镜像，`restart kb-api` 即可生效。

## 升级与数据迁移

代码升级涉及的存量数据迁移（一次性，按版本提示执行）：

- **检索分道 lane 列**（2026-12 引入）：旧向量库没有 lane 结构化列时检索仍正确
  （自动退化为"扩容召回 + 后过滤"），跑一次回填恢复召回侧下推：

  ```bash
  # kb-build 的 entrypoint 是 maintain.py，覆盖后跑任意脚本：
  docker compose -f docker/docker-compose.kb.yml run --rm --entrypoint python kb-build scripts/backfill_lane.py
  # 或宿主机直接跑：python scripts/backfill_lane.py
  ```

  回填只写元数据列，不重嵌向量；建议停服窗口执行（与建图同级的数据写操作）。
  同时生效的语义变化：PDF 手册不再默认 expert 认证（来源权威改由官方文档基线
  承担），存量库跑一轮 `python scripts/build_kb.py --skip-pull` 重新入库后按新
  默认生效；需要 expert 的手册在审核工作台补标。

- **多仓 repo 列**（2026-12 多项目扩展）：旧库 `docs.repo` 为空时检索仍能按
  `source_id` 推导并后过滤，但显式 `--repo` 的召回下推需回填后生效：

  ```bash
  python scripts/backfill_repo.py        # SQLite docs.repo + 向量表 repo 列（幂等）
  ```

  同样只写元数据列、不重嵌向量；建议停服窗口执行。回填后 `/repos` 可见各仓文档数；
  旧数据没有 `extra.repo_id` 时按 `source_id` 的 repo 段（`github:`/`gitcode:`）
  经 sources 配置反查 repo id。

## 增量水位线修复（2026-12 事故）

**症状**：增量拉取每轮只写入约一页（25 条），某日期段之后的 issue/PR 整段缺失，
且重跑也不补——checkpoint 的 `{kind}_since` 水位线已被推进过缺口区间，
增量永远"看不到"缺口。

**根因**（已在 2026-12 修复，经 2026-12-04 单入口重构后由水位线状态统一分派）：
增量走窗按 UPDATED_AT DESC 从最新往回翻，旧实现用"连续 3 页无新增"推断窗口
耗尽——但活跃旧条目的更新/跳过不计新增，恰好聚集在窗口顶部，未走完的窗口被
误判耗尽；加上全量拉取遗留的 done 旗标把每次增量截断在第 1 页、以及中途失败
（游标卡死）也无条件推进水位线，三层叠加造成整段漏采。

**修复后的自愈语义**（单入口）：窗口 = updatedAt ≥ 水位线；越过窗口下界才停；
水位线只在干净走完时推进（取 max updatedAt）；中途失败原窗口重试（窗口本身
支持断点续传）；done 旗标退役，完成语义 = 水位线。

**修复被污染的存量水位线**（一次性，显式覆盖窗口起点补采缺口）：

```bash
# 窗口起点取缺口起点之前几天（覆盖边界条目）；两个仓库各跑一轮
# --quick：窗口走查切 GraphQL 大页（大补采的 REST 配额消耗最小），不改配置
python scripts/build_kb.py --quick --since 2026-08-20T00:00:00Z
```

补采完成后，在停机窗口跑 `maintain.py graph` 同步关系图（增量本身已把数据入库）。

## 服务管理

```bash
docker compose -f docker/docker-compose.kb.yml ps        # 状态与健康
docker compose -f docker/docker-compose.kb.yml logs -f kb-api
docker compose -f docker/docker-compose.kb.yml restart kb-api
docker compose -f docker/docker-compose.kb.yml down      # 停止并删容器（数据卷保留）
```

健康检查打 `GET /health`：返回 embedding 可用性（不可用时检索自动降级为全文
检索，属预期行为不是故障）与 OCR 配置状态。`GET /api/stats` 提供库内文档与
chunk 规模。

## 日志

三个服务默认打屏（由 docker logs 收集）。需要落盘时在 `config.json` 的 `logging`
段开启 `file: true`，按 10MB 分卷滚动；注意 `logging.file_path` 若以 `logs/`
开头，落盘位置是容器内项目根的 `logs/` 目录，需要额外挂载或改成绝对路径。
构建流水线（update/deploy）的日志由定时任务重定向落盘，见上一节。

## 备份与迁移

需要备份的是宿主机 `data/` 目录，其中：

- **核心**：`kb.sqlite3`（文档与全文索引）、`lancedb/`（向量）、`graph/`（关系图）、
  `code/`（版本化源码快照，体积最大）、`compatibility/`（版本日历与配套矩阵）；
- **业务数据**：`imports/`（原始导入文件）、`assets/`（内容寻址副本）、`parsed/`
  （解析与 OCR 产物）；
- **治理数据**：`review.sqlite3`（审核队列与 OCR 审评锁定）、`secrets.local.json`
  （密钥，注意权限）。

跨机器迁移有两种形态：

- **完整搬迁**：直接 rsync 整个 `data/` 与 `config.json`，在新机器 compose 拉起即可。
  注意 graph 目录形态与平台相关（Windows 单文件、Linux 目录），跨平台搬迁后重跑
  一次 `graph`（分钟级）。
- **重新嵌入迁移**（换 embedding 模型或瘦身）：`python scripts/pack_migrate.py`
  打包"canonical + 业务数据"最小集（不含向量库），目标机器解包后
  `build_kb.py --rebuild` 重新嵌入。`python scripts/deploy_remote.py --help` 提供
  存算分离远程部署的辅助（生成去密钥 config、打只读 API 数据包、打印部署步骤）。

LanceDB 有历史版本累积特性，反复增量入库后向量库会膨胀（可达数十 GB），定期
清理旧版本即可瘦身，见下方故障排查表。

## 内网与弱网

真实业务环境的网络问题集中在三处，容器部署同样适用：

- **自签证书 / SSL 被禁**：给 maintain 传 `--insecure`，或在 `docker/.env` 里设
  `VLLM_KB_INSECURE=1`。它只关证书校验，治不了被代理掐断的连接。
- **GitHub / quay 走内网镜像**：`--github-base` / `--quay-base` 指到镜像前缀
  （环境变量 `VLLM_KB_GITHUB_BASE` / `VLLM_KB_QUAY_BASE` 同义）。
- **系统代理干扰**：宿主机注册表/环境变量配置的代理会被自动探测并掐断 TLS 握手。
  给构建容器设 `NO_PROXY=quay.io,api.github.com,github.com,codeload.github.com`
  可强制这些域名直连；requests 层面对 SSL/代理错误也有一次自动直连兜底。

弱网下不必追求单轮成功：配套矩阵与代码快照的写回是只增不减的，多跑几轮
`update`/`deploy` 会把缺口逐轮补上。GitHub 传输的重试预算与分页参数可在 config
的 github 来源字段调整（`transport_retries` 等），详见 [wiki/sources.md](wiki/sources.md)。

## 故障排查速查

| 症状 | 原因与处理 |
|---|---|
| 检索只有全文结果，`/health` 显示 embedding 不可用 | 嵌入端点不通或 key 缺失。修好后无需重建，下次查询自动恢复向量召回 |
| 图查询报引导提示或 503 | 图未建或建图时 kb-api 未停。停机窗口重跑 `graph` 并重启 kb-api |
| 向量库体积异常大（数十 GB） | LanceDB 历史版本累积。清理旧版本：`python -c "import lancedb; db=lancedb.connect('data/lancedb'); [db.open_table(n).optimize.cleanup_old_versions() for n in db.table_names()]"` |
| 个别 issue 检索命中但图里没有 | canonical 与库不同步。跑 `python scripts/backfill_canonical.py`（dry-run 先看清单，`--write` 回填） |
| 配套矩阵后半段大量 401 | quay 令牌一小时过期，代码已自动换发；若仍出现，重跑一轮 update 即续上 |
| 构建报 `CERTIFICATE_VERIFY_FAILED` | 内网证书问题，用 `--insecure` 或给容器配 `SSL_CERT_FILE` 指向业务根证书 |
| Kùzu 打不开图库 | 图库路径含中文/emoji 等非 ASCII 字符。数据根保持纯 ASCII 路径 |
| 审核台删了的文档又出现 | 确认是从"待实际删除列表"撤回过，还是文件被重新放入 imports；墓碑机制详见 [wiki/sources.md](wiki/sources.md) |
| OCR 请求 503 | 全栈查 `ppocr` 与 `vllm-ocr` 容器健康与日志；模型权重未就绪时 ppocr `/health` 会报 degraded |

更深入的机制解释都在 wiki：数据来源与删除语义见 [wiki/sources.md](wiki/sources.md)，
入库与降级细节见 [wiki/ingestion.md](wiki/ingestion.md)，图与单写者见
[wiki/graph.md](wiki/graph.md)，OCR 与并行流水见 [wiki/ocr.md](wiki/ocr.md)。
