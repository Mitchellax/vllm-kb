# docker/ — 容器化部署

容器化部署的完整说明在 [docs/quickstart.md](../docs/quickstart.md)（首次拉起）与
[docs/operations.md](../docs/operations.md)（每日更新 / 快速重拉 / 定时任务），
架构与镜像分层见 [docs/wiki/deployment.md](../docs/wiki/deployment.md)。

| 文件 | 用途 |
|---|---|
| `kb.Dockerfile` | kb 主镜像：检索 API / 审核工作台 / 构建流水线共用，command 区分 |
| `ppocr.Dockerfile` | PP-OCR 独立服务镜像（paddle 全家桶与主链路物理隔离） |
| `docker-compose.kb.yml` | 一键拉起 kb（api + review + tools 构建入口） |
| `docker-compose.full.yml` | 一键拉起 kb + vLLM embedding + vLLM OCR + ppocr |
| `ppocr/app.py` | PP-OCR FastAPI 服务（OCR api/custom 协议的本地实现） |
| `.env.example` | compose 环境变量模板（密钥 + 模型选择） |
| `scripts/daily-update.sh` | 每日增量更新范例（含可选图重建停机窗口） |
| `scripts/repull.sh` | 快速重拉范例（git pull / 重建镜像后重启，数据不动） |
| `systemd/` | 每日更新 systemd 单元范例 |

注意：`deploy/`（仓库根）是 pack_migrate.py 的迁移打包产物目录，被 .gitignore 排除，
与本目录无关。
