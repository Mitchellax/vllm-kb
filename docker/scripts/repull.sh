#!/usr/bin/env bash
# 快速重拉范例：git pull / 重建镜像等需要重启服务的场景。
#
#   docker/scripts/repull.sh               # git pull → 重建 kb 镜像 → 重建服务容器
#   docker/scripts/repull.sh --no-pull     # 跳过 git pull（只重建镜像 + 重启）
#   docker/scripts/repull.sh --full        # 同时重建全栈镜像（含 ppocr；vLLM 用官方镜像不受影响）
#
# 数据安全：data/ 与 config.json 是宿主机挂载，容器/镜像重建不动它们——
# 增量知识库、审核记录、向量库全部保留，无需重新入库。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

COMPOSE_FILE="${COMPOSE_FILE:-docker/docker-compose.kb.yml}"
COMPOSE="docker compose -f $COMPOSE_FILE"

if [[ "${1:-}" != "--no-pull" ]]; then
    echo "[repull] $(date -Is) git pull（--ff-only：有本地提交会拒绝，先自行处理）"
    git pull --ff-only
fi

SERVICES="kb-api kb-review"
if [[ "${1:-}" == "--full" || "${2:-}" == "--full" ]]; then
    echo "[repull] $(date -Is) 重建全部镜像（kb + ppocr）"
    $COMPOSE build kb-api kb-review kb-build ppocr
    SERVICES="kb-api kb-review ppocr"
else
    echo "[repull] $(date -Is) 重建 kb 镜像"
    $COMPOSE build kb-api kb-review kb-build
fi

echo "[repull] $(date -Is) 重建服务容器（数据卷不受影响）"
$COMPOSE up -d $SERVICES

echo "[repull] $(date -Is) 等待 kb-api 健康"
for _ in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "[repull] $(date -Is) kb-api 健康，快速重拉完成"
        $COMPOSE ps
        exit 0
    fi
    sleep 5
done
echo "[repull] kb-api 5 分钟未就绪——查看日志：$COMPOSE logs kb-api" >&2
exit 1
