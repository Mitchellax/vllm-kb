#!/usr/bin/env bash
# 每日增量更新范例（宿主机定时任务调用）。
#
#   docker/scripts/daily-update.sh                 # 数据段：增量拉取+入库+代码快照，全程不停服务
#   docker/scripts/daily-update.sh --with-graph    # 追加凌晨停机窗口：停 kb-api → 建图 → 起回
#
# 说明：
# - update 阶段不碰 Kùzu 图（单写者约束），kb-api 保持在线，检索不受影响；
# - --with-graph 的停机窗口只有图查询短暂 503/无数据，FTS/向量检索可用（kb-api 停了）；
# - 日志由调用方重定向落盘（cron `>>` / systemd StandardOutput=append:），本脚本不落盘；
# - COMPOSE_FILE 环境变量可换栈（默认 docker/docker-compose.kb.yml，全栈传
#   docker/docker-compose.full.yml——kb-build 的 embedding/OCR 接线随之指向栈内服务）。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

COMPOSE_FILE="${COMPOSE_FILE:-docker/docker-compose.kb.yml}"
COMPOSE="docker compose -f $COMPOSE_FILE"

echo "[daily-update] $(date -Is) 增量更新开始（$COMPOSE_FILE）"
# 数据段：增量拉取 + 入库 + 配套矩阵 + 三仓代码快照（幂等，可中断重跑续传）
$COMPOSE run --rm kb-build update

if [[ "${1:-}" == "--with-graph" ]]; then
    echo "[daily-update] $(date -Is) 图重建停机窗口开始"
    $COMPOSE stop kb-api
    # 停 API 后建图（Kùzu 单写者）；kb-build 与 kb-api 共享 data 卷，图写在宿主机目录
    $COMPOSE run --rm kb-build graph
    $COMPOSE start kb-api
    echo "[daily-update] $(date -Is) 图重建完成，kb-api 已恢复"
fi

echo "[daily-update] $(date -Is) 增量更新结束"
