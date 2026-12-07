# vllm-kb 主镜像：检索 API（serve_api）、审核工作台（review_ui）、构建/更新流水线（maintain）
# 三类服务共用本镜像，用不同 command 启动（见 docker-compose.kb.yml）。
#
# 数据不入镜像：data/（约 1~6GB）由 volume 挂载；config.json 由宿主机挂载。
# 离线构建（业务环境无 pip 源）：先在有网机器 `pip download -r requirements.txt -d wheels/`，
# 把 wheels/ 一起 COPY 进来 `pip install --no-index --find-links wheels/`（见 wiki/deployment.md）。
FROM python:3.10-slim

ENV PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1：lancedb/pyarrow 原生库依赖；curl：healthcheck
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
# pyarrow>=19 在 import 时硬检查 numpy>=2.0，会与 lancedb 依赖链解析冲突——
# 先固定 pyarrow<19，再装 requirements（resolver 自动选兼容组合，见 requirements.txt 注释）
RUN pip install "pyarrow<19" && pip install -r requirements.txt

COPY vllm_kb ./vllm_kb
COPY scripts ./scripts

ENV VLLM_KB_DATA_ROOT=/app/data

EXPOSE 8000
# 默认启动只读检索 API；审核工作台/构建流水线用 compose 覆盖 command
CMD ["python", "scripts/serve_api.py", "--host", "0.0.0.0", "--port", "8000"]
