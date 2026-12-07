# PP-OCR 独立服务镜像：paddle 全家桶只进本镜像（numpy<2 依赖链与 kb 主镜像物理隔离）。
# 服务实现见 docker/ppocr/app.py（vllm-kb OCR api/custom 协议）。
FROM python:3.10-slim

ENV PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PADDLE_PDX_CACHE_HOME=/models \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=1 \
    PP_DISABLE_NEW_IR=1

# libgl1/libglib2.0-0：opencv 运行库（paddleocr 依赖链）；libgomp1：paddle；curl：healthcheck
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY docker/ppocr/requirements.txt ./
RUN pip install -r requirements.txt

COPY docker/ppocr/app.py ./

# 构建期预热：联网构建时把模型权重下进 /models 层，运行期离线可用（失败不阻断构建，
# 运行期启动 warmup 会重试；离线构建需预置权重目录挂载 /models，见 wiki/ocr.md）
RUN python -c "import app; app._get_engine()" || echo "[build] 模型预热跳过（构建机无网时属预期）"

EXPOSE 8100
# 多 worker = 多引擎进程并行流水（每 worker 独立引擎 + 独占一份模型内存）
CMD python -m uvicorn app:app --host 0.0.0.0 --port 8100 --workers ${PPOCR_WORKERS:-2}
