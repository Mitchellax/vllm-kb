"""PP-OCR 独立检索服务（FastAPI，容器部署形态）。

把本地 PP-OCR 从知识库主进程里拆出来：paddle 全家桶（paddlepaddle/paddleocr/opencv）
与主链路的依赖集合互相冲突（paddle 链 pin numpy<2，lancedb 链要求 numpy>=2），
之前靠独立 venv 子进程隔离；容器化后直接拆成本服务，主进程零 paddle 依赖。

协议与 vllm-kb 的 OCR api/custom 模式完全一致（vllm_kb/ocr.py `_ocr_via_custom`）：

    POST /ocr   body: {"image": "<base64>", "filename": "x.png", "model": "<可选>"}
                resp: {"text": "...", "confidence": 0.93}
    GET  /health    {"status": "ok" | "degraded", ...}

置信度为引擎逐行平均（confidence_source=service），符合 kb 侧"置信度单一来源"原则。
第二意见复核（ocr_pp_base 指向本服务）只取 text；主 OCR（ocr_api_base 指向本服务）
则 text + confidence 都消费。

并行流水：单 worker 进程内推理串行（paddle 引擎非线程安全，进程内加锁）；
`--workers N`（env PPOCR_WORKERS）起 N 个 worker，每个进程独立一份引擎，
吞吐近似线性扩展（4 worker 约 20 分钟/700 张 → 5 分钟）。每个 worker 首次
初始化引擎约 10 秒（paddle 冷启动），模型权重缓存 /models（volume 持久化）。

启动：
    python -m uvicorn app:app --host 0.0.0.0 --port 8100 --workers 2
"""
from __future__ import annotations

import base64
import binascii
import contextlib
import os
import tempfile
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MAX_B64_CHARS = 8 * 1024 * 1024   # base64 文本长度上限（约 6MB 原图）
MAX_IMAGE_BYTES = 6 * 1024 * 1024

ENGINE_INIT_TIMEOUT_HINT = (
    "请确认模型权重已预置到 PADDLE_PDX_CACHE_HOME（默认 /models），"
    "或服务启动时有网络完成首次下载"
)

_engine = None          # 本 worker 进程的 paddleocr 引擎（懒初始化）
_engine_error = ""      # 最近一次初始化失败原因（/health 暴露）
_init_lock = threading.Lock()    # 引擎初始化互斥（懒加载只付一次冷启动）
_infer_lock = threading.Lock()   # 推理互斥：paddle 引擎非线程安全，进程内串行


@contextlib.asynccontextmanager
async def _lifespan(_app):
    """启动即初始化引擎（拉起时完成 paddle 冷启动与模型下载/校验）。

    失败不杀容器：/health 报 degraded，请求期返回 503 并给出线索——
    离线环境模型未预置时比 crash 更好诊断。
    """
    try:
        _get_engine()
    except Exception:  # noqa: BLE001 —— 已记录 _engine_error，容器保持在线
        pass
    yield


app = FastAPI(title="vllm-kb ppocr", version="1.0",
              description="PP-OCR 独立服务：vllm-kb OCR api/custom 协议的本地实现",
              lifespan=_lifespan)


class OcrRequest(BaseModel):
    image: str = ""          # base64，可带 data:image/png;base64, 前缀
    filename: str = ""       # 可选，仅用于扩展名推断
    model: str = ""          # 可选，协议兼容字段，本服务忽略


def _patch_new_ir() -> None:
    """aarch64 paddle 3.2.x PIR 模式加载 PP-OCR 模型 segfault 的规避（同 scripts/ppocr_runner.py）。

    paddlex 的 NEWIR_BLOCKLIST 是纯 Python 常量，把 PP-OCR 模型加进名单即自动
    enable_new_ir=False；PP_DISABLE_NEW_IR=0 可关掉此规避。
    """
    if os.environ.get("PP_DISABLE_NEW_IR", "1") != "1":
        return
    try:
        from paddlex.inference.models.runners.paddle_static.config import pp_option

        patched = set(pp_option.NEWIR_BLOCKLIST) | {
            "PP-OCRv5_medium_det", "PP-OCRv5_medium_rec",
            "PP-OCRv5_server_det", "PP-OCRv5_server_rec",
            "PP-OCRv6_medium_det", "PP-OCRv6_medium_rec",
            "PP-LCNet_x1_0_textline_ori",
        }
        pp_option.NEWIR_BLOCKLIST = patched
    except Exception:  # noqa: BLE001 —— paddlex 版本结构变化时静默跳过
        pass


def _new_engine():
    _patch_new_ir()
    from paddleocr import PaddleOCR

    try:  # 3.x 新 API
        return PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
                         use_textline_orientation=True, lang="ch", enable_mkldnn=False)
    except TypeError:  # 2.x 兼容
        return PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)


def _get_engine():
    """懒初始化引擎（进程内单例）。失败上抛，由调用方转 503；下次请求重试。"""
    global _engine, _engine_error
    if _engine is not None:
        return _engine
    with _init_lock:
        if _engine is None:
            t0 = time.time()
            try:
                _engine = _new_engine()
                _engine_error = ""
                print(f"[ppocr] engine ready in {time.time() - t0:.1f}s "
                      f"(pid={os.getpid()})", flush=True)
            except Exception as e:  # noqa: BLE001
                _engine_error = f"{type(e).__name__}: {e}"
                print(f"[ppocr] engine init failed: {_engine_error}", flush=True)
                raise
    return _engine


def _decode_image(s: str) -> bytes:
    data = (s or "").strip()
    if not data:
        raise HTTPException(status_code=400, detail="image 不能为空（需 base64 编码的图片内容）")
    if data.startswith("data:"):
        comma = data.find(",")
        if comma < 0:
            raise HTTPException(status_code=400, detail="data URI 缺少 ',' 分隔的 base64 段")
        data = data[comma + 1:].strip()
    if len(data) > MAX_B64_CHARS:
        raise HTTPException(status_code=413, detail="图片过大（base64 超 8MB 上限）")
    try:
        raw = base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"image 不是合法 base64：{e}")
    if not raw:
        raise HTTPException(status_code=400, detail="图片解码后为空")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413,
                            detail=f"图片过大：{len(raw)} 字节超上限 {MAX_IMAGE_BYTES}")
    return raw


def _ocr_path(engine, img_path: str) -> tuple[str, float | None]:
    """引擎推理：返回 (全文, 置信度=逐行平均)。兼容 paddleocr 3.x / 2.x。"""
    texts: list[str] = []
    scores: list[float] = []
    if hasattr(engine, "predict"):  # 3.x
        for res in engine.predict(img_path):
            d = res.json.get("res", res.json) if hasattr(res, "json") else {}
            texts.extend(d.get("rec_texts") or [])
            scores.extend(float(v) for v in (d.get("rec_scores") or []))
    else:  # 2.x：[box, (text, score)] 结构
        for page in (engine.ocr(img_path, cls=True) or []):
            for line in (page or []):
                if line and len(line) >= 2 and isinstance(line[1], (list, tuple)):
                    texts.append(str(line[1][0]))
                    if len(line[1]) > 1:
                        try:
                            scores.append(float(line[1][1]))
                        except (TypeError, ValueError):
                            pass
    conf = round(sum(scores) / len(scores), 4) if scores else None
    return "\n".join(texts), conf


@app.post("/ocr")
def ocr(req: OcrRequest):
    """图片 → 文本 + 置信度（custom 协议）。引擎不可用返回 503，不静默降级。"""
    raw = _decode_image(req.image)
    try:
        engine = _get_engine()
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503,
                            detail=f"PP-OCR 引擎不可用（{e}）。{ENGINE_INIT_TIMEOUT_HINT}")
    ext = Path(req.filename or "x.png").suffix.lstrip(".").lower() or "png"
    tmp = tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False)
    try:
        tmp.write(raw)
        tmp.close()
        with _infer_lock:  # 进程内串行；并行靠多 worker 进程
            text, conf = _ocr_path(engine, tmp.name)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"OCR 推理失败（{type(e).__name__}: {e}）")
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    return {"text": text, "confidence": conf, "engine": "PP-OCR(local)"}


@app.get("/health")
def health():
    return {
        "status": "ok" if _engine is not None else "degraded",
        "engine_ready": _engine is not None,
        "error": _engine_error,
        "workers": os.environ.get("PPOCR_WORKERS", "1"),
        "cache_home": os.environ.get("PADDLE_PDX_CACHE_HOME", "/models"),
    }
