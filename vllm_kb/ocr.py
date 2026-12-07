"""OCR 引擎抽象：签名导向 OCR（图片 → 文本 → 错误签名提取）。

provider 可插拔（config source 的 ocr_provider 字段）：
- "api":    HTTP OCR 服务（内网外接，业务环境默认形态），两种调用模式（ocr_api_mode）：
  * "custom"（默认）: 自研协议 POST {ocr_api_base}/ocr
        body: {"image": "<base64>", "filename": "x.png", "model": "<可选>"}
        resp: {"text": "...", "confidence": 0.93}
        置信度来源 = 服务端（confidence_source="service"）。
  * "openai": OpenAI 兼容接口（vLLM 部署的 DeepSeek-OCR 等）：
        POST {ocr_api_base}/chat/completions，model=ocr_api_model（必填），
        messages 内联 data URI 图片；响应取 choices[0].message.content。
        置信度来源 = **模型自报**（confidence_source="model"）。
- "paddle": PaddleOCR（本地、中文强）。**首次运行会下载模型**，离线业务环境需预置
          模型目录（有网环境先跑一次再拷贝）。paddleocr 2.x/3.x API 有差异，已做容错。
          置信度来源 = 引擎逐行平均（confidence_source="engine"）。
- "none":   占位——仅框架，返回空文本（跳过 OCR）。

**置信度单一来源原则**（重要）：同一份 OCR 结果只采用一个来源的置信度，不做多源
融合或启发式二次打分——混合来源会让回溯时无法判断分数出处。OpenAI 兼容协议本身
不返回置信度，故由提示词要求模型在末行自报 `CONFIDENCE: <0~1 小数>`；自报异常
（缺失 / 不可解析 / 越界 / 格式污染 / 自相矛盾）统一置 confidence=None 并打
anomaly 标记，交人工审核，而不是回退到启发式评分（中文 OCR 主要错误是形近字，
产出仍是合法可打印字符，纯文本启发式无法识别）。

无 API 且未显式选本地时的交互询问见 sources.ImageSource（tty 询问本地/跳过）。
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError

# 扩展名 → data URI mime
_MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
         "webp": "image/webp", "gif": "image/gif"}

# OpenAI 兼容模式提示词（**v2 默认已改为模型原生极简指令 "OCR"**——2026-10 业务实测
# paddleocr-vl-1.6：长提示词 + vLLM 默认温度 1 会带崩输出（大量 LOC 标签/乱码）；
# 温度 0 + 极简提示词精度正常，且该类 OCR 专用模型不支持自报置信度（logprobs 取）。
# 本常量保留为**自报提示词参考**：通用 VL 模型场景可用 config `ocr_api_prompt`
# 换回（要求模型末行自报 CONFIDENCE）。
_CONFIDENCE_PROMPT = (
    "请识别图片中的全部文字，原样返回，不要添加解释，"
    "不要输出坐标标记或 <|...|> 类特殊符号。\n"
    "最后另起一行，只输出你对本次识别整体准确度的置信度，"
    "格式严格为 CONFIDENCE: <0 到 1 之间的小数>（例如 CONFIDENCE: 0.92）。"
)
_CONF_MARK_RE = re.compile(r"(?i)^\s*confidence\b")          # 行首出现 CONFIDENCE 标记
_CONF_LINE_RE = re.compile(r"(?i)^\s*confidence\s*[:：]\s*(.*)$")
_CONF_INLINE_RE = re.compile(r"(?i)\bconfidence\s*[:：]\s*([0-9]*\.?[0-9]+)\s*$")
# vLLM/DeepSeek-OCR 输出尾部的特殊 token（<|end▁of▁sentence|> 等）——挂在 CONFIDENCE
# 值后面或单独占行都会让"严格末行"判定与数值解析失败 → 大量误报 missing（2026-10
# 业务实测 700 条统一 anomaly=missing，简单截图也中）。行尾特殊 token 先剥再判。
_SPECIAL_TAIL_RE = re.compile(r"(?:\s*<\|[^<>|]*\|>)+\s*$")
_CONF_VALUE_RE = re.compile(r"(?i)^\s*confidence\s*[:：]\s*([0-9]*\.?[0-9]+)")
# 整个 token 都是特殊 token（logprobs 统计剔除用；vLLM 的 logprobs 含特殊 token，
# 不过滤会把 exp(mean logprob) 拉低到无意义）
_SPECIAL_TOKEN_RE_FULL = re.compile(r"^(?:\s*<\|[^<>|]*\|>)+$")

# 异常码（confidence=None 时的原因，用于审核分流与日志）
ANOMALY_MISSING = "missing"              # 未找到 CONFIDENCE 行
ANOMALY_UNPARSABLE = "unparsable"        # 找到但数值不可解析
ANOMALY_OUT_OF_RANGE = "out_of_range"    # 数值不在 [0,1]
ANOMALY_MISPLACED = "misplaced"          # 不在末尾 / 出现多次（格式污染正文）
ANOMALY_CONTRADICTORY = "contradictory"  # 正文为空却自报高置信
ANOMALY_REPETITION = "repetition"        # 贪婪解码周期吸引子：小 VLM 对看不见尽头的无结构
                                         # 数字长列表读一段后开始循环（repetition penalty 只
                                         # 加长周期烧满 max_tokens，不能靠惩罚根治）
ANOMALY_NUMERIC_SOUP = "numeric_soup"    # 无结构数字汤：图片不截断、正文是数字流——logprobs
                                         # 对确定性重复天然偏高（如 0.968），置信度判别失效，
                                         # 用字符类结构检测补位

# 提示词版本：改动提示词/解析规则时必须 +1——引擎指纹随之变化，已有 ocr.json 缓存
# 全部失效并自动重算（避免"图片没变、提示词变了，结果还是旧的"）。
# v3（2026-10 业务实测 paddleocr-vl-1.6）：极简提示词 "OCR" + 温度 0 + logprobs 置信度
# （模型不自报）——温度 1 的旧调用输出带崩（LOC 标签/乱码），全部缓存需重算。
_OCR_PROMPT_VERSION = 3

# 高置信阈值默认值（source 级 ocr_min_confidence 可覆盖）：只有 ≥ 阈值才注入正文进检索库
DEFAULT_MIN_CONFIDENCE = 0.6
# 第二意见（PP）复核一致阈值：低置信/no_confidence 结果 agree≥此值 → 翻案自动采纳。
# 高置信不受此阈值影响（PP 不审 layout，对高置信的版面取舍有系统性分歧误报，四图实证）。
DEFAULT_CROSS_THRESHOLD = 0.85

# 签名导向：只保留"可判错"的签名类型（能定位问题的算子/错误码/模型/版本）
JUDGABLE_KINDS = ("kernel", "op", "errcode", "model", "version")


class OcrUnavailable(RuntimeError):
    """OCR 引擎不可用（未安装 / 初始化失败）。调用方应降级处理，不中断导入。"""


class OcrApiError(RuntimeError):
    """OCR API 调用失败（不可达 / 非 200 / 响应格式错误）。消息带定位上下文。

    status: HTTP 状态码（不可达/非 HTTP 失败为 None）——调用方可据此做参数级
    降级重试（如服务端不支持 logprobs/top_logprobs 时 400，去掉再试）。
    """

    def __init__(self, msg: str, status: "int | None" = None):
        super().__init__(msg)
        self.status = status


@dataclass
class OcrResult:
    """单张图片的 OCR 结果（含置信度来源与自报异常标记，便于回溯与审核分流）。"""
    text: str = ""
    confidence: Optional[float] = None
    confidence_source: str = "none"   # model（模型自报）| service（服务端）| engine（本地引擎）| none
    anomaly: str = ""                 # "" 表示正常；否则见 ANOMALY_*
    raw_confidence: str = ""          # 自报原文（回溯用）
    provider: str = ""
    mode: str = ""
    model: str = ""
    elapsed_s: float = 0.0

    @property
    def needs_review(self) -> bool:
        """自报异常 → 交人工审核（不静默当作低置信处理）。"""
        return bool(self.anomaly)


@dataclass
class OcrConfig:
    """从 config 解析出的 OCR 配置（请求期端点与审核工作台连通性测试共用同一来源）。"""
    source_id: str = ""
    provider: str = "ask"
    api_base: str = ""
    api_key: str = ""
    model: str = ""
    mode: str = "custom"
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    # HTTP 超时（秒）：0 = 用 VLLM_KB_OCR_TIMEOUT env（默认 60）。VLM 类 OCR 对
    # 大图/密集图（整页截图、长表格）可能需要数分钟——业务实测 paddle 服务端
    # 100+ toks 时仍有图超 60s。image 源 config `ocr_timeout` 同族配置。
    timeout: int = 0
    # openai 模式生成上限：**必须显式传**——vLLM 服务端默认截断时末行 CONFIDENCE
    # 缺失，700 张图统一误报 missing（2026-10 业务实测）。image 源 `ocr_max_tokens`。
    max_tokens: int = 4096
    # 采样温度：**默认 0**——vLLM 默认温度 1 会带崩 OCR 专用模型输出（LOC 标签/乱码，
    # 2026-10 业务实测）。image 源 `ocr_temperature`。
    temperature: float = 0.0
    # 提示词：**默认模型原生极简指令 "OCR"**（paddleocr-vl 类 OCR 专用模型实测精度
    # 最佳）；通用 VL 模型可用 `ocr_api_prompt` 换自报提示词（参考 _CONFIDENCE_PROMPT）。
    prompt: str = "OCR"
    # 交叉一致度阈值：第二意见（PP）复核 ≥ 此值视为复核一致——低置信/no_confidence
    # 结果翻案自动采纳（不进待办）；< 此值进「有分歧」待办。高置信不受影响（PP 不审
    # layout，对高置信的版面取舍有系统性分歧误报）。image 源 `ocr_cross_threshold`。
    cross_threshold: float = 0.85
    # PP 第二意见复核总开关（image 源 `ocr_second_opinion`，默认开）：装了 paddleocr
    # 即启用复核；false 可单独关闭（复核拖慢构建/临时停用）——主 OCR 是外部 API，
    # 此开关只影响第二意见，不影响主链路。
    second_opinion: bool = True
    # PP 专用解释器（image 源 `ocr_pp_python`，空=同进程 import）：独立 venv 隔离模式
    # （如 `~/ppvenv/bin/python`）——vllm-ascend 共享 venv 场景必用，主 venv 零 paddle 依赖。
    pp_python: str = ""
    # PP 专用 PYTHONPATH（image 源 `ocr_pp_pythonpath`，仅注入 runner 子进程）：无 venv
    # 的容器场景用 `pip install --target=/opt/ppdeps ...` 隔离安装 + 此字段指向该目录——
    # **主进程环境零改动**（不遮蔽系统 numpy/pandas，opencv 硬 pin 的副本只在子进程生效）。
    pp_pythonpath: str = ""
    # PP-OCR 独立服务（image 源 `ocr_pp_base`，如 http://ppocr:8100）：容器部署形态——
    # PP-OCR 拆成独立 FastAPI 服务（docker/ppocr/），经 custom 协议（POST {base}/ocr）
    # 调用。设置后优先于 pp_python 子进程模式；主进程零 paddle 依赖且天然带超时。
    pp_base: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def usable_for_request(self) -> bool:
        """请求期（服务端）可用：仅 api 模式（本地 OCR 不在服务端执行）。"""
        return self.provider == "api" and bool(self.api_base)


def as_confidence_threshold(v) -> float:
    """解析 ocr_min_confidence（非法/缺失回默认值，钳制到 [0,1]）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return DEFAULT_MIN_CONFIDENCE
    return min(max(f, 0.0), 1.0)


def as_timeout_seconds(v) -> int:
    """解析 ocr_timeout（非法/缺失/≤0 回 0 = 用 VLLM_KB_OCR_TIMEOUT env 默认）。"""
    try:
        n = int(v)
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def as_max_tokens(v) -> int:
    """解析 ocr_max_tokens（非法/缺失/≤0 回默认 4096；vLLM 服务端默认截断是
    700 张图统一 missing 的直接原因——显式值必须足够容纳 OCR 全文 + CONFIDENCE 行）。"""
    try:
        n = int(v)
    except (TypeError, ValueError):
        return 4096
    return n if n > 0 else 4096


def as_temperature(v) -> float:
    """解析 ocr_temperature（非法/缺失/负值回 0——vLLM 默认温度 1 会带崩 OCR 专用
    模型输出，2026-10 业务实测）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if f >= 0 else 0.0


def as_prompt(v) -> str:
    """解析 ocr_api_prompt（空/缺失回模型原生极简指令 "OCR"）。"""
    s = str(v or "").strip()
    return s or "OCR"


def as_bool(v, default: bool = True) -> bool:
    """宽松布尔解析（JSON true/false 之外容忍字符串 "true"/"false"/"1"/"0"）。"""
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "on")


def ocr_config_from_cfg(cfg) -> Optional[OcrConfig]:
    """从 config 的 image source 解析 OCR 配置。

    与 review.probe_ocr_connectivity（审核工作台"测试连通"）同源，避免两处解析漂移。
    无 image source 返回 None。
    """
    sc = next((s for s in cfg.effective_sources() if s.type == "image"), None)
    if sc is None:
        return None
    return OcrConfig(
        source_id=str(getattr(sc, "id", "") or ""),
        provider=str(sc.get("ocr_provider", "ask") or "ask").lower(),
        api_base=str(sc.get("ocr_api_base", "") or ""),
        api_key=str(sc.get("ocr_api_key", "") or os.environ.get("OCR_API_KEY", "")),
        model=str(sc.get("ocr_api_model", "") or ""),
        mode=str(sc.get("ocr_api_mode", "custom") or "custom").lower(),
        min_confidence=as_confidence_threshold(sc.get("ocr_min_confidence")),
        timeout=as_timeout_seconds(sc.get("ocr_timeout")),
        max_tokens=as_max_tokens(sc.get("ocr_max_tokens")),
        temperature=as_temperature(sc.get("ocr_temperature")),
        prompt=as_prompt(sc.get("ocr_api_prompt")),
        cross_threshold=as_confidence_threshold(sc.get("ocr_cross_threshold")),
        second_opinion=as_bool(sc.get("ocr_second_opinion"), default=True),
        pp_python=str(sc.get("ocr_pp_python", "") or ""),
        pp_pythonpath=str(sc.get("ocr_pp_pythonpath", "") or ""),
        pp_base=str(sc.get("ocr_pp_base", "") or ""),
    )


def sniff_image_ext(raw: bytes, fallback: str = "png") -> str:
    """按魔数判断图片类型（不信任扩展名），返回 png/jpg/webp/gif。"""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "webp"
    return fallback


def parse_self_confidence(content: str) -> tuple[str, Optional[float], str, str]:
    """解析 OpenAI 兼容 OCR 返回文本中模型自报的置信度（末行 `CONFIDENCE: 0.xx`）。

    返回 (纯文本, 置信度或 None, 异常码, 自报原文)。异常码见 ANOMALY_*。
    严格只在**末行**接受该标记：出现在中间视为格式污染（misplaced），避免把正文里
    偶然出现的 "confidence:" 当成自报值而截断正文。
    **特殊 token 容忍**（2026-10 业务实测 700 条误报 missing）：模型/VLLM 会在输出尾
    挂 <|end▁of▁sentence|> 类特殊 token——标记行之后只有特殊 token 行、或标记行值后
    挂特殊 token，都仍按末行处理（值取前导数字）。
    """
    raw = content or ""
    lines = raw.splitlines()
    idxs = [i for i, ln in enumerate(lines) if _CONF_MARK_RE.match(_SPECIAL_TAIL_RE.sub("", ln))]
    if len(idxs) > 1:
        return raw.strip(), None, ANOMALY_MISPLACED, lines[idxs[0]].strip()
    if idxs:
        i = idxs[0]
        tail = [_SPECIAL_TAIL_RE.sub("", ln).strip() for ln in lines[i + 1:]]
        if any(tail):     # 标记行后还有实质内容 → 格式污染
            return raw.strip(), None, ANOMALY_MISPLACED, lines[i].strip()
        line = lines[i]
        body = "\n".join(lines[:i]).strip()
        m = _CONF_VALUE_RE.match(_SPECIAL_TAIL_RE.sub("", line))
        value_raw = (m.group(1) if m else "").strip()
        if not value_raw:
            return body, None, ANOMALY_UNPARSABLE, line.strip()
        try:
            value = float(value_raw)
        except ValueError:
            return body, None, ANOMALY_UNPARSABLE, line.strip()
        if not 0.0 <= value <= 1.0:
            return body, None, ANOMALY_OUT_OF_RANGE, line.strip()
        if not body and value >= 0.5:
            return body, None, ANOMALY_CONTRADICTORY, line.strip()
        return body, value, "", line.strip()
    # 兜底：标记内联在末行文字尾部（"…报错 CONFIDENCE: 0.9"）；尾部特殊 token 容忍
    inline_raw = _SPECIAL_TAIL_RE.sub("", raw)
    m = re.search(r"(?i)\bconfidence\s*[:：]\s*([0-9]*\.?[0-9]+)\s*$", inline_raw)
    if m:
        body = inline_raw[:m.start()].strip()
        try:
            value = float(m.group(1))
        except ValueError:
            return body, None, ANOMALY_UNPARSABLE, m.group(0)
        if not 0.0 <= value <= 1.0:
            return body, None, ANOMALY_OUT_OF_RANGE, m.group(0)
        if not body and value >= 0.5:
            return body, None, ANOMALY_CONTRADICTORY, m.group(0)
        return body, value, "", m.group(0)
    return raw.strip(), None, ANOMALY_MISSING, ""


def engine_fingerprint(provider: str, mode: str, model: str) -> str:
    """OCR 引擎指纹 = provider | mode | model | 提示词版本。

    ocr.json 的幂等键 = **sha256 + 指纹**：换模型 / 换调用模式 / 改提示词后自动重算，
    避免"图片没变、引擎变了，结果还是旧的"。阈值（ocr_min_confidence）**不进指纹**——
    调阈值只需重新判定，无需重跑 OCR。
    """
    import hashlib

    raw = f"{provider}|{mode}|{model}|p{_OCR_PROMPT_VERSION}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def extract_judgable_signatures(text: str) -> list[dict]:
    """签名导向：只提取"可判错"的签名（算子/错误码/模型/版本），返回 [{"text","kind"}]。"""
    from .signature import extract_signatures

    return [{"text": s.text, "kind": s.kind}
            for s in extract_signatures(text or "") if s.kind in JUDGABLE_KINDS]


# ---------------- 双引擎交叉（第二意见）公共工具 ----------------

def norm_text(t: str) -> str:
    """对比前归一：去全部空白——OCR 换行/空格位置不定，不参与扣分（字符级公平）。"""
    return "".join((t or "").split())


def score_pair(expect: str, actual: str) -> float:
    """字符一致度 = SequenceMatcher ratio（去空白后对比；双引擎交叉/基准集共用）。"""
    e, a = norm_text(expect), norm_text(actual)
    if not e and not a:
        return 1.0
    if not e or not a:
        return 0.0
    from difflib import SequenceMatcher

    return SequenceMatcher(None, e, a).ratio()


# PP-OCR 引擎实例进程内缓存（懒加载；失败标记避免每图重试拖慢构建）
_PPOCR_ENGINE = None
_PPOCR_FAILED = False

# 子进程长驻客户端单例（ocr_pp_python 配置的独立 venv 隔离模式）
_PP_SUBPROC = None
_PP_SUBPROC_FAILED = False


class PpocrSubprocess:
    """PP-OCR 子进程长驻客户端（**vllm-ascend 共存方案**）。

    主 venv（vllm-ascend 共享环境）不能装/换 opencv（破坏依赖链）——paddle 全家桶放
    独立 venv，主进程经 `ppvenv/bin/python scripts/ppocr_runner.py --serve` 的
    stdin/stdout JSON 行协议逐图调用：paddle 冷启动只付一次，主 venv 零 paddle 依赖。
    """

    def __init__(self, pp_python: str, pp_pythonpath: str = ""):
        import collections
        import subprocess
        import threading

        runner = Path(__file__).resolve().parents[1] / "scripts" / "ppocr_runner.py"
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        if pp_pythonpath:  # --target 隔离安装目录：只注入 runner 子进程（主进程不遮蔽系统包）
            env["PYTHONPATH"] = (pp_pythonpath + os.pathsep + env["PYTHONPATH"]
                                 if env.get("PYTHONPATH") else pp_pythonpath)
        self._errbuf = collections.deque(maxlen=80)  # 子进程 stderr 环形缓冲（死因自报告）
        self.p = subprocess.Popen(
            [pp_python, "-X", "utf8", str(runner), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, env=env)
        # 后台线程持续排空 stderr（不读会塞满管道缓冲区死锁 runner）；进程死后尾部
        # stderr（Traceback / segfault / OOM-kill 痕迹）随 RuntimeError 上抛。
        self._t = threading.Thread(target=self._drain_stderr, daemon=True)
        self._t.start()

    def _drain_stderr(self) -> None:
        try:
            for line in self.p.stderr:
                self._errbuf.append(line.rstrip())
        except Exception:  # noqa: BLE001 —— 进程死后 stderr 关闭，静默收尾
            pass

    def _stderr_tail(self) -> str:
        return " | ".join(list(self._errbuf)[-6:])

    def text(self, img_path: str) -> str:
        self.p.stdin.write(str(img_path).replace("\n", " ") + "\n")
        self.p.stdin.flush()
        # 容错读取：跳过空行/库打印混入的非 JSON 行（理论上 runner 已把 stdout 全部
        # 换成 stderr，这里兜底防御），上限 50 行防死循环。
        d = None
        for _ in range(50):
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"PP runner 管道已关闭（进程退出）"
                                   f" stderr 尾部: {self._stderr_tail() or '<空>'}")
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
                break
            except ValueError:  # 截断/损坏 JSON 行 → 跳过继续读
                continue
        if d is None:
            raise RuntimeError(f"PP runner 连续 50 行无有效 JSON（协议错位）"
                               f" stderr 尾部: {self._stderr_tail() or '<空>'}")
        if d.get("error"):
            raise RuntimeError(f"PP runner: {d['error']}")
        return str(d.get("text", "") or "")

    def close(self) -> None:
        try:
            self.p.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            self.p.kill()


# PP-OCR 独立服务（ocr_pp_base）失败标记：HTTP 不可达/协议错时置位，本次构建不再尝试
_PP_HTTP_FAILED = False


def _ppocr_via_http(img_path, pp_base: str, timeout: int = 0) -> str:
    """经独立 PP-OCR 服务取第二意见文本（custom 协议：POST {base}/ocr）。

    与主 OCR 的 api/custom 模式同协议（_ocr_via_custom），服务端见 docker/ppocr/。
    失败上抛异常，由 ppocr_second_opinion 统一降级为 None（不阻塞主流程）。
    """
    raw, ext = _read_image_bytes(img_path)
    b64 = base64.b64encode(raw).decode()
    name = str(img_path).rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    body = {"image": b64, "filename": name or f"image.{sniff_image_ext(raw, ext or 'png')}"}
    data = _post_json(pp_base.rstrip("/") + "/ocr", body, "", timeout=timeout or _HTTP_TIMEOUT)
    return str(data.get("text", "") or "")


def ppocr_second_opinion(img_path, pp_python: str = "", pp_pythonpath: str = "",
                         pp_base: str = "", timeout: int = 0) -> "str | None":
    """本地 PP-OCR（v5/v6 det+rec）第二意见文本。不可用/失败 → None（不阻塞主流程）。

    PP 不审 layout：全量文本流，与 VL 的版面取舍会有系统性"分歧"（侧栏/目录）——
    其一致度只用于**低置信结果的复核翻案**，高置信结果的分歧是预期误报（不进队列）。
    可选依赖四种模式（优先级从上到下）：
    - pp_base 指向独立 PP-OCR 服务（如 `http://ppocr:8100`）：**HTTP 容器形态**——
      PP-OCR 拆成独立 FastAPI 服务（docker/ppocr/），主进程零 paddle 依赖，
      超时由 HTTP 客户端保证（子进程模式的管道读无超时问题不复存在）；
    - pp_python 为空（默认）：同进程懒 import paddleocr——主 venv 可自由安装时用；
    - pp_python 指向独立解释器（如 `~/ppvenv/bin/python`）：**子进程长驻隔离**——
      vllm-ascend 共享 venv 场景必用（主 venv 零 paddle/opencv 改动）；
    - pp_python + pp_pythonpath（`pip install --target=/opt/ppdeps` 安装目录）：无 venv
      的**容器场景**——依赖装进独立目录，仅 runner 子进程注入 PYTHONPATH，系统
      numpy/pandas/opencv 零改动（paddlex 的 opencv==4.10.0.84 硬 pin 副本只在子进程生效）。
    paddle 3.3.1 CPU 的 oneDNN+PIR 兼容 bug 用 enable_mkldnn=False 规避。
    """
    global _PPOCR_ENGINE, _PPOCR_FAILED, _PP_SUBPROC, _PP_SUBPROC_FAILED, _PP_HTTP_FAILED
    if pp_base.strip():
        # ---- 独立服务模式（容器部署形态，优先于子进程/同进程） ----
        if _PP_HTTP_FAILED:
            return None
        try:
            return _ppocr_via_http(img_path, pp_base.strip(), timeout=timeout)
        except Exception as e:  # noqa: BLE001 —— 服务不可用只降级不阻塞
            print(f"[ocr] PP 服务复核不可用（{type(e).__name__}: {e}）"
                  f"——本次构建不再尝试（检查 ocr_pp_base 地址与 ppocr 服务状态）", flush=True)
            _PP_HTTP_FAILED = True
            return None
    if pp_python.strip():
        # ---- 子进程隔离模式 ----
        if _PP_SUBPROC_FAILED:
            return None
        try:
            if _PP_SUBPROC is None:
                _PP_SUBPROC = PpocrSubprocess(pp_python.strip(), pp_pythonpath.strip())
            return _PP_SUBPROC.text(str(img_path))
        except Exception as e:  # noqa: BLE001 —— runner 崩溃/不可用只降级不阻塞
            print(f"[ocr] PP 子进程复核不可用（{type(e).__name__}: {e}）"
                  f"——本次构建不再尝试（检查 ocr_pp_python 解释器路径与独立 venv）", flush=True)
            _PP_SUBPROC_FAILED = True
            try:
                if _PP_SUBPROC is not None:
                    _PP_SUBPROC.close()
            except Exception:  # noqa: BLE001
                pass
            _PP_SUBPROC = None
            return None
    # ---- 同进程模式 ----
    if _PPOCR_FAILED:
        return None
    try:
        if _PPOCR_ENGINE is None:
            from paddleocr import PaddleOCR

            try:  # 3.x 新 API
                _PPOCR_ENGINE = PaddleOCR(use_doc_orientation_classify=False,
                                          use_doc_unwarping=False,
                                          use_textline_orientation=True, lang="ch",
                                          enable_mkldnn=False)
            except TypeError:  # 2.x 兼容
                _PPOCR_ENGINE = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
        if hasattr(_PPOCR_ENGINE, "predict"):  # 3.x
            lines = []
            for res in _PPOCR_ENGINE.predict(str(img_path)):
                d = res.json.get("res", res.json) if hasattr(res, "json") else {}
                lines.extend(d.get("rec_texts") or [])
            return "\n".join(lines)
        out = _PPOCR_ENGINE.ocr(str(img_path), cls=True)  # 2.x
        lines = []
        for page in (out or []):
            for line in (page or []):
                if line and len(line) >= 2 and isinstance(line[1], (list, tuple)):
                    lines.append(str(line[1][0]))
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001 —— 第二意见尽力而为，任何失败不阻塞主流程
        print(f"[ocr] PP-OCR 第二意见不可用（{type(e).__name__}: {e}）"
              f"——本次构建不再尝试（pip install paddleocr paddlepaddle 可启用）", flush=True)
        _PPOCR_FAILED = True
        return None


def enrich_ocr_artifact(art: "OcrArtifact", img_path, *, min_confidence: float,
                        cross_threshold: float = DEFAULT_CROSS_THRESHOLD,
                        enabled: bool = True, pp_python: str = "",
                        pp_pythonpath: str = "", pp_base: str = "",
                        save=None, image_ref: str = "") -> bool:
    """OCR 产物双引擎增强（in place）：第二意见复核（幂等）+ 低置信翻案判定。

    - **enabled=False 直接跳过**（`ocr_second_opinion: false`——复核单独开关，主 OCR
      是外部 API 不受影响）；PP 懒加载失败也自动跳过；
    - **pp_base**：独立 PP-OCR 服务地址（容器部署形态，优先）；
    - **pp_python**：独立解释器路径（子进程隔离模式，vllm-ascend 共享 venv 必用）；
    - PP 全量复核：art.second_opinion 为空才跑（ocr.json 缓存幂等）；
    - **翻案**：低置信（无结构异常）+ PP 一致 ≥cross_threshold → confidence 提到
      cross_threshold、source=cross_confirmed（自动采纳，不进待办）；
    - 结构类 anomaly（truncated/contradictory/misplaced/missing）不翻案；
    - 高置信不受影响（PP 不审 layout，版面取舍分歧是预期误报）。
    save: 传入则**有变更时**回写缓存（幂等标记落盘）；无变更不写（mtime 不动）。
    返回是否发生变更。
    """
    changed = False
    if enabled and not art.second_opinion:
        pp = ppocr_second_opinion(img_path, pp_python=pp_python,
                                  pp_pythonpath=pp_pythonpath, pp_base=pp_base)
        if pp is not None:
            art.second_opinion = {"engine": "PP-OCR(local)", "text": pp,
                                  "agree": round(score_pair(pp, art.text or ""), 4)}
            changed = True
    if (not art.high_confidence and not art.anomaly
            and art.confidence is not None and art.confidence < min_confidence
            and art.second_opinion.get("agree") is not None
            and art.second_opinion["agree"] >= cross_threshold):
        art.confidence = cross_threshold
        art.confidence_source = "cross_confirmed"
        changed = True
        print(f"[ocr] 图片复核一致（agree={art.second_opinion['agree']}）→ 低置信翻案"
              f"自动采纳", flush=True)
    if changed and save is not None:
        save(art, image_ref=image_ref)
    return changed


def diff_opcodes(a: str, b: str) -> list[dict]:
    """行级 diff opcodes（unified 语义，前端渲染 GitHub 风格红/绿/上下文）。

    返回 [{tag: equal|replace|delete|insert, a: [i1,i2], b: [j1,j2],
           a_lines: [...], b_lines: [...]}]——a=主引擎行集，b=第二意见行集；
    equal 段折叠逻辑在前端（v1 后端不做上下文裁剪，块数少时直接全量渲染）。
    """
    from difflib import SequenceMatcher

    al = (a or "").splitlines()
    bl = (b or "").splitlines()
    sm = SequenceMatcher(None, al, bl, autojunk=False)
    return [{"tag": tag, "a": [i1, i2], "b": [j1, j2],
             "a_lines": al[i1:i2], "b_lines": bl[j1:j2]}
            for tag, i1, i2, j1, j2 in sm.get_opcodes()]


@dataclass
class OcrArtifact:
    """单张图片的 OCR 产物（`data/parsed/images/<stem>.ocr.json` 的内容）。

    既是幂等缓存，也是"能否进正文"的判定依据：只有 `high_confidence` 才注入正文
    （进 FTS + 向量）；低置信 / 自报异常只留签名线索并进审核队列。
    """
    sha256: str
    provider: str = ""
    mode: str = ""
    model: str = ""
    fingerprint: str = ""
    text: str = ""
    confidence: Optional[float] = None
    confidence_source: str = "none"
    anomaly: str = ""
    signatures: list = field(default_factory=list)
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    # 第二意见（PP-OCR 本地复核，全量跑、幂等缓存）：{"engine","text","agree"}；空=未复核
    second_opinion: dict = field(default_factory=dict)

    @property
    def high_confidence(self) -> bool:
        """高置信 = 有置信度 **且** 无自报异常 **且** ≥ 阈值。"""
        return (self.confidence is not None and not self.anomaly
                and self.confidence >= self.min_confidence)

    @property
    def review_reason(self) -> str:
        """需人工复核的原因（空串表示无需复核）：anomaly 优先于 low。"""
        if self.anomaly:
            return "anomaly"
        if self.confidence is None:
            return "no_confidence"
        if self.confidence < self.min_confidence:
            return "low"
        return ""

    def to_json(self, image_ref: str = "") -> dict:
        return {
            "image": image_ref,
            "sha256": self.sha256,
            "provider": self.provider,
            "mode": self.mode,
            "model": self.model,
            "engine_fingerprint": self.fingerprint,
            "text": self.text,
            "confidence": (round(self.confidence, 4)
                           if self.confidence is not None else None),
            "confidence_source": self.confidence_source,
            "anomaly": self.anomaly,
            "min_confidence": self.min_confidence,
            "text_included": self.high_confidence,
            "signatures": self.signatures,
            "second_opinion": (self.second_opinion or None),
        }

    @classmethod
    def from_json(cls, d: dict) -> "OcrArtifact":
        conf = d.get("confidence")
        return cls(
            sha256=str(d.get("sha256", "") or ""),
            provider=str(d.get("provider", "") or ""),
            mode=str(d.get("mode", "") or ""),
            model=str(d.get("model", "") or ""),
            fingerprint=str(d.get("engine_fingerprint", "") or ""),
            text=str(d.get("text", "") or ""),
            confidence=(float(conf) if isinstance(conf, (int, float)) else None),
            confidence_source=str(d.get("confidence_source", "none") or "none"),
            anomaly=str(d.get("anomaly", "") or ""),
            signatures=list(d.get("signatures") or []),
            min_confidence=as_confidence_threshold(d.get("min_confidence")),
            second_opinion=dict(d.get("second_opinion") or {}),
        )

    def evidence(self) -> dict:
        """进 `extra.evidence[].ocr` 的摘要（**不含任何路径**；出口白名单会再过一遍）。"""
        return {
            "confidence": (round(self.confidence, 4)
                           if self.confidence is not None else None),
            "confidence_source": self.confidence_source,
            "anomaly": self.anomaly,
            "text_included": self.high_confidence,
            "signatures": self.signatures,
            "second_opinion": ({k: self.second_opinion[k] for k in
                                ("engine", "agree") if k in self.second_opinion}
                               if self.second_opinion else None),
        }


def detect_output_anomaly(text: str) -> str:
    """**确定性结构检测**（不依赖置信度）：补位 logprobs 对重复/退化输出的系统性偏高。

    背景（业务实测）：小 VLM 对"看不见尽头的无结构数字长列表"贪婪解码陷入周期吸引子
    ——**复读已生成过的 token 序列**（逐字重复），repetition penalty 只是加长周期照样
    烧满 max_tokens；另一类图片不截断但正文是数字汤，logprobs 高达 0.968（自回归模型
    对重复 conditioning 内容熵天然低）——两类垃圾输出都高置信，置信度判别失效。这里
    用结构信号兜底，命中即 anomaly（进人工、不进正文、结构类不翻案）。**阈值保守**：

    - numeric_soup：≥300 字符且汉字/字母占比 <3%（真实性能表格总有表头/单位/列名）；
    - repetition：尾部 k 行块**逐字**（norm 后）连续重复 ≥20/30 轮，或字符级周期 ≥12
      轮——复读 attractor 是几百行；正常模板列表十几行不误伤。注意**不判结构相似**
      （形状签名）：页码递增列表若为图片原生内容是正确转录，逐字判据天然豁免。

    返回 ANOMALY_* 或 ""（正常）。
    """
    if not text or len(text) < 120:
        return ""
    # ---- 数字汤先判（更精确的语义）：数字流无结构 ----
    if len(text) >= 300:
        alpha_han = sum(1 for c in text if c.isalnum() and not c.isascii())
        alpha_latin = sum(1 for c in text if c.isascii() and c.isalpha())
        if (alpha_han + alpha_latin) / len(text) < 0.03:
            return ANOMALY_NUMERIC_SOUP
    # ---- 行级逐字复读：尾部 k 行块连续重复 ≥N 轮（复读 attractor 是几百行，
    #      正常模板列表十几行；k≥2 需 30 轮放过长性能表的两行交替模式）----
    lines = [norm_text(l) for l in text.splitlines()]
    lines = [l for l in lines if l]
    n = len(lines)
    for k in range(1, 7):
        rounds = 20 if k == 1 else 30
        if n >= k * rounds:
            block = lines[n - k:]
            if all(lines[n - k - i * k: n - i * k] == block for i in range(1, rounds)):
                return ANOMALY_REPETITION
    # ---- 字符级周期（单行内长重复）：尾部周期串 ≥12 轮 ----
    tail = "".join(lines)[-400:]
    for p in range(8, 65):
        if len(tail) >= p * 12:
            unit = tail[-p:]
            if all(tail[-(i + 1) * p: -i * p] == unit for i in range(12)):
                return ANOMALY_REPETITION
    return ""


def build_ocr_artifact(src: "str | Path | bytes", sha256: str, result: OcrResult,
                       provider: str, mode: str, model: str,
                       min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> OcrArtifact:
    """由一次 OCR 调用结果构造产物（含签名提取与引擎指纹）。

    anomaly 取**引擎自报优先**（missing/misplaced 等格式异常语义更精确），为空才跑
    确定性结构检测（repetition/numeric_soup——logprobs 对重复偏高时的兜底，见函数注释）。
    """
    return OcrArtifact(
        sha256=sha256, provider=provider, mode=mode, model=model,
        fingerprint=engine_fingerprint(provider, mode, model),
        text=result.text or "", confidence=result.confidence,
        confidence_source=result.confidence_source,
        anomaly=(result.anomaly or detect_output_anomaly(result.text or "")),
        signatures=extract_judgable_signatures(result.text or ""),
        min_confidence=min_confidence,
    )


def load_ocr_artifact(cache_path, sha256: str, fingerprint: str) -> Optional[OcrArtifact]:
    """读 ocr.json 缓存：**sha256 与引擎指纹都一致**才算命中，否则返回 None（需重算）。

    旧版产物没有 engine_fingerprint → 视为未命中（升级后首次全量重算一次，
    因为提示词/置信度语义已变）。
    """
    try:
        d = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("sha256") != sha256:
        return None
    if fingerprint and d.get("engine_fingerprint") != fingerprint:
        return None
    return OcrArtifact.from_json(d)


def save_ocr_artifact(cache_path, artifact: OcrArtifact, image_ref: str = "") -> None:
    """写 ocr.json（幂等缓存 + 入库判定依据）。"""
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(artifact.to_json(image_ref), ensure_ascii=False, indent=1),
                 encoding="utf-8")


_paddle_ocr = None  # 全局单例（模型加载一次）

# OCR HTTP 超时（秒）：VLM 类 OCR 对大图可能需要数十秒，可用 VLLM_KB_OCR_TIMEOUT 调整
_HTTP_TIMEOUT = int(os.environ.get("VLLM_KB_OCR_TIMEOUT", "60") or 60)


def _get_paddle():
    global _paddle_ocr
    if _paddle_ocr is not None:
        return _paddle_ocr
    try:
        from paddleocr import PaddleOCR
    except ImportError as e:
        raise OcrUnavailable(f"未安装 paddleocr（pip install paddleocr paddlepaddle）：{e}") from e
    try:
        # 2.x 接口；lang=ch 覆盖中英文
        _paddle_ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
    except TypeError:
        # 部分版本不支持 show_log / use_angle_cls
        _paddle_ocr = PaddleOCR(use_angle_cls=True, lang="ch")
    return _paddle_ocr


def _read_image_bytes(src: "str | Path | bytes") -> tuple[bytes, str]:
    """读入图片字节，返回 (bytes, 扩展名提示)。bytes 直通（请求期不落盘）。"""
    if isinstance(src, (bytes, bytearray)):
        return bytes(src), ""
    p = Path(src)
    if not p.exists():
        raise OcrApiError(f"图片不存在：{p}")
    return p.read_bytes(), p.suffix.lstrip(".").lower()


def _post_json(url: str, payload: dict, api_key: str, timeout: int = 0) -> dict:
    """POST JSON 并解析响应；所有失败路径都带定位上下文（URL / 状态码 / body 前缀 / 耗时）。

    非 JSON 响应经 net.parse_json 统一防护（200 空体、网关/限流页等），
    便于服务不可用时给出可读提示与日志。timeout=0 用 _HTTP_TIMEOUT。
    """
    from .net import parse_json

    timeout = timeout or _HTTP_TIMEOUT
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib_request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    t0 = time.time()
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
    except HTTPError as e:  # 须先于 URLError 捕获（HTTPError 是其子类）
        snippet = ""
        try:
            snippet = e.read().decode("utf-8", errors="replace")[:200].replace("\n", " ")
        except Exception:
            pass
        raise OcrApiError(
            f"OCR API 返回 HTTP {e.code}（{url}，耗时 {time.time() - t0:.1f}s）："
            f"{snippet or e.reason}",
            status=e.code,
        ) from e
    except (URLError, OSError) as e:
        raise OcrApiError(
            f"OCR API 不可达（{url}，耗时 {time.time() - t0:.1f}s）：{e}"
            f"（请确认 OCR 服务已启动、ocr_api_base 可达）"
        ) from e
    try:
        return parse_json(body, f"OCR API {url}")
    except RuntimeError as e:
        raise OcrApiError(f"{e}（耗时 {time.time() - t0:.1f}s）") from e


def _ocr_via_custom(src: "str | Path | bytes", api_base: str, api_key: str,
                    model: str, t0: float, timeout: int = 0) -> OcrResult:
    """自研协议：POST {api_base}/ocr。model 可选透传（服务端默认）。"""
    if not api_base:
        raise OcrApiError("ocr_api_base 未配置（OCR API provider 需要服务地址）")
    raw, ext = _read_image_bytes(src)
    b64 = base64.b64encode(raw).decode()
    name = str(src).rsplit("/", 1)[-1].rsplit("\\", 1)[-1] if not isinstance(src, (bytes, bytearray)) else ""
    body: dict = {"image": b64, "filename": name or f"image.{sniff_image_ext(raw, ext or 'png')}"}
    if model:
        body["model"] = model
    data = _post_json(api_base.rstrip("/") + "/ocr", body, api_key, timeout=timeout)
    text = data.get("text") or ""
    try:
        conf: Optional[float] = float(data["confidence"])
    except (KeyError, TypeError, ValueError):
        conf = None
    return OcrResult(text=str(text), confidence=conf, confidence_source="service",
                     anomaly="" if conf is not None else ANOMALY_MISSING,
                     raw_confidence=str(data.get("confidence", "")),
                     provider="api", mode="custom", model=model,
                     elapsed_s=time.time() - t0)


# 已确认不支持 logprobs/top_logprobs 的 api_base（HTTP 400 降级后记忆，进程内）——
# 避免"每张图先发一次注定 400 的请求再重试"的双倍耗时（服务端处理完才拒）。
_NO_LOGPROBS_APIS: set = set()


def _logprobs_confidence(choice) -> tuple[Optional[float], int]:
    """choices[0].logprobs.content[*].logprob → 置信度 = exp(非特殊 token 的 mean logprob)。

    **paddleocr-vl 类 OCR 专用模型不自报置信度**（2026-10 业务实测）——logprobs 是
    唯一的模型侧置信度来源（vllm-ascend 继承 vLLM 的 OpenAI 兼容 logprobs）。
    特殊 token（<|...|> 包裹 / strip 后为空）**不计入**：vLLM 的 logprobs 含特殊
    token，会把均值拉低到无意义。返回 (置信度或 None, 计入 token 数)。
    """
    import math

    try:
        items = (choice.get("logprobs") or {}).get("content") or []
        vals = [float(it["logprob"]) for it in items
                if isinstance(it, dict) and it.get("logprob") is not None
                and str(it.get("token", "")).strip()
                and not _SPECIAL_TOKEN_RE_FULL.match(str(it.get("token", "")))]
    except (AttributeError, TypeError, ValueError):
        return None, 0
    if not vals:
        return None, 0
    return math.exp(sum(vals) / len(vals)), len(vals)


def _ocr_via_openai(src: "str | Path | bytes", api_base: str, api_key: str,
                    model: str, t0: float, timeout: int = 0,
                    max_tokens: int = 4096, temperature: float = 0.0,
                    prompt: str = "OCR") -> OcrResult:
    """OpenAI 兼容接口（vllm-ascend 部署的 paddleocr-vl / DeepSeek-OCR 等）。

    **业务实测（2026-10，paddleocr-vl-1.6）**：
    - **温度必须 0**：vLLM 默认温度 1 直接带崩输出——大量 LOC 布局标签、乱码；
      温度 0 + 极简提示词后输出精度正常；
    - **提示词用模型原生极简指令**（"OCR"）：长提示词（旧版要求自报置信度 + 禁止
      特殊标记）对该类 OCR 专用模型是负担，会触发异常输出；paddleocr-vl 不支持
      自报置信度，提示词里要求它无意义；
    - **置信度主来源 = logprobs**（exp(非特殊 token mean logprob)，source=logprobs）；
      无 logprobs（服务端未支持）时回退解析自报 CONFIDENCE 行（自定义提示词的
      通用 VL 模型场景）；两者皆无 → anomaly=no_confidence（进审核人工核对）；
    - **显式 max_tokens**（默认 4096）+ finish_reason=length → anomaly=truncated；
    - 预处理（x3 放大 / CLAHE）业务实测对模糊小字无提升且引入乱码——**不做**。
    """
    if not api_base:
        raise OcrApiError("ocr_api_base 未配置（OCR API provider 需要服务地址）")
    if not model:
        raise OcrApiError("openai 模式的 OCR 需要 ocr_api_model（如 paddleocr-vl）")
    raw, ext = _read_image_bytes(src)
    mime = _MIME.get(sniff_image_ext(raw, ext or "png"), "image/png")
    b64 = base64.b64encode(raw).decode()
    payload = {
        "model": model,
        "max_tokens": int(max_tokens) if max_tokens else 4096,
        "temperature": float(temperature if temperature is not None and temperature >= 0 else 0.0),
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": prompt or "OCR"},
            ],
        }],
    }
    # 部分服务端不支持 logprobs/top_logprobs（siliconflow paddleocr-vl 2026-10 实测
    # HTTP 400，且**处理完整请求后**才拒——双倍耗时）。400 后记住该 api_base，
    # 同进程后续请求直接不带（业务环境自部署 vLLM 完整支持，不受影响）。
    if api_base not in _NO_LOGPROBS_APIS:
        payload["logprobs"] = True                 # 模型侧置信度唯一来源（模型不自报时）
        payload["top_logprobs"] = 5
    data = None
    retried_5xx = False
    for attempt in ("full", "no-logprobs"):
        try:
            data = _post_json(api_base.rstrip("/") + "/chat/completions", payload, api_key,
                              timeout=timeout)
            break
        except OcrApiError as e:
            # 参数级降级：部分 OpenAI 兼容云（如 siliconflow paddleocr-vl，2026-10 实测）
            # 不支持 top_logprobs → HTTP 400。去掉 logprobs/top_logprobs 重试一次
            # （置信度回退自报/no_confidence 链路）；自部署 vLLM 完整支持，不走此分支。
            if attempt == "full" and e.status == 400 and payload.pop("logprobs", None):
                payload.pop("top_logprobs", None)
                _NO_LOGPROBS_APIS.add(api_base)
                print(f"[ocr] 服务端不支持 logprobs/top_logprobs（HTTP 400），本次与后续"
                      f"请求不再携带（置信度回退自报行或 no_confidence）", flush=True)
                continue
            # 服务端瞬时错误（5xx，免费通道抖动常见）：等 3s 重试一次再放弃
            if e.status is not None and e.status >= 500 and not retried_5xx:
                retried_5xx = True
                print(f"[ocr] OCR 服务端 HTTP {e.status}（瞬时错误），3s 后重试一次", flush=True)
                time.sleep(3)
                data = _post_json(api_base.rstrip("/") + "/chat/completions", payload,
                                  api_key, timeout=timeout)
                break
            raise
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict) or "message" not in choices[0]:
        raise OcrApiError(f"OpenAI 兼容 OCR 响应格式异常: choices 缺 message"
                          f"（{str(data)[:200]}）")
    choice = choices[0]
    content = choice["message"].get("content") or ""
    text, conf, anomaly, raw_conf = parse_self_confidence(str(content))
    source = "model"
    lp_conf, lp_n = _logprobs_confidence(choice)
    if lp_conf is not None:
        # logprobs 优先：自报行缺失不再是异常（paddleocr-vl 本就不自报）
        conf, source, anomaly, raw_conf = lp_conf, "logprobs", "", f"logprobs×{lp_n}"
    elif anomaly == ANOMALY_MISSING:
        anomaly = "no_confidence"    # 无任何置信度来源（服务端未开 logprobs 且无自报）
        print(f"[ocr] 无置信度来源（{model}：响应无 logprobs 且无自报行，"
              f"finish_reason={choice.get('finish_reason')}，响应尾: {str(content)[-120:]!r}）"
              f"——确认 vLLM 部署支持 logprobs 或改用自定义提示词自报", flush=True)
    if choice.get("finish_reason") == "length":
        # 输出被 max_tokens 截断：正文不完整——异常原因**覆盖**（截断更强）
        anomaly = "truncated"
        conf = None
        print(f"[ocr] 输出被 max_tokens 截断（{model}，max_tokens={payload['max_tokens']}，"
              f"响应尾: {str(content)[-120:]!r}）——调大 image 源 ocr_max_tokens", flush=True)
    return OcrResult(text=text, confidence=conf, confidence_source=source, anomaly=anomaly,
                     raw_confidence=raw_conf, provider="api", mode="openai", model=model,
                     elapsed_s=time.time() - t0)


def _ocr_via_paddle(src: "str | Path | bytes", t0: float) -> OcrResult:
    """本地 PaddleOCR（仅导入期使用；服务端请求期不执行本地 OCR）。

    **一律 bytes → 内存解码 → ndarray 喂引擎**（2026-10 业务实测：cv2.imread 不支持
    非 ASCII 路径，中文部署目录下 paddle 报"路径不存在"类错误；ndarray 输入彻底绕开
    文件路径，bytes/路径两种输入统一走内存）。paddleocr 2.x/3.x 调用签名差异做容错
    （3.x 的 ocr() 无 cls 参数）。
    """
    ocr = _get_paddle()
    raw, ext = _read_image_bytes(src)
    try:
        import cv2
        import numpy as np
    except ImportError as e:
        raise OcrUnavailable(
            f"paddle 引擎缺少 cv2/numpy（paddlepaddle 自带，请检查安装完整性）：{e}") from e
    arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise OcrApiError(f"图片解码失败（非图像或损坏）: {ext or '<bytes>'}")
    try:
        result = ocr.ocr(arr, cls=True)
    except TypeError:
        result = ocr.ocr(arr)   # 3.x：无 cls 参数
    lines: list[str] = []
    confs: list[float] = []
    # 2.x 返回 [[ [box, (text, conf)], ... ], ...]；3.x 可能不同——兼容解析
    for page in result or []:
        for item in page or []:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                payload = item[1]
                if isinstance(payload, (list, tuple)) and len(payload) >= 2:
                    text, conf = payload[0], float(payload[1])
                    if text:
                        lines.append(str(text))
                        confs.append(conf)
    conf_avg = (sum(confs) / len(confs)) if confs else None
    return OcrResult(text="\n".join(lines), confidence=conf_avg, confidence_source="engine",
                     anomaly="" if conf_avg is not None else ANOMALY_MISSING,
                     provider="paddle", mode="", model="", elapsed_s=time.time() - t0)


def ocr_image_detail(src: "str | Path | bytes", provider: str = "none",
                     api_base: str = "", api_key: str = "", model: str = "",
                     mode: str = "custom", timeout: int = 0,
                     max_tokens: int = 4096, temperature: float = 0.0,
                     prompt: str = "OCR") -> OcrResult:
    """对单张图片做 OCR，返回完整结果（含置信度来源与自报异常标记）。

    src 可以是图片路径，也可以是**原始字节**（请求期端点用，避免落盘）。
    provider: api（HTTP 服务，需 api_base；mode=custom 自研协议 / openai OpenAI 兼容，
    model 在 openai 模式必填）| paddle（本地）| none（占位）。
    timeout: HTTP 超时秒数（0 = VLLM_KB_OCR_TIMEOUT env，默认 60）——config
    `ocr_timeout` / env 两级配置，业务实测 paddle 服务端 100+ toks 仍有大图超 60s。
    max_tokens/temperature/prompt: openai 模式生成参数（image 源 `ocr_max_tokens` /
    `ocr_temperature` / `ocr_api_prompt`）——温度默认 0、提示词默认极简 "OCR"，
    logprobs 取置信度（paddleocr-vl 不自报，2026-10 业务实测）。
    引擎不可用抛 OcrUnavailable / OcrApiError，调用方决定询问或跳过。
    """
    provider = (provider or "none").lower()
    t0 = time.time()
    if provider == "none":
        return OcrResult(provider="none", mode=mode, model=model, elapsed_s=0.0)
    if provider == "api":
        mode = (mode or "custom").lower()
        if mode == "openai":
            return _ocr_via_openai(src, api_base, api_key, model, t0, timeout=timeout,
                                   max_tokens=max_tokens, temperature=temperature,
                                   prompt=prompt)
        return _ocr_via_custom(src, api_base, api_key, model, t0, timeout=timeout)
    if provider == "paddle":
        return _ocr_via_paddle(src, t0)
    raise OcrUnavailable(f"未知 OCR provider: {provider}（支持 api | paddle | none）")


def ocr_image(src: "str | Path | bytes", provider: str = "none",
              api_base: str = "", api_key: str = "", model: str = "",
              mode: str = "custom", timeout: int = 0,
              max_tokens: int = 4096, temperature: float = 0.0,
              prompt: str = "OCR") -> tuple[str, float]:
    """对单张图片做 OCR，返回 (识别文本, 平均置信度)。

    兼容旧签名：置信度缺失（自报异常 / 引擎无输出）统一回退为 0.0（低置信语义，
    调用方据此不把结果当作可信文本入库）。需要区分"异常"与"低置信"时用
    ocr_image_detail。
    """
    r = ocr_image_detail(src, provider, api_base=api_base, api_key=api_key,
                         model=model, mode=mode, timeout=timeout, max_tokens=max_tokens,
                         temperature=temperature, prompt=prompt)
    return r.text, (r.confidence if r.confidence is not None else 0.0)
