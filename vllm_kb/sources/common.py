"""来源适配层共享件：资产缓存/复制、发现装配、标题策略、提取 schema 版本位。"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from ..config import PROJECT_ROOT, SourceCfg
from ..doc_kinds import BY_SOURCE, DocKind
from .. import html_convert
from ..html_convert import table_to_markdown as _table_to_markdown
from ..models import KbDocument
from ..source_files import DiscoverSpec, Discovery, discover
from ..tagging import (
    TagEntry,
    TagRegistry,
    extract_tags,
    headings_from_markdown,
    headings_from_pdf,
    tier_for,
)

if TYPE_CHECKING:  # 仅类型标注用，避免循环导入
    from ..config import AppConfig

# 本模块即共享件的定义处（_BASE64_IMG_RE/_IMG_EXT/_DECORATIVE_MAX_DIM 见下方常量区；
# _PDF_EXTRACT_SCHEMA/_WORD_EXTRACT_SCHEMA 见提取缓存版本位）。


# Markdown 图片引用解析（形态支持 + 代码感知 + 兜底占位）见 md_images.py；
# 这里只保留资产落盘需要的常量
_BASE64_IMG_RE = re.compile(r"data:image/(png|jpe?g|webp|gif);base64,([A-Za-z0-9+/=]+)", re.I)
_IMG_EXT = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "webp": "webp", "gif": "gif"}

_DECORATIVE_MAX_DIM = 2   # 图片最长边 ≤2px 视为装饰（1x1 埋点 gif/logo），不进正文/资产


def _image_dimensions(data: bytes) -> Optional[tuple[int, int]]:
    """从字节流解析图片像素尺寸（PNG/GIF/JPEG，零依赖）；无法识别返回 None（不过滤）。

    html_convert 已按显式 width/height 属性过滤一层；这里按**文件内容**兜底——
    无属性或 CSS 缩放的 1x1 装饰图也拦得住。webp 不解析（浏览器另存页装饰图
    几乎都是 gif/png），宁可漏放不误杀。
    """
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
            return (int.from_bytes(data[16:20], "big"),
                    int.from_bytes(data[20:24], "big"))
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return (int.from_bytes(data[6:8], "little"),
                    int.from_bytes(data[8:10], "little"))
        if data[:2] == b"\xff\xd8":  # JPEG：扫 SOF 段取宽高
            i = 2
            n = len(data)
            while i + 9 < n:
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    return (int.from_bytes(data[i + 7:i + 9], "big"),
                            int.from_bytes(data[i + 5:i + 7], "big"))
                i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    except (IndexError, ValueError):
        pass
    return None


def _is_decorative_image(data: bytes) -> bool:
    dims = _image_dimensions(data)
    return bool(dims) and max(dims) <= _DECORATIVE_MAX_DIM


def _sha256(p: Path) -> str:
    """文件 sha256——带 **size+mtime_ns 快速通道缓存**（判重提速）。

    判重链路每次构建每篇都要全文件哈希：pdf/word/html 的 extract 缓存键（asset_id=
    sha 前缀）必须先算 sha 才能查缓存；md 资产化落盘校验、image 源逐图判重同理——
    大 pdf 场景（几十 MB × 几千篇）是构建主瓶颈。size+mtime_ns 未变 → 直接复用
    上次哈希（git racily-clean 同款思路；"同秒修改同大小"的理论窗口在导入即冻结的
    业务文档场景可忽略）。缓存持久化 data/parsed/.file_sha.json（跨构建复用；
    损坏忽略重建；上限 5 万条，超出裁掉最早写入的 10%）。构建结束 save_sha_cache()。
    """
    global _SHA_CACHE, _SHA_CACHE_LOADED
    try:
        st = p.stat()
    except OSError:
        pass  # 文件不存在等 → 让下面 open 抛自然异常
    else:
        if not _SHA_CACHE_LOADED:
            _SHA_CACHE_LOADED = True
            _SHA_CACHE = _load_sha_cache()
        hit = _SHA_CACHE.get(f"{p}|{st.st_size}|{st.st_mtime_ns}")
        if hit is not None:
            return hit
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    if _SHA_CACHE_LOADED:
        if len(_SHA_CACHE) >= _SHA_CACHE_MAX:
            for k in list(_SHA_CACHE)[: _SHA_CACHE_MAX // 10]:
                _SHA_CACHE.pop(k, None)     # dict 保序 = 最早写入先裁
        _SHA_CACHE[f"{p}|{st.st_size}|{st.st_mtime_ns}"] = sha
    return sha


_SHA_CACHE: dict[str, str] = {}
_SHA_CACHE_LOADED = False
_SHA_CACHE_MAX = 50_000


def _sha_cache_file() -> Path:
    from ..config import PROJECT_ROOT

    return PROJECT_ROOT / "data" / "parsed" / ".file_sha.json"


def _load_sha_cache() -> dict[str, str]:
    try:
        data = json.loads(_sha_cache_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_sha_cache() -> None:
    """构建结束统一回写文件哈希缓存（幂等；写盘失败只告警不影响构建产物）。"""
    if not _SHA_CACHE:
        return
    try:
        fp = _sha_cache_file()
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(_SHA_CACHE, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        print(f"[sources] 文件哈希缓存写盘失败（不影响构建）：{e}")


def _asset_entry(rel: str, sha: str, stype: str, path: Path) -> tuple:
    """asset_registry 注册条目 `(rel_path, sha256, source_type, size)`；size 取不到则 0。"""
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    return (rel, sha, stype, size)


# stem 无意义形态：纯数字 / 纯十六进制（hash、uuid 片段）/ 纯符号——爬虫批量下载件常见
_JUNK_STEM_RE = re.compile(r"^(?:[0-9a-fA-F\-_]+|[0-9]+|\W+)$")
# 泛化页名（page.html 统一文件名布局等）：stem 无信息量，标题回退解析器提取值
_GENERIC_STEM_RE = re.compile(r"^(?:page|index|default|article|view|detail|main|home)$",
                              re.IGNORECASE)
# 审计元数据日期门（x-created → docs.created_at）：ISO 日期前缀才透传，脏值不进时序列
_X_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _stem_title(stem: str, extracted: str) -> str:
    """文档标题策略（2026 定版）：**原始文件名 stem 优先**。

    文件型来源的文件名由工程师/官方下载命名（含产品/版本线/手册名/期号），
    信息量高于解析提取的标题——如华为手册 PDF 封面/元数据只有产品名
    （"Atlas A3 中心推理和训练硬件"），多篇手册互相重名；而文件名
    "… 26.1.x npu-smi 命令参考 02" 天然消歧。source_id 本就用 stem 构造，
    标题与 sid 一致后 UI/图/skill 展示统一。

    stem 为无意义名（纯数字 / 纯十六进制 hash / 纯符号 / 过短）或**泛化页名**
    （page/index/default/…——审计来源统一 page.html 布局，stem 全相同）时回退
    解析器提取的标题（如爬虫件的 html <title>），两者皆空再回退 stem。
    """
    s = (stem or "").strip()
    e = (extracted or "").strip()
    if (s and len(s) >= 4 and not _JUNK_STEM_RE.fullmatch(s)
            and not _GENERIC_STEM_RE.fullmatch(s)):
        return s
    return e or s


def _discover_for(src: "BaseSource", kind: DocKind, import_path: Path) -> Discovery:
    """按**文档种类声明**做文件发现——文件型来源的唯一入口。

    这里只做"声明 → 输入"的装配；发现逻辑本身在 `source_files.discover`
    （与格式/来源无关，不 import 解析库、不知道 source_type 字符串）。
    """
    return discover(DiscoverSpec(
        patterns=kind.patterns,
        import_path=import_path,
        assets_dir=src.resolve(f"data/assets/{kind.asset_sub}"),
        sid_prefix=kind.sid_prefix,
        label=kind.label,
        log_prefix=f"[sources:{src.id}]",
        fallback_note=src.FALLBACK_NOTE,
    ))


def _copy_asset(src: Path, assets_dir: Path, sub: str,
                sha: Optional[str] = None) -> tuple[str, str, bool]:
    """复制资产到 assets/{sub}/（不可变层）。同名同 sha 幂等跳过；同名异 sha 加 sha 前缀。
    返回 (assets 相对路径, sha256, 是否新增复制)。`sha` 已知时传入可省一次整文件读取。"""
    target_dir = assets_dir / sub
    target_dir.mkdir(parents=True, exist_ok=True)
    sha = sha or _sha256(src)
    target = target_dir / src.name
    if target.exists() and _sha256(target) == sha:
        return f"assets/{sub}/{target.name}", sha, False
    if target.exists():
        # 同名但内容不同：加 sha 前缀避免覆盖
        target = target_dir / f"{src.stem}.{sha[:12]}{src.suffix}"
    shutil.copy2(src, target)
    return f"assets/{sub}/{target.name}", sha, True


# 解析中间产物（`parsed/*/<asset_id>.extract.json`）的 schema 位：**每次改提取逻辑都要 +1**。
# 只校验 sha256 是不够的——提取逻辑升级后旧缓存的 sha256 仍然匹配，会**静默沿用旧解析结果**
# （Word 加内嵌图片时踩过：图片永远不生效且不报错）。改这个常量即让旧缓存整体失效并重解析。
_PDF_EXTRACT_SCHEMA = 1
_WORD_EXTRACT_SCHEMA = 2      # 1=纯文本/表格；2=+内嵌图片清单（占位 + 资产）
