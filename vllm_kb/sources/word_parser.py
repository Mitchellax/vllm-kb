"""Word（.docx）解析辅助：OOXML 遍历/标题识别/图片提取/超链接（纯函数，无来源类）。"""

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

# 本模块即 Word 解析辅助的定义处（_W/_R/_WORD_* 常量与 _word_* 函数见下方）。


# ---------------- Word（.docx）解析辅助 ----------------

# WordprocessingML 主命名空间：直接比 URI 而不是每次调 qn()（这些比较在逐段落热路径上）
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
# "透明"容器：本身不产出文字，但里面的 run 是正文（内容控件/修订插入/智能标记）
_WORD_TRANSPARENT = frozenset({_W + "ins", _W + "smartTag", _W + "sdt", _W + "sdtContent"})
# OLE2/CFB 容器魔数：**旧版 .doc 与加密/受 IRM 保护的 docx 是同一个格式**，靠它区分
_CFB_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
# 绝对路径（盘符 + UNC）：仅用于日志脱敏
_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\)[^\s'\"]+")

# 标题样式名：英文 "Heading 1" / 中文 "标题 1" / 繁体 "標題 1"；style_id 通常恒为 "Heading1"
_WORD_HEADING_RE = re.compile(r"^(?:heading|标题|標題)\s*([1-6])$", re.IGNORECASE)
# 表驱动兜底：这些样式名里没有"数字"可正则提取，且各语言界面写法不同
_WORD_HEADING_NAMES = {
    "title": 1, "标题": 1, "標題": 1,
    "subtitle": 2, "副标题": 2, "副標題": 2,
}


def _word_hyperlink_url(par, rid: str) -> str:
    """超链接 rId → 目标 URL；**只认 http/https**。

    内部书签（`w:anchor`）没有 URL；`file://` / UNC（`\\\\server\\share`）等目标是**内部路径**，
    正是"正文不含服务器路径"要挡的东西，一律返回空（只留链接文字）。
    """
    if not rid:
        return ""
    try:
        rel = par.part.rels.get(rid)
    except Exception:
        return ""
    if rel is None or not getattr(rel, "is_external", False):
        return ""
    target = str(getattr(rel, "target_ref", "") or "")
    return target if target.startswith(("http://", "https://")) else ""


def _word_inline_text(el, par, *, link: bool = True) -> str:
    """元素内联文字：run 取文字，超链接渲染成 `[text](url)`，透明容器递归。

    `Paragraph.text` 会把 `w:hyperlink` 里的文字并进来但**丢掉链接地址**——业务文档里
    「见 XX 手册」这类链接是重要线索，丢了就只剩一个裸标题。
    只下潜到透明容器，**不进 `w:drawing`/`w:pict`**——文本框文字仍不提取（见类文档边界）。
    """
    from docx.text.run import Run

    out: list[str] = []
    for child in el.iterchildren():
        if not isinstance(child.tag, str):     # 注释/PI
            continue
        tag = child.tag
        if tag == _W + "r":
            out.append(Run(child, par).text)
        elif tag == _W + "hyperlink":
            text = _word_inline_text(child, par, link=False)
            url = _word_hyperlink_url(par, child.get(_R + "id")) if link else ""
            out.append(f"[{text}]({url})" if (link and url and text) else text)
        elif tag in _WORD_TRANSPARENT:
            out.append(_word_inline_text(child, par, link=link))
    return "".join(out)


def _word_paragraph_text(par) -> str:
    """段落文字（含超链接 URL）：`[text](url)` / 内部书签只留文字。"""
    return _word_inline_text(par._p, par)


def _word_outline_level(par) -> int:
    """`w:outlineLvl` → 标题层级（0-5 → 1-6；其余 → 0）。

    **自定义/本地化标题样式的兜底**：样式名可以任意（"我的章节"），但大纲级别存在
    `w:outlineLvl`（0 基）里——Word 的导航窗格与自动目录就是靠它。先看段落直接格式，
    再看样式定义（内置 Heading N 的级别写在样式里，段落元素上没有）。
    """
    holders = (getattr(par, "_p", None),
               getattr(getattr(par, "style", None), "element", None))
    for holder in holders:
        pPr = getattr(holder, "pPr", None) if holder is not None else None
        lvl = getattr(getattr(pPr, "outlineLvl", None), "val", None) if pPr is not None else None
        if lvl is None:
            continue
        try:
            n = int(lvl)
        except (TypeError, ValueError):
            continue
        return n + 1 if 0 <= n <= 5 else 0
    return 0


def _word_heading_level(par) -> int:
    """段落标题层级：Heading 1-6 / "标题 1" → 1-6；Title/Subtitle → 1/2；非标题 → 0。

    三重信号（依次退化）：① 样式名/style_id 里的 `heading|标题|標題` + 数字（最精确）；
    ② 名字表（Title/Subtitle 这类没有数字的）；③ `w:outlineLvl`（覆盖用户自定义的
    标题样式名，如"我的章节"）。
    """
    st = getattr(par, "style", None)
    name = (getattr(st, "name", "") or "").strip()
    sid = (getattr(st, "style_id", "") or "").replace(" ", "").strip()
    for cand in (name, sid):
        m = _WORD_HEADING_RE.match(cand)
        if m:
            return int(m.group(1))
    lvl = _WORD_HEADING_NAMES.get(name.lower())
    if lvl:
        return lvl
    return _word_outline_level(par)


def _redact_paths(text: str) -> str:
    """日志里不出现服务器绝对路径。

    异常文本常常自带绝对路径（`Package not found at 'C:\\...\\加密案例.docx'`），而日志会被
    贴进工单/群里——与"正文不含服务器路径"同一条约束。文件名本身保留（其余日志也这么打）。
    """
    return _PATH_RE.sub("<路径>", text)


def _word_bad_file_reason(p: Path) -> str:
    """打不开的 Word 文件的**可操作**原因（只说"解析失败"用户不知道下一步做什么）。"""
    try:
        with p.open("rb") as f:
            head = f.read(8)
    except OSError:
        return "文件无法读取（可能被占用/权限不足）"
    if head.startswith(_CFB_MAGIC):
        return ("这是 OLE2/CFB 容器——**旧版 .doc 或加密/受保护的 docx**（同一格式，无法区分）；"
                "请在 Word 里另存为未加密的 .docx")
    if not head.startswith(b"PK"):
        return "不是 OOXML 包（.docx 本质是 zip）；请确认文件类型"
    return "OOXML 结构损坏或缺少必要部件（zip 可打开但 Word 部件不全）"


def _word_list_prefix(par) -> str:
    """列表项前缀：无序 → `- `；有序 → `1. `（Markdown 自动编号）；非列表 → ``。

    列表可能来自直接编号格式（`pPr/numPr`）或样式名（List Bullet / List Number），两者都看
    （Word 里用样式而非直接格式建的列表很常见，只看 numPr 会漏）。
    """
    name = (getattr(getattr(par, "style", None), "name", "") or "").strip().lower()
    pPr = getattr(getattr(par, "_p", None), "pPr", None)
    if not name.startswith("list") and (pPr is None or pPr.numPr is None):
        return ""
    if "number" in name or "编号" in name or "数字" in name:
        return "1. "
    return "- "


def _iter_docx_blocks(document):
    """按**文档顺序**产出 Paragraph / Table。

    python-docx 的 `.paragraphs` 与 `.tables` 是两个互不相干的列表，各自都不保留混排顺序——
    直接用会把表格全挪到正文末尾，章节归属也就错了（表格落在错误的 section 下）。
    块级内容控件（`w:sdt`，模板/目录常用）会包住整段甚至整表，也要下潜，否则内容整块丢失。
    """
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    def _walk(parent):
        for child in parent.iterchildren():
            if child.tag == qn("w:p"):
                yield Paragraph(child, document)
            elif child.tag == qn("w:tbl"):
                yield Table(child, document)
            elif child.tag == qn("w:sdt"):
                content = child.find(qn("w:sdtContent"))
                if content is not None:
                    yield from _walk(content)

    yield from _walk(document.element.body)


# ---------------- Word 内嵌图片（OOXML 包内 media part） ----------------

# VML 命名空间：旧版/兼容模式粘贴的图片走 `v:imagedata`。python-docx 的 nsmap **不含 v**，
# 不能经 qn() 取，这里显式写 URI。
_VML_IMAGEDATA = "{urn:schemas-microsoft-com:vml}imagedata"
# 标记兼容分支：Word 给部分图形/文本框写 `mc:AlternateContent`（Choice=DrawingML +
# Fallback=VML），**两支引用同一个 rId**。全遍历会把一张图数成两张（重复占位 + 重复资产），
# 按 OOXML 惯例只认 Choice、丢掉 Fallback 子树。
_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
# 送 OCR 的栅格格式：emf/wmf/svg 是矢量、tiff 多页支持参差，OCR 引擎不收（白花一次调用）
_OCR_IMAGE_EXTS = frozenset({"png", "jpg", "jpeg", "gif", "webp", "bmp"})
# content_type → 后缀（partname 后缀缺失/异常时的兜底）
_CT_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/gif": "gif",
           "image/webp": "webp", "image/bmp": "bmp", "image/x-ms-bmp": "bmp",
           "image/tiff": "tiff", "image/x-emf": "emf", "image/emf": "emf",
           "image/x-wmf": "wmf", "image/wmf": "wmf", "image/svg+xml": "svg"}


def _word_walk(el):
    """按文档顺序深度优先遍历子元素，跳过 `mc:Fallback` 分支与注释/PI。"""
    for child in el:
        if not isinstance(child.tag, str):
            continue
        if child.tag == _MC_FALLBACK:
            continue
        yield child
        yield from _word_walk(child)


def _word_image_ext(part) -> str:
    """图片 part 的后缀（小写，jpeg→jpg）：优先 partname 后缀，其次 content_type。

    注意 python-docx 的 `ImagePart` **没有** `.ext` 属性（实测），只能从 partname/content_type 推。
    """
    ext = Path(str(getattr(part, "partname", "") or "")).suffix.lstrip(".").lower()
    if ext:
        return "jpg" if ext == "jpeg" else ext
    return _CT_EXT.get(str(getattr(part, "content_type", "") or "").lower(), "png")


def _word_images_in(el) -> list[tuple[str, str]]:
    """元素内的图片引用（按 XML 文档顺序）→ `[(rId, alt)]`；段落与表格共用。

    两种承载方式都扫：DrawingML（`a:blip/@r:embed`，现代 Word）与 VML（`v:imagedata/@r:id`，
    兼容模式/旧版粘贴）。一个块里多张图时先后关系是准的。
    `r:link` 是**外链**图片（内容不在包里）——照样产占位（用户看得见图），但取不到字节、
    也不该把目标路径记进库，所以只取 rId 不记链接。
    alt 取 `wp:docPr/@descr`（`wp:docPr` 位于 `a:blip` 之前，先记后用）。
    """
    from docx.oxml.ns import qn

    out: list[tuple[str, str]] = []
    alt = ""
    for node in _word_walk(el):
        tag = node.tag
        if tag == qn("wp:docPr"):
            alt = str(node.get("descr") or "").strip()
        elif tag == qn("a:blip"):
            rid = node.get(qn("r:embed")) or node.get(qn("r:link"))
            if rid:
                out.append((rid, alt))
        elif tag == _VML_IMAGEDATA:
            rid = node.get(qn("r:id"))
            if rid:
                out.append((rid, alt))
    return out


def _word_alt_text(alt: str) -> str:
    """alt 规范化：压掉换行/连续空白并限长——alt 是文档内容（随正文进 FTS），畸形值能到几 KB。"""
    return " ".join(str(alt or "").split())[:120]


def _word_img_placeholder(alt: str) -> str:
    """图片**不透明占位符**（与 markdown 同构）：有 alt → `[图片:alt]`，否则 `[图片]`。"""
    a = _word_alt_text(alt)
    return f"[图片:{a}]" if a else "[图片]"


def _word_image_entry(document, rid: str, alt: str, *, in_body: bool) -> dict:
    """图片清单条目：读包内字节算 sha256（**内容寻址**），取不到内容则 `sha256=""`。

    sha256 为空 = 外链图（`r:link`）或损坏引用——内容不在包里，只留占位、不登记资产。
    条目按**出现次数**记（同图在正文出现两次就是两条），顺序即正文占位符顺序。
    """
    part = document.part.related_parts.get(rid)
    blob = getattr(part, "blob", None) if part is not None else None
    if not isinstance(blob, (bytes, bytearray)):
        return {"rid": rid, "sha256": "", "ext": "", "alt": _word_alt_text(alt),
                "in_body": in_body}
    return {"rid": rid, "sha256": hashlib.sha256(bytes(blob)).hexdigest(),
            "ext": _word_image_ext(part), "alt": _word_alt_text(alt), "in_body": in_body}
