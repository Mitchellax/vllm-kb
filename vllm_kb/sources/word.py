"""Word 文档来源（标题样式→章节、表格→JSON、内嵌图片→资产+OCR）。"""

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

from .file_base import FileSource
from .common import (
    _BASE64_IMG_RE, _DECORATIVE_MAX_DIM, _IMG_EXT, _PDF_EXTRACT_SCHEMA,
    _WORD_EXTRACT_SCHEMA, _asset_entry, _copy_asset, _discover_for,
    _image_dimensions, _is_decorative_image, _load_sha_cache,
    _sha256, _sha_cache_file, _stem_title, save_sha_cache,
)

from .word_parser import (
    _CFB_MAGIC, _OCR_IMAGE_EXTS, _PATH_RE, _WORD_HEADING_NAMES, _WORD_HEADING_RE,
    _WORD_TRANSPARENT, _iter_docx_blocks, _redact_paths, _word_alt_text,
    _word_bad_file_reason, _word_heading_level, _word_image_entry,
    _word_image_ext, _word_images_in, _word_img_placeholder, _word_inline_text,
    _word_list_prefix, _word_outline_level, _word_paragraph_text, _word_walk,
)


class WordSource(FileSource):
    """Word 文档来源（案例 / 故障复盘 / 操作记录，`.docx` / `.docm`）。

    配置示例：
        {"id": "cases", "type": "word", "path": "data/imports/word", "enabled": true}

    - pull()：扫描配置 path（文件或目录）下 `*.docx`/`*.docm`，复制到 `data/assets/word/`
      （不可变层，sha256）；
    - canonicalize()：python-docx 按**文档顺序**单遍解析 → Markdown 全文：
      * 标题样式（Heading 1-6 / 中文"标题 1" / Title）→ `#`~`######`。这是相对 PDF 的实质增益：
        分块直接复用 `_split_markdown_sections`，chunk 带 `section`（命中正文能看到所属章节）；
      * 列表样式（List Bullet / List Number，或直接编号格式）→ `- ` / `1. `，避免条目粘成一段
        （粘成一段会让 FTS 命中粒度变差）；
      * 表格 → Markdown 表格拼入正文（表内错误码/命令可被 FTS 检索），另存
        `data/parsed/word/{asset_id}.tables.json` 供结构化消费（图/查询）；
      * 内嵌图片 → **不透明占位符** `[图片]`/`[图片:alt]` 按文档顺序插入正文，图片本身落
        `data/assets/images/img_{sha256[:16]}.{ext}`（内容寻址，跨文档去重）并注册 asset_registry；
        正文出现过的图片走 OCR（`ocr.json` 幂等缓存），高置信文本注入占位符之后参与检索，
        低置信/自报异常只留签名线索并进审核队列（与 markdown 图片同一套通路）；
    - 解析中间产物按 asset_id（内容寻址）缓存到 `parsed/word/{asset_id}.extract.json`，与 PDF 同构：
      耗时提取复用缓存，标签/元数据/OCR 注入每轮重算（升级提取规则或调 OCR 阈值**无需清缓存**；
      缓存带 schema 位，提取逻辑升级会自动失效旧缓存）；
    - verification=unverified（与 markdown/excel **统一路径**：人工文档先入库，审核工作台补标）；
    - 与 markdown 同构：**优先读导入目录**（保留目录树 → 同名不同目录可消歧、编辑源文件不会
      因资产层累积副本而变成多篇），导入目录扫不到时回退资产层扁平副本并按版本族收敛。

    **本版边界**（因此正文不含任何路径）：
    - 页眉/页脚/脚注/尾注是**独立部件**（`/word/header1.xml` 等），不在正文遍历范围内 →
      其文字与图片都不提取；
    - 文本框：其**图片**在正文 XML 内（`w:txbxContent`）会被遍历到并产占位，但其**文字**
      不在 `Paragraph.text` 里（python-docx 只取直接 run）→ 文字不提取（两者不对称，已知）；
    - 表格内图片的占位符统一排在表格之后（塞进单元格会破 Markdown 表格）；
    - 嵌套表格只取外层单元格文本；合并单元格重复文本；
    - 矢量/多页图片（emf/wmf/svg/tiff）注册资产但不送 OCR（引擎不收，白花一次调用）；
    - `.doc`（旧二进制格式）与加密 docx 不支持 → 明确跳过并提示另存为 `.docx`。
    """

    type = "word"
    kind = BY_SOURCE["word"]
    pull_noun = "word"
    parsed_subdir = "word"
    # 本来源**不支持**、但用户很可能放进来的格式：只用于给出指向性提示
    _LEGACY_SUFFIXES = ("*.doc", "*.rtf", "*.wps", "*.odt", "*.pages", "*.pdf")

    def _empty_hint(self) -> str:
        """目录里只有本来源不支持的格式时给出**指向性**提示。

        否则只报"无 word 文件"，用户不知道该改什么（最常见就是丢了一堆 .doc 进来）。
        """
        if not self.import_dir.is_dir():
            return ""
        found: list[str] = []
        for pat in self._LEGACY_SUFFIXES:
            found.extend(sorted(p.name for p in self.import_dir.rglob(pat)))
        if not found:
            return ""
        shown = ", ".join(found[:5]) + (" …" if len(found) > 5 else "")
        return (f"；另检测到 {len(found)} 个**非 OOXML** 文件（{shown}）——本来源只认 "
                f".docx/.docm，旧版 .doc / RTF / WPS / ODT 请先在 Word 里另存为 .docx"
                f"（.pdf 请改用 pdf 来源）")

    # ---------- 解析（可重跑：优先读导入目录） ----------

    def canonicalize(self) -> list[KbDocument]:
        """解析 Word → KbDocument（每篇一个，body=Markdown 全文，标题层级保留为 `#`）。

        **后置脱敏**：body 以**原文入库**（原文检索）；仅按 config.sanitize 扫描会被脱敏的
        IP/路径落盘 sanitize_log.json 供维护白名单（出口脱敏由 serve_api 返回时统一做）。
        """
        try:
            import docx  # noqa: F401  （仅探测可用性，实际解析在 _extract_docx）
        except ImportError as e:
            print(f"[sources:{self.id}] 未安装 python-docx：pip install python-docx（{e}）")
            return []
        from ..sanitize import collect_sanitize_hits

        docs: list[KbDocument] = []
        registry = TagRegistry.load(self.app_cfg) if self.app_cfg else TagRegistry()
        sanitize_on, keep_paths, keep_ips = self.sanitize_params()
        collector: dict = {}  # 会被脱敏的原始 IP/路径（落盘维护，不进库）
        # 发现 + 回退告警 + 同名消歧告警统一由 source_files.discover 负责
        found = _discover_for(self, self.kind, self.import_dir)
        files = found.files
        if not files:
            # 提示只在 canonicalize 打一次（pull 也会打"无 Word 文件"，两处都带上就重复了）
            print(f"[sources:{self.id}] 导入路径无 Word 文件: {self.import_dir}"
                  f"{self._empty_hint()}", flush=True)
            return docs
        parsed_dir = self._parsed_dir()
        parsed_dir.mkdir(parents=True, exist_ok=True)
        total = len(files)
        start_ts = time.time()
        img_assets: list[tuple] = []   # 内嵌图片资产（末尾与 word 原件同批注册）
        doc_assets: list[tuple] = []   # word 原件资产（§1.6：canonicalize 也落资产层）
        print(f"[sources:{self.id}] 解析 {total} 个 Word …", flush=True)
        for i, f in enumerate(files, 1):
            p, from_imports, stem = f.path, f.from_imports, f.stem
            t0 = time.time()
            try:
                parsed, cached = self._parse_docx(p, parsed_dir)
            except Exception as e:
                print(f"[sources:{self.id}] [{i}/{total}] 解析失败 {p.name}: {e}（跳过）", flush=True)
                continue
            if parsed is None:
                continue
            sha = _sha256(p)
            doc_assets.append(self._materialize_doc_asset(p, sha))
            evidence, injects, registered = self._materialize_images(p, parsed)
            img_assets.extend(registered)
            doc = self._doc_from_extract(
                p, sha, sha[:16], parsed, registry,
                sid=f.sid(self.kind.sid_prefix, self.import_dir, self._assets_dir()),
                stem=stem, evidence=evidence, injects=injects)
            if sanitize_on:
                ips, paths = collect_sanitize_hits(doc.body, keep_paths, keep_ips)
                if ips:
                    collector.setdefault("ips", set()).update(ips)
                if paths:
                    collector.setdefault("paths", set()).update(paths)
            docs.append(doc)
            cache_tag = "，缓存命中" if cached else ""
            n_img = int(doc.extra.get("quality", {}).get("images", 0))
            print(f"[sources:{self.id}] [{i}/{total}] 解析完成 {p.name}"
                  f"（{parsed.get('paragraphs', '?')} 段 / {parsed.get('tables', 0)} 表"
                  f" / {n_img} 图，{time.time() - t0:.1f}s{cache_tag}）", flush=True)
        print(f"[sources:{self.id}] 解析完成：成功 {len(docs)}/{total}（耗时 "
              f"{time.time() - start_ts:.0f}s）", flush=True)
        # 内嵌图片与 word 原件资产注册（审核侧经 asset_id 反查路径/预览）
        self._register_asset_mappings(doc_assets + img_assets)
        self.save_sanitize_log(collector)
        return docs

    def _parse_docx(self, p: Path, parsed_dir: Path):
        """解析单篇 Word，返回 (parsed | None, 是否缓存命中)。

        **缓存优先**：`parsed/word/<asset_id>.extract.json`（asset_id = sha256 前缀，内容寻址）——
        文件未变时直接复用提取结果，仅重跑确定性提取（标签/元数据，毫秒级）；
        删除 `parsed/word/` 目录即强制全量重解析。
        """
        sha = _sha256(p)
        asset_id = sha[:16]
        ocr_fp = self._ocr_fingerprint()
        cache = parsed_dir / f"{asset_id}.extract.json"
        if cache.exists():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
                # schema 位必须校验：`_extract_docx` 升级后旧缓存的 sha256 仍然匹配，
                # 不校验就会**静默无图**（比报错难查得多）
                # ocr_fp 同理（2026-10）：OCR 引擎/提示词升级后内嵌图必须重跑
                if (data.get("sha256") == sha
                        and data.get("schema") == _WORD_EXTRACT_SCHEMA
                        and data.get("ocr_fp") == ocr_fp):
                    return data, True
            except (OSError, ValueError):
                pass  # 缓存损坏 → 重新解析
        parsed = self._extract_docx(p)
        if parsed is None:
            return None, False
        parsed["ocr_fp"] = ocr_fp
        cache.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        self._write_tables(parsed_dir, asset_id, parsed.get("tables_data") or [])
        return parsed, False

    def _extract_docx(self, p: Path):
        """python-docx 按文档顺序单遍解析（可缓存）：正文 → Markdown + 结构化表格 + 图片清单。

        返回 {"schema", "sha256", "asset_id", "paragraphs", "tables", "images", "img_offsets",
              "first_heading", "first_text", "body", "tables_data"}；
        无法解析（非 OOXML / 加密 / 既无正文又无图片）返回 None。

        `images` 是**逐次出现**的清单（同一张图在正文出现两次就是两条），顺序即正文占位符顺序：
        `in_body=true` 的条目与正文里的 `[图片]` 占位符**一一对应**（含解析不到内容的外链图，
        以 `sha256=""` 标记）；`in_body=false` 的是包里存在但正文未引用的孤儿图，只注册资产。

        `img_offsets` 是各正文占位符在 `body` 中的**结束**偏移——OCR 文本在每轮运行时按它回插
        （见 `_apply_ocr_injections`），所以缓存里只有占位符、**不含 OCR 文本**。
        """
        import docx

        try:
            document = docx.Document(str(p))
        except Exception as e:
            print(f"[sources:{self.id}] 跳过无法解析的 Word 文件 {p.name}："
                  f"{_word_bad_file_reason(p)}"
                  f"（{type(e).__name__}: {_redact_paths(str(e))}）")
            return None
        parts: list[str] = []
        tables_data: list[dict] = []
        images: list[dict] = []
        img_part_idx: list[int] = []   # 正文占位符在 parts 中的下标（→ 换算 body 偏移）
        first_heading = ""
        first_text = ""
        n_par = 0

        def _add_images(refs: list[tuple[str, str]]) -> None:
            """登记本块的图片引用：清单条目 + 一个独立 part 的占位符（正文不含任何路径）。"""
            for rid, alt in refs:
                images.append(_word_image_entry(document, rid, alt, in_body=True))
                img_part_idx.append(len(parts))
                parts.append(_word_img_placeholder(alt))

        for block in _iter_docx_blocks(document):
            if hasattr(block, "rows"):  # Table
                rows = [["\n".join(_word_paragraph_text(par) for par in c.paragraphs).strip()
                         for c in row.cells] for row in block.rows]
                rows = [r for r in rows if any(r)]      # 全空行丢掉（合并单元格常见）
                if rows:
                    tables_data.append({"index": len(tables_data), "rows": rows})
                    md = _table_to_markdown(rows)
                    if md:
                        parts.append(md)
                # 表格里的图片：占位符塞进单元格会破 Markdown 表格，统一跟在表格之后。
                # 扫表格 XML（而非逐 cell.paragraphs）——合并单元格会让同一段落被重复枚举。
                _add_images(_word_images_in(block._tbl))
                continue
            text = _word_paragraph_text(block).strip()
            refs = _word_images_in(block._p)
            if not text and not refs:
                continue
            if text:
                n_par += 1
                if not first_text:
                    first_text = text[:120]
                level = _word_heading_level(block)
                if level:
                    if not first_heading:
                        first_heading = text[:120]
                    parts.append("#" * level + " " + text)
                else:
                    prefix = _word_list_prefix(block)
                    parts.append(f"{prefix}{text}" if prefix else text)
            _add_images(refs)
        # 孤儿图片：包内已建立关系、正文却未引用的 media（残留关系/未走正文的部件引用）。
        # 注册资产（审核台可预览原图）但**不插占位**——没有正文落点，OCR 文本也无处可去。
        # 注意页眉/页脚/脚注是**独立部件**（/word/header1.xml 等），不在此列（本版不提取）。
        used = {str(e.get("rid") or "") for e in images}
        for rid, part in document.part.related_parts.items():
            if rid in used or not str(getattr(part, "content_type", "")).startswith("image/"):
                continue
            images.append(_word_image_entry(document, rid, "", in_body=False))
        body = "\n\n".join(parts)
        # 占位符的**结束**偏移（回插 OCR 文本用；从后往前插，偏移不失效）
        starts: list[int] = []
        off = 0
        for s in parts:
            starts.append(off)
            off += len(s) + 2
        img_offsets = [starts[i] + len(parts[i]) for i in img_part_idx]
        lead = len(body) - len(body.lstrip())
        body = body.strip()
        if lead:                       # parts 均非空且不以空白开头，理论上 lead=0；防御性对齐
            img_offsets = [o - lead for o in img_offsets]
        if not body and not images:
            print(f"[sources:{self.id}] 跳过无正文 Word 文件（可能只含页眉/页脚/文本框）: {p.name}")
            return None
        sha = _sha256(p)
        return {
            "schema": _WORD_EXTRACT_SCHEMA,
            "sha256": sha,
            "asset_id": sha[:16],
            "paragraphs": n_par,
            "tables": len(tables_data),
            "images": images,
            "img_offsets": img_offsets,
            "first_heading": first_heading,
            "first_text": first_text,
            "body": body,
            "tables_data": tables_data,
        }

    def _write_tables(self, parsed_dir: Path, asset_id: str, tables: list[dict]) -> list[str]:
        """结构化表格落盘（可重跑产物，以 asset_id 命名——不暴露文件名/路径）。"""
        if not tables:
            return []
        tpath = parsed_dir / f"{asset_id}.tables.json"
        tpath.write_text(
            json.dumps({"source": f"word:{asset_id}", "tables": tables},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        return [f"parsed/word/{tpath.name}"]

    # ---------- 内嵌图片：资产化 + OCR ----------

    def _materialize_images(self, p: Path, parsed: dict,
                            ) -> tuple[list[dict], list[str], list[tuple]]:
        """把内嵌图片落到资产层（内容寻址）并按需 OCR。

        返回 `(evidence, 正文注入后缀, 资产注册项)`；`injects` 与正文占位符**逐位对齐**
        （未 OCR / 解析不到的图片对应空串）。

        **每轮运行都执行**（不进 extract 缓存）：OCR 文本与阈值判定因此不被缓存冻结——
        调 `ocr_min_confidence`、OCR 服务从不可用恢复，下次构建即生效（与 markdown 同构）。

        - 资产命名 `img_{sha256[:16]}.{ext}`：**内容寻址**。包内 media 名（image1.png…）
          在文档之间必然重名，且同图跨文档自动去重（与 markdown 的 base64 图片共用命名空间）；
        - 只对**正文出现过的**图片做 OCR：孤儿图没有正文落点，OCR 文本无处可去
          （仍是有效资产，照常注册供审核台预览）；
        - 矢量/多页格式（emf/wmf/svg/tiff）不送 OCR（引擎不收，白花一次调用），只注册资产。
        """
        entries = parsed.get("images") or []
        if not entries:
            return [], [], []
        images_dir = self.resolve("data/assets/images")
        try:
            import docx

            rels = docx.Document(str(p)).part.related_parts
        except Exception as e:      # 已成功解析过，这里只可能是文件被移走/改坏
            print(f"[sources:{self.id}] 内嵌图片读取失败（{p.name}）：{e}（跳过图片）")
            return [], [], []
        evidence: list[dict] = []
        injects: list[str] = []
        registered: list[tuple] = []
        for ent in entries:
            in_body = bool(ent.get("in_body"))
            sha = str(ent.get("sha256") or "")
            ev: dict = {"kind": "embedded", "ocr": None}
            evidence.append(ev)
            if not in_body:
                # 孤儿图：注册资产即可，不插占位、不 OCR（没有正文落点）
                if sha:
                    target = self._write_image(images_dir, rels, ent, sha)
                    if target is not None:
                        ev.update({"asset_id": sha[:16], "sha256": sha})
                        registered.append(
                            _asset_entry(f"assets/images/{target.name}", sha, "image", target))
                continue
            if not sha:      # 外链图/损坏引用：内容不在包里 → 只留占位
                injects.append("")
                continue
            target = self._write_image(images_dir, rels, ent, sha)
            if target is None:
                injects.append("")
                continue
            rel = f"assets/images/{target.name}"
            ev.update({"asset_id": sha[:16], "sha256": sha})
            registered.append(_asset_entry(rel, sha, "image", target))
            if str(ent.get("ext") or "").lower() in _OCR_IMAGE_EXTS:
                ocr_ev, inject = self._ocr_artifact_for(target, sha, rel)
                if ocr_ev is not None:
                    ev["ocr"] = ocr_ev
                injects.append(inject)
            else:
                injects.append("")      # 矢量/多页：资产照常注册，不送 OCR
        return evidence, injects, registered

    @staticmethod
    def _write_image(images_dir: Path, rels, ent: dict, sha: str) -> Optional[Path]:
        """把清单条目对应的图片写进资产层（同 sha 已存在则跳过），返回落盘路径。"""
        target = images_dir / f"img_{sha[:16]}.{str(ent.get('ext') or 'png')}"
        if target.is_file() and _sha256(target) == sha:
            return target            # 内容寻址：同图只落一份，稳态重建不读 docx
        blob = getattr(rels.get(str(ent.get("rid") or "")), "blob", None)
        if not isinstance(blob, (bytes, bytearray)):
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bytes(blob))
        return target

    @staticmethod
    def _apply_ocr_injections(body: str, parsed: dict, injects: list[str]) -> str:
        """把本轮 OCR 文本插回各占位符之后（extract 缓存里只有占位符、不含 OCR 文本）。

        按 `img_offsets`（占位符在 body 中的结束偏移）**从后往前**插，前面的偏移不失效。
        缓存因此不会冻结 OCR 结果——调 `ocr_min_confidence`、OCR 服务恢复，下次构建即生效。
        """
        offs = parsed.get("img_offsets") or []
        if not body or not offs or not injects:
            return body
        out = body
        for off, inj in sorted(zip(offs, injects), key=lambda t: t[0], reverse=True):
            if inj:
                out = out[:off] + inj + out[off:]
        return out

    def _doc_from_extract(self, p: Path, sha: str, asset_id: str, parsed: dict,
                          registry: TagRegistry, *, sid: str, stem: str,
                          evidence: Optional[list[dict]] = None,
                          injects: Optional[list[str]] = None) -> KbDocument:
        """用解析中间产物构造 KbDocument（确定性提取，毫秒级，每次运行重算）。

        缓存命中与首次解析共用本函数——标签/元数据/OCR 注入始终以最新规则执行，
        解析器与 OCR 阈值升级都不受缓存影响。

        `stem` 是发现层给出的**族名**（文档身份来源）；回退模式收敛副本的 p.stem
        会带 .sha12 后缀，标题/标签一律用族名（与 PdfSource 一致）。
        """
        body = self._apply_ocr_injections(str(parsed.get("body") or ""), parsed, injects or [])
        title = _stem_title(stem, str(parsed.get("first_heading") or "").strip()
                            or str(parsed.get("first_text") or "").strip())
        # 正文标题已渲染为 Markdown `#`，标题结构与标签提取与 markdown 同源
        tags, cands = extract_tags(stem, headings_from_markdown(body), registry=registry)
        tables_rel = [f"parsed/word/{asset_id}.tables.json"] if parsed.get("tables_data") else []
        imgs = parsed.get("images") or []
        n_body = sum(1 for e in imgs if e.get("in_body"))
        extra: dict[str, Any] = {
            "asset": {"asset_id": asset_id, "sha256": sha, "format": "word",
                      "paragraphs": int(parsed.get("paragraphs") or 0),
                      "tables": int(parsed.get("tables") or 0),
                      "images": n_body},
            "quality": {
                "text_source": "text_layer",
                "parsed_with": "python-docx",
                "images": n_body,
                # 包里存在但正文未引用的图（已注册资产，无占位、无 OCR）
                "images_unreferenced": len(imgs) - n_body,
                # 正文引用了但内容不在包里（外链/损坏）→ 只有占位
                "images_unresolved": sum(1 for e in imgs
                                         if e.get("in_body") and not e.get("sha256")),
            },
            "verification": self.kind.default_verification,  # 与 markdown/excel 统一：先入库，审核台补标
            "structure": {"tables": tables_rel},
            # 未收录强候选（进审核队列 tag_candidate 人工采纳后入词典）
            "tag_candidates": [{"name": c.name, "tier": c.tier} for c in cands],
        }
        if evidence:
            extra["evidence"] = evidence
        return KbDocument(
            source_type=self.kind.source_type,
            source_id=sid,
            url="",
            title=title,
            body=body,
            created_at=None,
            component="",
            tags=[t.name for t in tags],
            extra=extra,
        )
