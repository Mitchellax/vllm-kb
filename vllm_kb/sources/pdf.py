"""PDF 手册来源（PyMuPDF 文字层 + 表格收割 → Markdown 正文 + 结构化 JSON）。"""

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
    _CFB_MAGIC, _PATH_RE, _WORD_HEADING_NAMES, _WORD_HEADING_RE,
    _WORD_TRANSPARENT, _iter_docx_blocks, _redact_paths, _word_alt_text,
    _word_bad_file_reason, _word_heading_level, _word_image_entry,
    _word_image_ext, _word_images_in, _word_img_placeholder, _word_inline_text,
    _word_list_prefix, _word_outline_level, _word_paragraph_text, _word_walk,
)


class PdfSource(FileSource):
    """PDF 手册来源（操作手册 / 接口指南：硬件排查命令、错误码参考）。

    配置示例：
        {"id": "manuals", "type": "pdf", "path": "data/imports/pdf"}

    - pull()（FileSource 统一实现）: 扫描配置 path 下 *.pdf，
      复制到 data/assets/pdf/（不可变层，sha256）；
    - canonicalize(): PyMuPDF 文字层 → Markdown 全文；页面表格（错误码表/命令表）转
      Markdown 表格附于正文（保证 FTS 可检索），另存结构化 JSON 到 data/parsed/pdf/；
    - verification=unverified（2026-12 分道评审：默认验证状态不再借"格式权威"抬分，
      expert 回归人工认证本义——来源可信度由 confidence 官方文档基线承担）。
    """

    type = "pdf"
    kind = BY_SOURCE["pdf"]
    pull_noun = "pdf"
    parsed_subdir = "pdf"

    # ---------- 解析（可重跑：优先读导入目录） ----------

    def canonicalize(self) -> list[KbDocument]:
        """从导入目录（缺失时回退资产层）的 PDF 解析出 KbDocument（每篇一个，body=Markdown 全文）。

        **导入路径权威**：与 md/word 同构——`path` 下扫到的 PDF 就是文档集，资产层只作为
        回退与诊断（`stray` 告警会点出"资产层有、导入路径没有"的族，因为那些文档会**静默停更**）。

        表格策略：页面表格转 Markdown 表格拼入正文（错误码/命令可被 FTS 检索），
        同时写入 parsed/pdf/{asset_id}.tables.json 供结构化消费（图/查询）。

        PyMuPDF 逐页提取文字与表格较耗时（大手册如 200+ 页需数秒~数十秒）——
        逐篇打印进度（序号/页数/耗时），recanonicalize / 重新入库时可见进展。
        """
        try:
            import pymupdf  # PyMuPDF 1.28+（旧名 fitz 已弃用）
        except ImportError as e:
            print(f"[sources:{self.id}] 未安装 pymupdf：pip install pymupdf（{e}）")
            return []
        docs: list[KbDocument] = []
        doc_assets: list[tuple] = []   # PDF 原件资产（§1.6：canonicalize 也落资产层）
        found = _discover_for(self, self.kind, self.import_dir)
        if not found.files:
            return docs
        parsed_dir = self._parsed_dir()
        parsed_dir.mkdir(parents=True, exist_ok=True)
        total = len(found.files)
        start_ts = time.time()
        print(f"[sources:{self.id}] 解析 {total} 个 PDF（PyMuPDF 逐页提取，大手册耗时较长）…",
              flush=True)
        for i, f in enumerate(found.files, 1):
            p = f.path
            t0 = time.time()
            sid = f.sid(self.kind.sid_prefix, self.import_dir, self._assets_dir())
            doc_assets.append(self._materialize_doc_asset(p))
            try:
                result = self._parse_pdf(p, parsed_dir, sid=sid, stem=f.stem,
                                         from_imports=f.from_imports)
            except Exception as e:
                print(f"[sources:{self.id}] [{i}/{total}] 解析失败 {p.name}: {e}（跳过）",
                      flush=True)
                continue
            if result is None:
                continue
            doc, cached = result
            docs.append(doc)
            pages = (doc.extra.get("asset") or {}).get("pages", "?")
            cache_tag = "，缓存命中" if cached else ""
            print(f"[sources:{self.id}] [{i}/{total}] 解析完成 {p.name}（{pages} 页，"
                  f"{time.time() - t0:.1f}s{cache_tag}）", flush=True)
        print(f"[sources:{self.id}] 解析完成：成功 {len(docs)}/{total}（耗时 "
              f"{time.time() - start_ts:.0f}s）", flush=True)
        # 原件资产注册（§1.6：--skip-pull / build_canonical.py 也留下完整预览链）
        self._register_asset_mappings(doc_assets)
        return docs

    def _parse_pdf(self, p: Path, parsed_dir: Path, *, sid: str, stem: str,
                   from_imports: bool):
        """解析单篇 PDF，返回 (KbDocument | None, 是否缓存命中)。

        `sid` / `stem` / `from_imports` 由发现层给出（`stem` 是**族名**，不是可能带
        `.<sha12>` 的文件名）——文档身份必须与"哪一份文件"解耦，否则收敛到历史版本
        副本时 id 会漂移。

        **缓存优先**：耗时大头是 PyMuPDF 逐页提取（大手册 200+ 页约数秒~数十秒）；
        解析中间产物（文字层 body + 表格 + 首行/页数）按 asset_id（sha256 前缀，内容寻址）
        缓存到 `parsed/pdf/<asset_id>.extract.json`——PDF 未变（sha256 一致）时直接复用缓存，
        仅重跑确定性提取（标签/元数据，毫秒级），提取规则升级后**无需清缓存**即可生效；
        删除 `parsed/pdf/` 目录即强制全量重解析。
        """
        sha = _sha256(p)
        asset_id = sha[:16]
        registry = TagRegistry.load(self.app_cfg) if self.app_cfg else TagRegistry()
        ocr_fp = self._ocr_fingerprint()
        cache = parsed_dir / f"{asset_id}.extract.json"
        if cache.exists():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
                # schema 位必须校验：`_extract_pdf` 升级后旧缓存的 sha256 仍然匹配，
                # 不校验就会**静默沿用旧解析结果**（例如新增的表格提取永远不生效）
                # ocr_fp 同理（2026-10）：OCR 引擎/提示词升级后内嵌图必须重跑
                if (data.get("sha256") == sha
                        and data.get("schema") == _PDF_EXTRACT_SCHEMA
                        and data.get("ocr_fp") == ocr_fp):
                    return self._doc_from_extract(p, sha, asset_id, data, registry,
                                                  sid=sid, stem=stem,
                                                  from_imports=from_imports), True
            except (OSError, ValueError):
                pass  # 缓存损坏 → 重新解析
        parsed = self._extract_pdf(p)
        if parsed is None:
            return None, False
        parsed["ocr_fp"] = ocr_fp
        cache.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        self._write_tables(parsed_dir, asset_id, parsed.get("tables") or [])
        return self._doc_from_extract(p, sha, asset_id, parsed, registry,
                                      sid=sid, stem=stem,
                                      from_imports=from_imports), False

    def _extract_pdf(self, p: Path):
        """PyMuPDF 逐页提取（慢，结果可缓存）：文字层 → Markdown 正文 + 结构化表格。

        返回 {"schema", "sha256", "asset_id", "pages", "first_text", "body", "tables"}；
        加密/无文字层返回 None（调用方跳过）。
        """
        import pymupdf

        pdf = pymupdf.open(str(p))
        try:
            if pdf.needs_pass:
                print(f"[sources:{self.id}] 跳过加密 PDF: {p.name}")
                return None
            md_parts: list[str] = []
            tables: list[dict] = []
            first_text = ""
            for page_no, page in enumerate(pdf, 1):
                text = page.get_text("text")
                if text.strip() and not first_text:
                    first_text = text.strip().splitlines()[0][:120]
                # 页面表格 → Markdown 表格 + 结构化 JSON
                try:
                    page_tables = page.find_tables()
                except Exception:
                    page_tables = None
                for i, tab in enumerate((page_tables or {}).tables or []):
                    data = tab.extract()
                    if not data:
                        continue
                    md_parts.append(_table_to_markdown(data))
                    tables.append({"page": page_no, "index": i, "rows": data})
                if text.strip():
                    md_parts.append(text.strip())
            body = "\n\n".join(md_parts).strip()
            if not body:
                print(f"[sources:{self.id}] 跳过无文字层 PDF（可能为扫描件，待 OCR）: {p.name}")
                return None
            return {
                "schema": _PDF_EXTRACT_SCHEMA,
                "sha256": _sha256(p),
                "asset_id": _sha256(p)[:16],
                "pages": pdf.page_count,
                "first_text": first_text,
                "body": body,
                "tables": tables,
            }
        finally:
            pdf.close()

    def _write_tables(self, parsed_dir: Path, asset_id: str, tables: list[dict]) -> list[str]:
        """结构化表格落盘（可重跑产物，以 asset_id 命名——不暴露文件名/路径）。"""
        if not tables:
            return []
        tpath = parsed_dir / f"{asset_id}.tables.json"
        tpath.write_text(
            json.dumps({"source": f"pdf:{asset_id}", "tables": tables},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        return [f"parsed/pdf/{tpath.name}"]

    def _doc_from_extract(self, p: Path, sha: str, asset_id: str, parsed: dict,
                          registry: TagRegistry, *, sid: str, stem: str,
                          from_imports: bool) -> KbDocument:
        """用解析中间产物构造 KbDocument（确定性提取，毫秒级，每次运行重算）。

        缓存命中与首次解析共用本函数——标签/元数据提取始终以最新规则执行，
        解析器升级（pymupdf 版本/提取逻辑）不影响提取结果的一致性。

        `stem` 是发现层给出的**族名**（文档身份来源）；`p.stem` 只在回退模式收敛到
        `.<sha12>` 历史副本时会不同，直接用它会造出"新文档"。
        """
        body = str(parsed.get("body") or "")
        title = _stem_title(stem, str(parsed.get("first_text") or ""))
        tags, cands = extract_tags(stem, headings_from_pdf(body), registry=registry)
        # tables.json 由 _parse_pdf 首次解析时写入；缓存命中时文件已存在，rel 引用直接构造
        tables_rel = [f"parsed/pdf/{asset_id}.tables.json"] if parsed.get("tables") else []
        return KbDocument(
            source_type=self.kind.source_type,
            source_id=sid,
            url="",
            title=title,
            body=body,
            created_at=None,
            component="",
            tags=[t.name for t in tags],
            extra={
                "asset": {"asset_id": asset_id, "sha256": sha,
                          "format": "pdf", "pages": int(parsed.get("pages") or 0)},
                "quality": {"text_source": "text_layer", "parsed_with": "pymupdf",
                            # 回退模式（imports 缺失）→ 资产层扁平副本，无目录树
                            "source_mode": "imports" if from_imports else "assets_fallback"},
                "verification": self.kind.default_verification,  # 官方手册默认专家验证
                "structure": {"tables": tables_rel},
                # 未收录强候选（进审核队列 tag_candidate 人工采纳后入词典）
                "tag_candidates": [{"name": c.name, "tier": c.tier} for c in cands],
            },
        )
