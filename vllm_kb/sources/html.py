"""网页来源（浏览器另存 .html/.htm：lxml 收割 + trafilatura 正文）。"""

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
    _WORD_EXTRACT_SCHEMA, _X_DATE_RE, _asset_entry, _copy_asset, _discover_for,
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


class HtmlSource(FileSource):
    """网页案例来源（浏览器"另存为"的 .html/.htm 单文件；V1 不联网抓取）。

    配置示例：
        {"id": "webpages", "type": "html", "path": "data/imports/html", "enabled": true}

    - pull()（FileSource 统一实现）：扫描配置 path 下 *.html/*.htm，
      复制到 data/assets/html/（不可变层）；
    - canonicalize()：html_convert 混合引擎（表格收割 → trafilatura 正文）→ Markdown：
      * 表格**抽取前收割**：内容表 → 结构化 rows 写 data/parsed/html/{asset_id}.tables.json
        （建图抽错误码消费；graph 按 doc_kinds.asset_sub 寻径），正文以 pipe table 补回
        （渲染单一实现 html_convert.table_to_markdown，pdf/word 同源）；
      * 图片 src 原样保留 → `_resolve_images` 统一资产化/占位/OCR（本地相对路径以 html
        所在目录为基准、data:URI 落资产、远程只留占位——与 markdown 来源同一通路）；
      * 浏览器 saved-from-url 注释 → KbDocument.url（phase2 设计"保留 URL"）；
      * 页面骨架（nav/aside/footer）先于引擎修剪；trafilatura 失败 → baseline 兜底。
    - verification=unverified（与 md/word 统一路径：人工文档先入库，审核台补标）；
    - 脱敏默认启用（与 md/word/excel 同组：内网 wiki 保存页含内部信息）；
    - 解析中间产物缓存 parsed/html/{asset_id}.extract.json（schema 位，与 pdf/word 同构：
      缓存只有收割补表后的正文/表格元数据，图片占位解析与标签每轮重算）。

    **V1 边界**：只认本地保存的 .html/.htm（远程图片不下载只留占位）；.mht/.mhtml/.url
    明确跳过并提示另存；trafilatura 正文不含 markdown 标题 → chunk 无 section（已知代价，
    chunking 有段落级兜底切块，见 html_convert 模块说明）。
    """

    type = "html"
    kind = BY_SOURCE["html"]
    pull_noun = "html"
    parsed_subdir = "html"
    # 本来源**不支持**、但用户很可能放进来的格式：只用于给出指向性提示
    _LEGACY_SUFFIXES = ("*.mht", "*.mhtml", "*.url", "*.webarchive")
    # schema=2：html_convert 升级为"原位占位补回"（图文/表文位置=原文位置）+ x-* meta 收割
    # schema=3：修复文末兜底条件写反（缺席 token 的图/表文末补回）+ x-categories 多分隔符
    _EXTRACT_SCHEMA = 3

    def _empty_hint(self) -> str:
        """目录里只有本来源不支持的格式时给出**指向性**提示（与 WordSource 同构）。"""
        if not self.import_dir.is_dir():
            return ""
        found: list[str] = []
        for pat in self._LEGACY_SUFFIXES:
            found.extend(sorted(p.name for p in self.import_dir.rglob(pat)))
        if not found:
            return ""
        shown = ", ".join(found[:5]) + (" …" if len(found) > 5 else "")
        return (f"；另检测到 {len(found)} 个**单文件归档/快捷方式**（{shown}）——本来源只认"
                f"另存为的 .html/.htm 网页文件（.mht 请在浏览器里另存为「网页，仅 HTML」）")

    def canonicalize(self) -> list[KbDocument]:
        """从原始网页再生 KbDocument（每篇一个，body=Markdown，正文不含任何服务器路径）。

        - **优先读 imports 源文件**：图片相对路径以 html 所在目录为基准解析
          （复制到 assets 后相对路径失锚）；imports 被清空时回退 assets 副本；
        - 缺依赖预检：lxml 未安装 → 整来源跳过（与 pdf/word 缺依赖同一姿态）；
          trafilatura 未安装 → 醒目告警后用 lxml 全文兜底（表格收割不受影响）；
        - **后置脱敏**：body/title 以**原文入库**（原文检索）；仅按 config.sanitize 扫描
          会被脱敏的 IP/路径落盘 sanitize_log.json（出口脱敏由 serve_api 统一做）；
        - evidence 记录图片清单（供审核台与图文互证消费）。
        """
        from ..sanitize import collect_sanitize_hits

        try:
            import lxml  # noqa: F401
        except ImportError as e:
            print(f"[sources:{self.id}] 未安装 lxml：pip install trafilatura（{e}）"
                  f"——html 来源需要它解析页面，本轮跳过全部网页")
            return []
        try:
            import trafilatura  # noqa: F401
        except ImportError as e:
            print(f"[sources:{self.id}] 未安装 trafilatura：pip install trafilatura（{e}）"
                  f"——将用 lxml 全文兜底（无去噪；表格收割不受影响）")

        docs: list[KbDocument] = []
        registry = TagRegistry.load(self.app_cfg) if self.app_cfg else TagRegistry()
        sanitize_on, keep_paths, keep_ips = self.sanitize_params()
        collector: dict = {}           # 会被脱敏的原始 IP/路径（落盘维护，不进库）
        doc_assets: list[tuple] = []   # html 原件资产（canonicalize 也落资产层）
        img_assets: list[tuple] = []   # 图片资产（末尾统一注册到 asset_registry）
        # 发现 + 回退告警 + 同名消歧告警统一由 source_files.discover 负责
        found = _discover_for(self, self.kind, self.import_dir)
        pages = found.files
        total = len(pages)
        start_ts = time.time()
        if total:
            print(f"[sources:{self.id}] 解析 {total} 个网页 …"
                  "（图片多时含逐图 OCR，进度每 10 页打印一次）", flush=True)
        for idx, f in enumerate(pages, 1):
            p, from_imports, stem = f.path, f.from_imports, f.stem
            try:
                raw = p.read_bytes()
            except OSError as e:
                print(f"[sources:{self.id}] 跳过 {p.name}: {e}")
                continue
            parsed, cached = self._parse_html(p, raw)
            if parsed is None:
                continue
            sha, asset_id = parsed["sha256"], parsed["asset_id"]
            body, evidence, registered = self._resolve_images(
                p, parsed["body"], assets_only=not from_imports)
            img_assets.extend(registered)
            if sanitize_on:
                ips, paths = collect_sanitize_hits(body, keep_paths, keep_ips)
                if ips:
                    collector.setdefault("ips", set()).update(ips)
                if paths:
                    collector.setdefault("paths", set()).update(paths)
            sid = f.sid(self.kind.sid_prefix, self.import_dir, self._assets_dir())
            doc_assets.append(self._materialize_doc_asset(p, sha))
            quality: dict[str, Any] = {
                "text_source": "text_layer",
                "parsed_with": f"html_convert({parsed['extractor']})",
                "charset": parsed.get("charset", ""),
                "source_mode": "imports" if from_imports else "assets_fallback",
                "images_unresolved": sum(1 for e in evidence
                                         if e.get("kind") == "unresolved"),
                "images_decorative_skipped": sum(1 for e in evidence
                                                 if e.get("kind") == "decorative"),
                "layout_tables_dropped": int(parsed.get("layout_tables_dropped") or 0),
                "tables_unwrapped": int(parsed.get("tables_unwrapped") or 0),
                "cached": cached,
            }
            if parsed.get("warnings"):
                quality["convert_warnings"] = parsed["warnings"]
            # 进度日志（每 10 页 + 末页）：html 图片多时逐图 OCR 串行耗时，静默窗口
            # 不可接受（2026-10 业务实测：159 网页卡在"解析…"无日志，实为逐图 OCR 在跑）
            if idx % 10 == 0 or idx == total:
                n_assets = sum(1 for e in evidence
                               if e.get("kind") in ("local", "base64"))
                print(f"[sources:{self.id}] 进度 {idx}/{total} 网页"
                      f"（本页 {len(evidence)} 图 / 资产化 {n_assets} / "
                      f"未解析 {quality['images_unresolved']}，"
                      f"累计 {time.time() - start_ts:.0f}s）", flush=True)
            # 文档级自动标签：文件名 + Markdown 标题（两级分类，见 tagging.py）
            tags, cands = extract_tags(stem, headings_from_markdown(parsed["body"]),
                                       registry=registry)
            # x-categories（审计侧人工分类）消费：词典命中 → 自动标签；未收录 → 强候选
            # （tag_candidate 队列，采纳后全局进词典）——与 extract_tags 同一产出契约，
            # 复用候选→采纳→词典全链。page.html 布局下文件名/标题信号薄，
            # 审计分类是打标的主要信号源。
            meta = parsed.get("meta") or {}
            _seen = {t.name for t in tags} | {c.name for c in cands}
            # 分隔符：实测页面用 | 分隔，兼容中英文逗号/顿号/分号
            for cat in re.split(r"[,，|;；、]", meta.get("x-categories") or ""):
                cat = cat.strip()
                if not cat or cat in _seen:
                    continue
                if registry.contains(cat):
                    tags.append(TagEntry(name=cat, tier=registry.tier(cat)))
                else:
                    cands.append(TagEntry(name=cat, tier=tier_for(cat)))
                _seen.add(cat)
            extra: dict[str, Any] = {
                "asset": {"asset_id": asset_id, "sha256": sha, "format": "html"},
                "quality": quality,
                "verification": self.kind.default_verification,  # 先入库，审核台补标
                "structure": {"tables": parsed.get("tables_rel") or []},
                # 未收录强候选（进审核队列 tag_candidate 人工采纳后入词典）
                "tag_candidates": [{"name": c.name, "tier": c.tier} for c in cands],
            }
            if evidence:
                extra["evidence"] = evidence
            if parsed.get("meta"):
                extra["meta"] = parsed["meta"]  # x-* 审计元数据（url/created/status/author…）
            docs.append(KbDocument(
                source_type=self.kind.source_type,
                source_id=sid,
                url=str(parsed.get("source_url") or ""),
                title=_stem_title(stem, str(parsed.get("title") or "")),
                body=body,
                created_at=(meta["x-created"]
                            if _X_DATE_RE.match(meta.get("x-created") or "") else None),
                component="",
                tags=[t.name for t in tags],
                extra=extra,
            ))
        if total:
            print(f"[sources:{self.id}] 解析完成：{len(docs)}/{total} 篇（耗时 "
                  f"{time.time() - start_ts:.0f}s）", flush=True)
        # 图片资产注册（审核侧经 asset_id 反查路径/预览）；与 html 原件、图片同批注册
        self._register_asset_mappings(doc_assets + img_assets)
        self.save_sanitize_log(collector)
        return docs

    def _parse_html(self, p: Path, raw: bytes) -> tuple[Optional[dict], bool]:
        """解析单页（可缓存）：html_convert 混合引擎 + tables.json 落盘。

        返回 (parsed dict, 是否缓存命中)；无正文返回 (None, False)。
        缓存里是**收割补表后的正文**与表格元数据（图片占位解析、标签每轮重算，不进缓存）；
        schema 位必须校验：转换器升级后旧缓存的 sha256 仍然匹配，不校验就会静默沿用旧解析。
        """
        sha = _sha256(p)
        asset_id = sha[:16]
        ocr_fp = self._ocr_fingerprint()
        cache = self._parsed_dir() / f"{asset_id}.extract.json"
        if cache.is_file():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
                if (data.get("sha256") == sha
                        and data.get("schema") == self._EXTRACT_SCHEMA
                        and data.get("ocr_fp") == ocr_fp):
                    data["tables_rel"] = ([f"parsed/html/{asset_id}.tables.json"]
                                          if data.get("tables") else [])
                    return data, True
            except (OSError, ValueError):
                pass  # 缓存损坏 → 重新解析
        res = html_convert.html_to_markdown(raw, fallback_title=p.stem)
        if not res.body.strip():
            print(f"[sources:{self.id}] 跳过无正文网页: {p.name}")
            return None, False
        parsed: dict[str, Any] = {
            "schema": self._EXTRACT_SCHEMA,
            "sha256": sha,
            "asset_id": asset_id,
            "ocr_fp": ocr_fp,          # OCR 引擎指纹进缓存键（升级后内嵌图重跑）
            "body": res.body,
            "title": res.title,
            "tables": res.tables,
            "charset": res.charset,
            "source_url": res.source_url,
            "extractor": res.extractor,
            "warnings": res.warnings,
            "meta": dict(res.meta or {}),
            "layout_tables_dropped": res.layout_tables_dropped,
            "tables_unwrapped": res.tables_unwrapped,
        }
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        parsed["tables_rel"] = self._write_tables(asset_id, res.tables)
        return parsed, False

    def _write_tables(self, asset_id: str, tables: list[dict]) -> list[str]:
        """结构化表格落盘（可重跑产物，以 asset_id 命名——不暴露文件名/路径）。"""
        if not tables:
            return []
        tpath = self._parsed_dir() / f"{asset_id}.tables.json"
        tpath.write_text(
            json.dumps({"source": f"html:{asset_id}", "tables": tables},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        return [f"parsed/html/{tpath.name}"]
