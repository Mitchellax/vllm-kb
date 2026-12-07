"""Markdown 文档来源（案例/架构说明/经验总结）。"""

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


class MarkdownSource(FileSource):
    """Markdown 文档来源（案例 / 架构说明 / 经验总结，内容不固定）。

    配置示例：
        {"id": "wiki", "type": "markdown", "path": "data/imports/md",
         "title_pattern": "^#\\s+(.+)"}

    - pull()（FileSource 统一实现）: 扫描配置 path 下 *.md / *.markdown，
      复制到 data/assets/md/（不可变层）；
    - canonicalize(): 每个文件一个 KbDocument（title=首个 # 标题或文件名，body=全文）；
    - verification=unverified（质量参差；审核工作台「补标」认证后写 doc_verification 覆盖层，
      ingest 每轮合并进 extra/reliability —— 见 review.review_verification）。
    """

    type = "markdown"
    kind = BY_SOURCE["markdown"]
    pull_noun = "md"
    CONFIG_KEYS = {**FileSource.CONFIG_KEYS,
                   "title_pattern": "标题提取正则（默认 ^#\\s+(.+)，取首个 # 标题）"}
    FALLBACK_NOTE = ("图片相对路径**已失锚**（assets/md 是扁平副本），"
                     "只能按文件名到 assets/images 尽力反查，未命中的一律占位"
                     "（正文仍不含路径）；如需完整图片/OCR 请恢复 imports 目录")

    def __init__(self, cfg: SourceCfg, project_root: Path = PROJECT_ROOT,
                 app_cfg: Optional["AppConfig"] = None):
        super().__init__(cfg, project_root, app_cfg=app_cfg)
        self.title_pattern = str(self.cfg.get("title_pattern", r"^#\s+(.+)"))
        self._title_re = re.compile(self.title_pattern)

    def canonicalize(self) -> list[KbDocument]:
        """从原始 md 再生 KbDocument，并收集正文图片到资产层。

        - **优先读 imports 源文件**：图片相对路径以 md 所在目录为基准解析
          （md 复制到 assets 后相对路径会失锚）；imports 被清空时回退 assets 副本；
        - 正文图片引用改为**不透明占位**（`[图片]`），原引用只进 evidence（含资产 asset_id），
          **正文与 canonical 不暴露任何服务器路径**；
        - **后置脱敏**：body/title 以**原文入库**（原文检索）；仅按 config.sanitize 扫描
          会被脱敏的 IP/路径落盘 sanitize_log.json（出口脱敏由 serve_api 返回时统一做）；
        - evidence 记录图片清单（供 ImageSource OCR 与图文互证消费）。
        """
        from ..sanitize import collect_sanitize_hits

        docs: list[KbDocument] = []
        registry = TagRegistry.load(self.app_cfg) if self.app_cfg else TagRegistry()
        sanitize_on, keep_paths, keep_ips = self.sanitize_params()
        collector: dict = {}  # 会被脱敏的原始 IP/路径（落盘维护，不进库）
        doc_assets: list[tuple] = []   # md 原件资产（§1.6：canonicalize 也落资产层）
        img_assets: list[tuple] = []  # 图片资产（末尾统一注册到 asset_registry）
        # 发现 + 回退告警 + 同名消歧告警统一由 source_files.discover 负责
        found = _discover_for(self, self.kind, self.import_dir)
        md_files = found.files
        total = len(md_files)
        start_ts = time.time()
        if total:
            print(f"[sources:{self.id}] 解析 {total} 个 Markdown …", flush=True)
        for f in md_files:
            p, from_imports, stem = f.path, f.from_imports, f.stem
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError as e:
                print(f"[sources:{self.id}] 跳过 {p.name}: {e}")
                continue
            body, evidence, registered = self._resolve_images(
                p, text, assets_only=not from_imports)
            img_assets.extend(registered)
            if sanitize_on:
                ips, paths = collect_sanitize_hits(body, keep_paths, keep_ips)
                if ips:
                    collector.setdefault("ips", set()).update(ips)
                if paths:
                    collector.setdefault("paths", set()).update(paths)
            title_raw = self._title_re.search(text)
            title = _stem_title(stem, title_raw.group(1) if title_raw else "")
            sha = _sha256(p)
            asset_id = sha[:16]
            sid = f.sid(self.kind.sid_prefix, self.import_dir, self._assets_dir())
            doc_assets.append(self._materialize_doc_asset(p, sha))
            # 文档级自动标签：文件名 + Markdown 标题（两级分类，见 tagging.py）
            tags, cands = extract_tags(stem, headings_from_markdown(text), registry=registry)
            extra: dict[str, Any] = {
                "asset": {"asset_id": asset_id, "sha256": sha, "format": "markdown"},
                "quality": {
                    "text_source": "text_layer",
                    "parsed_with": "raw",
                    # 回退模式（imports 缺失）→ 图片只能按文件名尽力反查
                    "source_mode": "imports" if from_imports else "assets_fallback",
                    "images_unresolved": sum(1 for e in evidence
                                             if e.get("kind") == "unresolved"),
                },
                "verification": self.kind.default_verification,  # 质量参差：先入库，审核台补标
                "structure": {},
                # 未收录强候选（进审核队列 tag_candidate 人工采纳后入词典）
                "tag_candidates": [{"name": c.name, "tier": c.tier} for c in cands],
            }
            if evidence:
                extra["evidence"] = evidence
            docs.append(KbDocument(
                source_type=self.kind.source_type,
                source_id=sid,
                url="",
                title=title,
                body=body,
                created_at=None,
                component="",
                tags=[t.name for t in tags],
                extra=extra,
            ))
        if total:
            print(f"[sources:{self.id}] 解析完成：{len(docs)}/{total} 篇（耗时 "
                  f"{time.time() - start_ts:.0f}s）", flush=True)
        # 图片资产注册（审核侧经 asset_id 反查路径/预览）；与 md 原件、图片同批注册
        self._register_asset_mappings(doc_assets + img_assets)
        self.save_sanitize_log(collector)
        return docs
