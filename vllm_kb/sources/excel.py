"""Excel 登记表来源（schema-free：任意 sheet/列序逐行入库）。"""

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


# 精确词 + 可选尾随数字；业务特有名单用 config `skip_sheets`（正则数组）追加。
_BOILERPLATE_SHEET_RE = re.compile(
    r"^(?:封面|扉页|前言|序言|目录|版权|版权页|声明|声明页|修订记录|修订历史|文档信息|"
    r"cover(?:\s*page)?|front\s*matter|preface|foreword|table\s+of\s+contents|toc|"
    r"contents|copyright|revision(?:\s*history)?|document\s+info(?:rmation)?)\s*\d*\s*$",
    re.IGNORECASE)


class ExcelSource(FileSource):
    """Excel 表格来源（工程师问题定位记录/已知问题登记表等，**格式未知**）。

    配置示例：
        {"id": "engineer-troubleshooting", "type": "excel",
         "path": "data/imports/engineer/问题定位记录.xlsx", "enabled": true}

    **schema-free 设计（不写死任何列名/sheet 名/行号）**：
    - pull：把配置 path（文件或目录）下的 .xlsx/.xlsm 复制到资产层；
    - canonicalize：**一个文件一篇文档**（`source_id = excel:<文件名>`，与 md/word/pdf 同构）——
      body 为 `## <sheet 名>` + 各非空行；**结构页过滤**（封面/前言/目录/版权类 sheet 名
      不进正文/标签，config `skip_sheets` 可追加业务名单）；
      **表头键值对**（auto 判定）：sheet 非空行 ≥3 且首个非空行 ≥2 列、全为短标签（≤30 字符）
      → 视为表头，数据行变 `列名=值 | 列名=值`（chunk 自包含列语义），否则按列序裸拼；
      分块以"行"为单位（每个非空行是独立段落 → 独立 chunk，带 sheet 作 section），
      所以按文件聚合**不损失检索粒度**；
    - **为什么不再逐行一篇**：逐行的 `source_id` 只能靠位置（`文件:sheet:行`），中间插一行会让
      其后所有行身份平移，人工治理（标签/补标）**串到别的行**上；按文件聚合后身份稳定，
      且标签/验证状态是**整体评估**（登记表整体入库、整体补标，不做逐行判断）；
    - **实体提取复用现有线路**：body 进入 canonical 后，错误码/算子/模型/版本由
      signature 三层提取自动入图（scheme-free：图构建只依赖 canonical）；
    - **脱敏**：cell 值经 sanitize_text（内部 IP → &lt;IP&gt;、内部路径 → &lt;PATH&gt;，
      默认路径/日志路径白名单保留），防止内部数据经检索外泄；
    - 验证状态：登记表默认 `unverified`（低优先级），审核台整体补标。
    """

    type = "excel"
    kind = BY_SOURCE["excel"]
    pull_noun = "excel"
    CONFIG_KEYS = {**FileSource.CONFIG_KEYS,
                   "skip_sheets": "结构页过滤扩展名单（正则数组；封面/目录/版权类 sheet 名内置过滤）"}

    def canonicalize(self) -> list[KbDocument]:
        """**一个文件一篇文档**（与 md/word/pdf 同构）：body = 各 sheet 的 Markdown 段落。

        体例（schema-free，不假设列语义）：

            ## <sheet 名>

            行1单元格1 行1单元格2 …
            行2单元格1 …

        - **为什么按文件聚合**：逐行一篇时 `source_id` 只能靠**位置**（`excel:文件:sheet:行`），
          在中间插一行就会让其后所有行的身份整体平移——人工治理（标签/补标）会**串到别的行**上。
          按文件聚合后身份 = `excel:<文件名>`，与 md/word/pdf 完全一致，插行/改行都不影响；
        - **检索粒度不损失**：分块仍以"行"为单位（每个非空行是独立段落 → 独立 chunk），
          且 `## sheet 名` 让每个 chunk 带 `section`，命中时能看出属于哪张表；
        - **标签/置信度是整体评估**：`tags` 由文件名 + sheet 名走同一套 `extract_tags`
          （与 md/word 同构），`verification` 按文件给一个默认值——登记表整体入库、整体补标，
          不做逐行判断；
        - 每个非空行仍做**后置脱敏**扫描（命中落 sanitize_log.json，不阻断入库）。

        **后置脱敏**：body 以**原文入库**（原文检索）；出口脱敏由 serve_api 返回时统一做。
        """
        from ..sanitize import collect_sanitize_hits

        sanitize_on, keep_paths, keep_ips = self.sanitize_params()
        collector: dict = {}  # 会被脱敏的原始 IP/路径（落盘维护，不进库）

        try:
            import openpyxl
        except ImportError as e:
            print(f"[sources:{self.id}] 未安装 openpyxl：pip install openpyxl（{e}）")
            return []
        docs: list[KbDocument] = []
        registry = TagRegistry.load(self.app_cfg) if self.app_cfg else TagRegistry()
        doc_assets: list[tuple] = []   # excel 原件资产（§1.6：canonicalize 也落资产层）
        found = _discover_for(self, self.kind, self.import_dir)
        if not found.files:
            return docs
        total = len(found.files)
        start_ts = time.time()
        print(f"[sources:{self.id}] 解析 {total} 个 Excel …", flush=True)
        for f in found.files:
            p, stem = f.path, f.stem
            sha = _sha256(p)
            asset_id = sha[:16]
            doc_assets.append(self._materialize_doc_asset(p, sha))
            try:
                wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
            except Exception as e:
                print(f"[sources:{self.id}] 读取失败 {p.name}: {e}（跳过）", flush=True)
                continue
            parts: list[str] = []
            sheet_names: list[str] = []
            sheets_skipped: list[str] = []
            n_rows = 0
            skip_pats = [re.compile(str(p), re.IGNORECASE)
                         for p in (self.cfg.get("skip_sheets") or [])]
            try:
                for ws in wb.worksheets:
                    sheet = str(ws.title or "").strip() or "Sheet"
                    # 结构页过滤：封面/前言/目录/版权类 sheet 不是知识内容——
                    # 不进正文（否则 body 开头是"版权所有 ©…"）、不进标签提取
                    if _BOILERPLATE_SHEET_RE.match(sheet) or any(
                            pat.match(sheet) for pat in skip_pats):
                        sheets_skipped.append(sheet)
                        continue
                    rows_raw: list[list[str]] = []
                    for row in ws.iter_rows(values_only=True):
                        cells = [str(c).strip() for c in row
                                 if c is not None and str(c).strip()]
                        if cells:
                            rows_raw.append(cells)  # 空行跳过（不依赖行号语义）
                    if not rows_raw:
                        continue
                    sheet_names.append(sheet)
                    n_rows += len(rows_raw)
                    # 表头键值对（auto 判定）：sheet 是"表头+数据行"结构（≥3 行、表头
                    # ≥2 列且全为短标签）→ 数据行变 `列名=值 | 列名=值`，行 chunk 自包含
                    # 列语义（"故障名称=xxx" 可直接搜）；说明页/无表头结构原样裸拼。
                    header = rows_raw[0]
                    use_kv = (len(rows_raw) >= 3 and len(header) >= 2
                              and all(len(c) <= 30 for c in header))
                    rows: list[str] = []
                    if use_kv:
                        rows.append("[表头] " + " ".join(header))
                        for cells in rows_raw[1:]:
                            pairs = [f"{header[i]}={v}" for i, v in enumerate(cells)
                                     if i < len(header)]
                            rows.append(" | ".join(pairs + cells[len(header):]))
                    else:
                        rows.extend(" ".join(cells) for cells in rows_raw)
                    for line in rows:
                        if sanitize_on:
                            ips, paths = collect_sanitize_hits(line, keep_paths, keep_ips)
                            if ips:
                                collector.setdefault("ips", set()).update(ips)
                            if paths:
                                collector.setdefault("paths", set()).update(paths)
                    parts.append(f"## {sheet}\n\n" + "\n".join(rows))
            finally:
                wb.close()
            body = "\n\n".join(parts).strip()
            if not body:
                print(f"[sources:{self.id}] 跳过 {p.name}：所有 sheet 均为空或为结构页",
                      flush=True)
                continue
            # 标签与 md/word 同构：文件名 + sheet 名（两级分类，见 tagging.py）
            tags, cands = extract_tags(stem, sheet_names, registry=registry)
            docs.append(KbDocument(
                source_type=self.kind.source_type,
                source_id=f.sid(self.kind.sid_prefix, self.import_dir, self._assets_dir()),
                url="",
                title=stem,
                body=body,
                created_at=None,
                component="",
                tags=[t.name for t in tags],
                extra={
                    "asset": {"asset_id": asset_id, "sha256": sha, "format": "excel"},
                    "quality": {"text_source": "table", "parsed_with": "openpyxl",
                                "sheets": len(sheet_names), "rows": n_rows,
                                "sheets_skipped": sheets_skipped,
                                # 回退模式（imports 缺失）→ 资产层扁平副本，无目录树
                                "source_mode": "imports" if f.from_imports
                                               else "assets_fallback"},
                    "verification": self.kind.default_verification,
                    # 未收录强候选（进审核队列 tag_candidate 人工采纳后入词典）
                    "tag_candidates": [{"name": c.name, "tier": c.tier} for c in cands],
                },
            ))
            print(f"[sources:{self.id}] 解析完成 {p.name}"
                  f"（{len(sheet_names)} sheet / {n_rows} 行）", flush=True)
        print(f"[sources:{self.id}] 解析完成：{len(docs)}/{total} 篇（耗时 "
              f"{time.time() - start_ts:.0f}s）", flush=True)
        # 原件资产注册（§1.6：--skip-pull / build_canonical.py 也留下完整预览链）
        self._register_asset_mappings(doc_assets)
        # 被脱敏命中的 IP/路径落盘维护文件（data/sanitize_log.json，幂等合并；app_cfg 缺失时跳过）
        self.save_sanitize_log(collector)
        return docs
