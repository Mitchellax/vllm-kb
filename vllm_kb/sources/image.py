"""图片证据 OCR 来源：不产文档，对资产层图片做签名导向 OCR（canonicalize 返回 []）。"""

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

from .base import BaseSource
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


class ImageSource(BaseSource):
    """图片证据 OCR 来源：对 data/assets/images/ 未 OCR 的图片做**签名导向 OCR**。

    配置示例：
        {"id": "images", "type": "image",
         "ocr_provider": "ask",               # ask(默认) | api | paddle | none
         "ocr_api_base": "http://<ocr-svc>:8000",   # api 模式：HTTP OCR 服务
         "ocr_api_key": "",                   # 可选，或环境变量 OCR_API_KEY
         "ocr_timeout": 300}                  # HTTP 超时秒（可选，默认 VLLM_KB_OCR_TIMEOUT=60；
                                              # VLM 类 OCR 大图/密集图建议 300）

    - 图片随 markdown/pdf 导入进资产层（assets/images/），本来源只做 OCR；
    - canonicalize(): 扫描 assets/images/*，对每张图（幂等：ocr.json 记录 sha256 一致则跳过）
      OCR → 提取错误签名 → 写 data/parsed/images/<stem>.ocr.json；
      **返回 []**（图片不单独成文档；OCR 产物由所属文档 extra.evidence 引用）；
    - OCR 引擎决策（无 API 时的交互）：
      * provider=ask（默认）：有 ocr_api_base → 走 API；无 → **询问**"是否本地运行（paddle）"，
        否定（或非交互终端）→ **跳过 OCR**（不写产物，导入不受阻）；
      * provider=api：调 API；调用失败 → 询问本地/跳过（每次运行最多问一次）；
      * provider=paddle：本地运行（明确选择，不询问；未安装 → 提示并跳过）；
      * provider=none：明确跳过。
    """

    type = "image"
    CONFIG_KEYS = {
        "ocr_provider": "引擎（ask 默认/api/paddle/none）",
        "ocr_api_base": "OCR 服务地址（custom: POST {base}/ocr；openai: chat/completions）",
        "ocr_api_key": "OCR 服务 key（可选；或环境变量 OCR_API_KEY）",
        "ocr_api_model": "openai 模式的模型名（如 PaddlePaddle/PaddleOCR-VL）",
        "ocr_api_mode": "custom | openai",
        "ocr_min_confidence": "高置信阈值（默认 0.6，达到才注入正文）",
        "ocr_timeout": "HTTP 超时秒（默认 VLLM_KB_OCR_TIMEOUT=60）",
        "ocr_max_tokens": "openai 模式生成上限（默认 4096）",
        "ocr_temperature": "采样温度（默认 0）",
        "ocr_api_prompt": "openai 模式提示词（默认 OCR）",
        "ocr_cross_threshold": "第二意见复核一致阈值（默认 0.85）",
        "ocr_second_opinion": "双模型复核总开关（默认 true）",
        "ocr_pp_python": "PP-OCR 子进程解释器路径（非容器隔离形态）",
        "ocr_pp_pythonpath": "PP-OCR runner 注入的 PYTHONPATH",
        "ocr_pp_base": "PP-OCR 独立服务地址（容器形态，如 http://ppocr:8100）",
    }
    _IMG_GLOBS = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.gif")

    def _images_dir(self) -> Path:
        return self.resolve("data/assets/images")

    def _parsed_dir(self) -> Path:
        return self.resolve("data/parsed/images")

    def pull(self, limit: Optional[int] = None, since: Optional[str] = None) -> int:
        """图片随 md/pdf 导入资产层，本来源无独立采集。limit/since 忽略（无条数与窗口概念）。"""
        return 0

    def _ask_local_ocr(self) -> bool:
        """无可用 OCR API 时询问是否本地运行（paddle）。非交互终端默认跳过。"""
        try:
            interactive = __import__("sys").stdin.isatty()
        except Exception:
            interactive = False
        if not interactive:
            return False
        try:
            ans = input("[ocr] OCR API 不可用，是否本地运行（paddleocr）？[y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return ans in ("y", "yes")

    def canonicalize(self) -> list[KbDocument]:
        import os

        from ..ocr import (OcrApiError, OcrResult, OcrUnavailable, as_bool,
                          as_confidence_threshold, as_timeout_seconds,
                          build_ocr_artifact, enrich_ocr_artifact,
                          engine_fingerprint, load_ocr_artifact, ocr_image_detail,
                          save_ocr_artifact)
        from ..review import get_ocr_review

        images = self._images_dir()
        if not images.exists():
            return []
        all_imgs = sorted(p for g in self._IMG_GLOBS for p in images.glob(g))
        shas = {p: _sha256(p) for p in all_imgs}
        # 图片资产注册（审核侧经 asset_id 反查路径/预览）：**与 OCR 是否启用无关**——
        # 手工投放到 assets/images/ 的图也要可反查，故在 provider 决策之前注册。
        # （md 引用到的图片由 MarkdownSource 注册；此处覆盖"无 md 引用"的图片，幂等 upsert）
        self._register_asset_mappings([
            _asset_entry(f"assets/images/{p.name}", shas[p], "image", p) for p in all_imgs
        ])
        parsed_dir = self._parsed_dir()
        parsed_dir.mkdir(parents=True, exist_ok=True)

        # ---- OCR 引擎决策 ----
        # 阈值与其他 ocr_* 字段一样直接读本来源配置（本来源即 image source）
        min_conf = as_confidence_threshold(self.cfg.get("ocr_min_confidence"))
        ocr_timeout = as_timeout_seconds(self.cfg.get("ocr_timeout"))
        from ..ocr import as_max_tokens, as_prompt, as_temperature

        max_tokens = as_max_tokens(self.cfg.get("ocr_max_tokens"))
        temperature = as_temperature(self.cfg.get("ocr_temperature"))
        prompt = as_prompt(self.cfg.get("ocr_api_prompt"))
        cross_threshold = as_confidence_threshold(self.cfg.get("ocr_cross_threshold"))
        second_opinion_on = as_bool(self.cfg.get("ocr_second_opinion"), default=True)
        pp_python = str(self.cfg.get("ocr_pp_python", "") or "")
        pp_pythonpath = str(self.cfg.get("ocr_pp_pythonpath", "") or "")
        pp_base = str(self.cfg.get("ocr_pp_base", "") or "")
        provider = str(self.cfg.get("ocr_provider", "ask") or "ask").lower()
        api_base = str(self.cfg.get("ocr_api_base", "") or "")
        api_key = str(self.cfg.get("ocr_api_key", "") or os.environ.get("OCR_API_KEY", ""))
        api_model = str(self.cfg.get("ocr_api_model", "") or "")
        api_mode = str(self.cfg.get("ocr_api_mode", "custom") or "custom")
        if provider == "ask":
            provider = "api" if api_base else ("paddle" if self._ask_local_ocr() else "none")
        if provider == "none":
            print(f"[sources:{self.id}] 跳过 OCR（可配置 ocr_provider: paddle 本地 / "
                  f"api + ocr_api_base 服务，或安装 paddleocr）")
            return []

        processed, skipped, failed, review = 0, 0, 0, 0
        asked = False  # API 失败后的本地询问只问一次
        from collections import Counter

        conf_sources: Counter = Counter()   # 置信度来源分布（部署版本判据：p3 产物=logprobs）
        for img in all_imgs:
            if provider == "none":
                break
            sha = shas[img]
            ocr_path = parsed_dir / f"{img.stem}.ocr.json"
            fp = engine_fingerprint(provider, api_mode, api_model)
            cached = load_ocr_artifact(ocr_path, sha, fp)
            if cached is not None:
                skipped += 1
                # 阈值改了但图片/引擎未变：不重跑 OCR，只按新阈值刷新判定字段
                changed = cached.min_confidence != min_conf
                cached.min_confidence = min_conf
                # ---- 第二意见复核（幂等）+ 低置信翻案（与 _ocr_artifact_for 同一套）----
                # 仅在有变更时写盘（幂等：mtime 不动）
                if enrich_ocr_artifact(cached, img, min_confidence=min_conf,
                                       cross_threshold=cross_threshold,
                                       enabled=second_opinion_on, pp_python=pp_python,
                                       pp_pythonpath=pp_pythonpath, pp_base=pp_base):
                    changed = True
                conf_sources[cached.confidence_source or "?"] += 1
                if changed:
                    save_ocr_artifact(ocr_path, cached, image_ref=f"assets/images/{img.name}")
                continue
            # **人工锁定优先于引擎指纹**：有审评记录也不重跑引擎（换模型/提示词后同样跳过）
            rev = get_ocr_review(self.app_cfg, sha) if self.app_cfg is not None else None
            if rev:
                art = build_ocr_artifact(img, sha, OcrResult(
                    text=rev["final_text"], confidence=1.0, confidence_source="manual",
                    anomaly=""), provider, api_mode, api_model, min_conf)
                save_ocr_artifact(ocr_path, art, image_ref=f"assets/images/{img.name}")
                skipped += 1
                conf_sources["manual"] += 1
                print(f"[sources:{self.id}] 图片 {img.name} 使用人工锁定审评文本"
                      f"（decision={rev['decision']}，跳过引擎重跑）", flush=True)
                continue
            result = None
            while True:
                try:
                    result = ocr_image_detail(img, provider, api_base=api_base,
                                              api_key=api_key, model=api_model, mode=api_mode,
                                              timeout=ocr_timeout, max_tokens=max_tokens,
                                              temperature=temperature, prompt=prompt)
                    break
                except OcrApiError as e:
                    print(f"[sources:{self.id}] OCR API 失败: {e}", flush=True)
                    if not asked:
                        asked = True
                        if self._ask_local_ocr():
                            provider = "paddle"
                            fp = engine_fingerprint(provider, api_mode, api_model)
                            continue  # 换本地重试当前图
                    provider = "none"
                    break
                except OcrUnavailable as e:
                    print(f"[sources:{self.id}] OCR 不可用（{e}）——跳过 OCR", flush=True)
                    provider = "none"
                    break
            if provider == "none":
                print(f"[sources:{self.id}] 跳过 OCR（图片 {len(list(images.iterdir()))} 张，"
                      f"已处理 {processed}）。可配置 ocr_provider: paddle 或 api + ocr_api_base")
                break
            if result is None:
                failed += 1
                continue
            art = build_ocr_artifact(img, sha, result, provider, api_mode, api_model, min_conf)
            save_ocr_artifact(ocr_path, art, image_ref=f"assets/images/{img.name}")
            # 新跑结果同样走第二意见复核 + 低置信翻案（有变更即回写）
            enrich_ocr_artifact(art, img, min_confidence=min_conf,
                                cross_threshold=cross_threshold, enabled=second_opinion_on,
                                pp_python=pp_python, pp_pythonpath=pp_pythonpath,
                                pp_base=pp_base,
                                save=lambda a: save_ocr_artifact(
                                    ocr_path, a, image_ref=f"assets/images/{img.name}"))
            conf_sources[art.confidence_source or "?"] += 1
            if art.review_reason:
                review += 1
                print(f"[sources:{self.id}] 图片 {img.name} OCR 需人工复核"
                      f"（reason={art.review_reason} conf={art.confidence}）——不进正文", flush=True)
            processed += 1
        total = len(list(images.iterdir()))
        dist = " ".join(f"{k}={v}" for k, v in sorted(conf_sources.items())) or "无"
        print(f"[sources:{self.id}] OCR 完成：新增 {processed}，跳过（幂等）{skipped}，"
              f"失败 {failed}，待人工复核 {review}（图片 {total} 张；指纹 fp={fp}；"
              f"置信度来源分布 {dist}）——旧产物 model=自报/p2 前实现，logprobs=p3 起的"
              f"新实现；全部是 model/无 logprobs 却应重算时，先确认部署代码含"
              f" _OCR_PROMPT_VERSION=3")
        return []


# Excel 结构页 sheet 名（封面/前言/目录/版权类）——不是知识内容：
# 进正文会让 body 开头变成"版权所有 ©…"（审核页标题观感受污染）、sheet 名混进标签提取。
