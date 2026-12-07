"""BaseSource：全部来源的抽象基类（配置/资产/OCR 通用件 + pull/canonicalize 契约）。"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Optional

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


class BaseSource(ABC):
    type: str = "base"
    # 文件型来源的文档种类声明（见 doc_kinds.py）；非文件型来源为 None
    kind: Optional[DocKind] = None
    # 回退到资产层时附加的说明（各来源特有，如 md 的"图片相对路径已失锚"）
    FALLBACK_NOTE: str = ""
    # 来源配置键声明（key → 一句话说明）：**配置契约的唯一权威**。子类必须声明
    # 自己认识的全部键（SourceCfg 是 extra=allow 的自由字典，拼错的键会静默无效——
    # 构造时按本表告警）。通用键（id/type/enabled/deletion_policy + raw_dir/
    # checkpoint_file）不属于 extra，无需声明。空表 = 未声明（不校验）。
    CONFIG_KEYS: ClassVar[dict[str, str]] = {}

    def __init__(self, cfg: SourceCfg, project_root: Path = PROJECT_ROOT,
                 app_cfg: Optional["AppConfig"] = None):
        self.cfg = cfg
        self.id = cfg.id
        self.project_root = project_root
        self.app_cfg = app_cfg  # 提供后路径经 AppConfig.resolve（支持 VLLM_KB_DATA_ROOT 重定向）
        self._warn_unknown_config_keys()

    def _warn_unknown_config_keys(self) -> None:
        """配置键声明校验（软告警不报错）：extra 字典里出现未声明键 → 可能拼写错误。"""
        if not self.CONFIG_KEYS:
            return
        unknown = sorted(k for k in (self.cfg.model_extra or {}) if k not in self.CONFIG_KEYS)
        if unknown:
            print(f"[sources:{self.id}] ⚠️ 配置键 {unknown} 不是 {self.type} 来源的已知参数"
                  f"（已知: {sorted(self.CONFIG_KEYS)}）——可能是拼写错误，请核对 config.json")

    def resolve(self, p: str | Path) -> Path:
        """路径解析：优先 AppConfig.resolve（VLLM_KB_DATA_ROOT 重定向 + data_root），
        否则按 project_root 相对解析。绝对路径原样返回。"""
        path = Path(p)
        if path.is_absolute():
            return path
        if self.app_cfg is not None:
            return self.app_cfg.resolve(str(path))
        return self.project_root / path

    @property
    def raw_dir(self) -> Path:
        """该来源原始数据的独立目录（默认 data/raw/{source_id}）。"""
        return self.resolve(self.cfg.get("raw_dir", f"data/raw/{self.id}"))

    def _ocr_settings(self):
        """OCR 配置（取自 image source 的 ocr_* 字段，与审核工作台/请求期端点同源）。

        无 app_cfg（纯解析测试）或无 image source → None。
        """
        if self.app_cfg is None:
            return None
        from ..ocr import ocr_config_from_cfg

        return ocr_config_from_cfg(self.app_cfg)

    def _ocr_fingerprint(self) -> str:
        """当前 OCR 引擎指纹（无 OCR 配置 → "none"）——**纳入含图文档的解析缓存幂等键**。

        2026-10 缺口：`_OCR_PROMPT_VERSION` 升级只让 ImageSource / md 图片重算——
        **pdf/word/html 的 extract.json 缓存**（sha256+schema 幂等）命中时直接复用旧
        evidence，`_ocr_artifact_for` 不被调用，内嵌图 OCR 永不重跑。把指纹写进缓存
        键后：提示词/模型/模式升级 → 缓存 miss → 重解析并重跑 OCR（canonical 更新 →
        ingest 增量生效）。**升级后首次构建全量重解析一次**（含无图文档，一次性成本）。
        """
        try:
            oc = self._ocr_settings()
        except Exception:
            oc = None
        if oc is None or oc.provider in ("none", ""):
            return "none"
        from ..ocr import engine_fingerprint

        return engine_fingerprint(oc.provider, oc.mode, oc.model)

    def _ocr_artifact_for(self, asset_path: Path, sha: str,
                          image_ref: str) -> tuple[Optional[dict], str]:
        """对已资产化的图片做 OCR（ocr.json 为幂等缓存），返回 (evidence.ocr 摘要, 正文注入后缀)。

        - **高置信**（无自报异常且 ≥ `ocr_min_confidence`）→ 返回注入后缀，调用方拼到占位符后
          （文本随正文进 FTS + 向量）；
        - 低置信 / 自报异常 → 返回摘要但**注入后缀为空**（只留签名线索 + 审核队列）；
        - OCR 不可用 / 未配置 / `ask` 且无 API → (None, "")，导入不受阻。

        provider=ask 且无 ocr_api_base 时**不在此交互询问**（询问由 ImageSource 统一做一次），
        此时本次构建不注入正文——本地 OCR 产出缓存后，下次构建即生效。
        """
        from ..ocr import (OcrApiError, OcrResult, OcrUnavailable, build_ocr_artifact,
                          engine_fingerprint, load_ocr_artifact, ocr_image_detail,
                          save_ocr_artifact)
        from ..review import get_ocr_review

        oc = self._ocr_settings()
        if oc is None or oc.provider == "none":
            return None, ""
        provider = oc.provider
        if provider == "ask":
            if not oc.api_base:
                return None, ""
            provider = "api"
        cache = self.resolve("data/parsed/images") / f"{asset_path.stem}.ocr.json"
        fp = engine_fingerprint(provider, oc.mode, oc.model)
        art = load_ocr_artifact(cache, sha, fp)
        if art is None:
            # **人工锁定优先于引擎指纹**：有审评记录（换模型/提示词后缓存 miss）也不
            # 重跑引擎——直接以锁定文本构造产物并写缓存（删除审评项才恢复重跑）
            rev = get_ocr_review(self.app_cfg, sha) if self.app_cfg is not None else None
            if rev:
                art = build_ocr_artifact(asset_path, sha, OcrResult(
                    text=rev["final_text"], confidence=1.0, confidence_source="manual",
                    anomaly=""), provider, oc.mode, oc.model, oc.min_confidence)
                save_ocr_artifact(cache, art, image_ref=image_ref)
                print(f"[sources:{self.id}] 图片 {asset_path.name} 使用人工锁定审评文本"
                      f"（decision={rev['decision']}，跳过引擎重跑）", flush=True)
            else:
                try:
                    res = ocr_image_detail(asset_path, provider, api_base=oc.api_base,
                                           api_key=oc.api_key, model=oc.model, mode=oc.mode,
                                           timeout=oc.timeout, max_tokens=oc.max_tokens,
                                           temperature=oc.temperature, prompt=oc.prompt)
                except (OcrApiError, OcrUnavailable) as e:
                    print(f"[sources:{self.id}] 图片 OCR 失败（{asset_path.name}）：{e}", flush=True)
                    return None, ""
                art = build_ocr_artifact(asset_path, sha, res, provider, oc.mode, oc.model,
                                         oc.min_confidence)
                save_ocr_artifact(cache, art, image_ref=image_ref)
        else:
            # 阈值即时生效（不进引擎指纹：调阈值只重判定，不重跑 OCR）
            art.min_confidence = oc.min_confidence
        # ---- 双引擎第二意见（PP 全量复核，幂等缓存；失败不阻塞）+ 低置信翻案 ----
        # 结构类 anomaly（truncated 等）不翻案（文本完整性问题 PP 弥补不了）；
        # 高置信不受影响（PP 不审 layout，对版面取舍有系统性分歧误报）。
        from ..ocr import enrich_ocr_artifact

        enrich_ocr_artifact(art, asset_path, min_confidence=oc.min_confidence,
                            cross_threshold=oc.cross_threshold, enabled=oc.second_opinion,
                            pp_python=oc.pp_python, pp_pythonpath=oc.pp_pythonpath,
                            pp_base=oc.pp_base,
                            save=lambda a, image_ref=image_ref: save_ocr_artifact(
                                cache, a, image_ref=image_ref))
        if art.high_confidence and art.text.strip():
            return art.evidence(), (f"\n图片文字（OCR 置信度 {art.confidence:.2f}）:\n"
                                    f"{art.text.strip()}")
        return art.evidence(), ""

    # ---------- 正文图片收集（md/html 通用：资产化 + 不透明占位 + OCR 注入） ----------

    def _resolve_images(self, md_path: Path, text: str, *,
                        assets_only: bool = False) -> tuple[str, list[dict], list[tuple]]:
        """扫描正文图片引用：本地/base64 资产化（**不透明占位**替换引用，原引用只进 evidence）；
        URL 引用标记 remote（V1 不下载）；解析失败标记 unresolved。
        返回 (占位化后的 body, evidence 列表, 新增资产 [(rel, sha, "image", size)])。

        形态解析与代码感知在 `md_images.py`：行内（含空格/尖括号/括号/跨行）、引用式
        （含定义行去路径）、HTML `<img>` 均支持；**任何未识别或未闭合的图片语法也一律占位**，
        保证"正文与 canonical 不含服务器路径"对任意输入都成立。
        md 与 html 来源共用（html 的 src 由 html_convert 原样保留后交到这里）。

        assets_only=True（imports 缺失的回退模式）：相对路径基准 assets/<kind> 是**扁平副本**，
        原相对结构已丢失——先按文档同目录找，未命中再按**文件名**到 assets/images 尽力反查；
        仍未命中的照常占位（不记 source_ref），所以回退模式同样不泄漏路径。

        安全约束：正文与 canonical **不含任何服务器路径**——evidence 只记 asset_id/sha256
        （管理员侧经 asset_registry 映射回文件），unresolved 不保留原文引用（可能是路径形态）。

        **图片 OCR 文本注入**：本地/base64 图片资产化后立即走 OCR（ocr.json 幂等缓存）；
        高置信文本追加在占位符之后随正文进 FTS + 向量，低置信/自报异常不注入（只留签名线索）。
        """
        from ..md_images import rewrite_images

        evidence: list[dict] = []
        registered: list[tuple] = []
        images_dir = self.resolve("data/assets/images")

        def _reg(rel: str, sha: str, path: Path) -> None:
            """登记图片资产（审核侧反查路径/预览；不进 canonical）。"""
            registered.append(_asset_entry(rel, sha, "image", path))

        def resolve(ref) -> str:
            alt = ref.alt or ""
            placeholder = f"[图片:{alt}]" if alt.strip() else "[图片]"
            dest = (ref.dest or "").strip()
            ev: dict = {"kind": "unresolved", "ocr": None}
            if not dest:
                evidence.append(ev)
                return placeholder
            if dest.startswith(("http://", "https://")):
                ev = {"kind": "remote", "source_ref": dest, "ocr": None}
                evidence.append(ev)
                return placeholder
            if dest.startswith("data:"):
                bm = _BASE64_IMG_RE.match(dest)
                if not bm:
                    evidence.append(ev)
                    return placeholder
                ext = _IMG_EXT.get(bm.group(1).lower(), "png")
                try:
                    data = base64.b64decode(bm.group(2))
                except Exception:
                    evidence.append(ev)
                    return placeholder
                if _is_decorative_image(data):  # 1x1 埋点/装饰图：不进正文/资产
                    evidence.append({"kind": "decorative", "ocr": None})
                    return ""
                b64_sha = hashlib.sha256(data).hexdigest()
                # 内容寻址命名：同图只落一份（跨文档自动去重），且不含文档文件名 → 同名文档也不撞
                name = f"img_{b64_sha[:16]}.{ext}"
                target = images_dir / name
                if not target.is_file() or _sha256(target) != b64_sha:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                sha = b64_sha
                ev.update({"kind": "base64", "asset_id": sha[:16], "sha256": sha})
                _reg(f"assets/images/{name}", sha, target)
                ocr_ev, inject = self._ocr_artifact_for(target, sha, f"assets/images/{name}")
                if ocr_ev is not None:
                    ev["ocr"] = ocr_ev
                evidence.append(ev)
                return placeholder + inject
            # 本地路径（file:// 剥前缀；相对路径以文档所在目录为基准）
            local = dest[len("file://"):] if dest.startswith("file://") else dest
            p = Path(local)
            if not p.is_absolute():
                p = md_path.parent / p
            try:
                p = p.resolve()
            except OSError:
                evidence.append(ev)
                return placeholder
            if not p.is_file() and assets_only:
                # 回退模式：相对结构已丢失，按文件名到资产层尽力反查（命中即视为该图）
                cand = images_dir / Path(local).name
                if cand.is_file():
                    p = cand.resolve()
            if not p.is_file():   # 目录/不存在一律 unresolved（不记 source_ref，避免路径形态进库）
                evidence.append(ev)
                return placeholder
            try:
                if _is_decorative_image(p.read_bytes()):  # 内容级：1x1 埋点/装饰图
                    evidence.append({"kind": "decorative", "ocr": None})
                    return ""
            except OSError:
                pass  # 读取失败按正常图处理，后续资产化自会报错
            # 资产化目标 = 写入时的绝对路径（**不能**再 resolve(rel)）——rel 形如
            # assets/images/x.png，未设 VLLM_KB_DATA_ROOT 时 resolve() 按 PROJECT_ROOT
            # 拼接会丢掉 data/ 一层（业务实测：写入 data/assets/…、OCR 读 assets/…，
            # 大量"图片不存在"报错且 asset_registry 登记坏路径）；设了 DATA_ROOT 时
            # 恰好剥前缀自洽，测试环境全设了 DATA_ROOT 故此前未暴露。
            assets_root = self.resolve("data/assets")
            rel, sha, _ = _copy_asset(p, assets_root, "images")
            img_path = assets_root / "images" / Path(rel).name
            ev.update({"kind": "local", "asset_id": sha[:16], "sha256": sha})
            _reg(rel, sha, img_path)
            ocr_ev, inject = self._ocr_artifact_for(img_path, sha, rel)
            if ocr_ev is not None:
                ev["ocr"] = ocr_ev
            evidence.append(ev)
            return placeholder + inject

        body, _refs = rewrite_images(text, resolve)
        return body, evidence, registered

    def _materialize_doc_asset(self, p: Path, sha: Optional[str] = None) -> tuple:
        """把**文档原件**复制进资产层并返回 asset_registry 条目。

        `canonicalize()` 也落资产层：`scripts/build_canonical.py` 与 `--skip-pull` 只跑
        canonicalize，不落盘就会断掉 `asset_id → asset_registry.rel_path` 这条链
        （审核台「文档管理」拿不到原件、无法预览/下载，只能看到一个 sha）。这与
        "canonicalize 已把内嵌图片落资产层"是同一套约定，不引入新的副作用——
        `_copy_asset` 幂等，与 `pull()` 重复执行不会多出副本。
        """
        rel, sha_out, _copied = _copy_asset(p, self.resolve("data/assets"),
                                            self.kind.asset_sub, sha)
        return _asset_entry(rel, sha_out, self.kind.source_type, self.resolve(rel))

    def _register_asset_mappings(self, items: list[tuple]) -> None:
        """注册资产到审核侧 asset_registry（管理员路径映射；不进 canonical/检索库）。

        items: [(assets相对路径, sha256, source_type[, size])]。app_cfg 缺失（纯解析测试）时跳过。
        幂等 upsert（批量单连接）；失败仅提示，不影响入库。
        """
        if self.app_cfg is None or not items:
            return
        try:
            from ..review import register_assets

            db = self.app_cfg.resolve(self.app_cfg.storage.review_path)
            register_assets(db, items)
        except Exception as e:
            print(f"[sources:{self.id}] asset_registry 注册失败（不影响入库）: {e}")

    # ---------------- 内部数据脱敏（config.sanitize 控制启用范围） ----------------

    # 默认启用脱敏的业务来源（github 公开数据不脱敏；PDF 手册默认不启用，config 加 "pdf" 即开）
    DEFAULT_SANITIZE_SOURCES = ("excel", "html", "markdown", "word")

    def sanitize_enabled(self) -> bool:
        """该来源是否启用脱敏（config.sanitize.sources 控制；None=默认业务来源，[]=全关）。"""
        if self.app_cfg is None:
            return self.type in self.DEFAULT_SANITIZE_SOURCES
        cfg_sources = self.app_cfg.sanitize.sources
        if cfg_sources is None:
            return self.type in self.DEFAULT_SANITIZE_SOURCES
        return self.type in cfg_sources

    def sanitize_params(self) -> tuple[bool, Optional[list], Optional[list]]:
        """返回 (enabled, keep_paths, keep_ips)。

        - enabled=False：该来源未启用脱敏，调用方应**跳过** sanitize（原文入库）；
        - enabled=True：keep_paths/keep_ips 为 None=默认白名单、[]=全脱敏
          （app_cfg 缺失时用默认白名单脱敏，但不写日志）。
        """
        if not self.sanitize_enabled():
            return False, None, None
        if self.app_cfg is None:
            return True, None, None
        return True, self.app_cfg.sanitize.keep_paths, self.app_cfg.sanitize.keep_ips

    def save_sanitize_log(self, collector: Optional[dict]) -> None:
        """把被脱敏命中的 IP/路径落盘维护文件（data/sanitize_log.json，幂等合并，不进库）。"""
        if not collector or self.app_cfg is None:
            return
        try:
            from ..sanitize import save_sanitize_log

            save_sanitize_log(self.app_cfg, collector)
        except Exception as e:
            print(f"[sources:{self.id}] sanitize_log 写入失败（不影响入库）: {e}")

    @abstractmethod
    def pull(self, limit: Optional[int] = None, since: Optional[str] = None) -> int:
        """把原始数据拉取/导入到 raw_dir（幂等、断点续传），返回本次新增条数。

        limit：本次拉取条数上限。仅网络型来源生效（如 GitHub 的 max_issues）；
        文件型来源忽略（导入目录天然全量，无需截断）。
        since：增量窗口起点显式覆盖（ISO8601）。仅网络型增量生效（水位线修复/
        历史补采）；文件型来源忽略。pipeline 单入口对所有来源统一传这两个参数。
        """

    # ---------- 拉取能力（增量 / 补差 / 单条补拉）----------
    # 契约：这是**能力**而非类型——pipeline 按调用意图直接调用，不再 isinstance 分支。
    # 默认实现 = 全量重扫（self.pull）：文件型来源的增量语义就是"重扫导入目录"
    # （幂等便宜，保持旧行为：maintain update 时文件源照常刷新资产层）；
    # 网络型来源（GitHub）覆写为真正的时间窗增量 / 补差 / REST 单条。

    def pull_incremental(self, limit: Optional[int] = None,
                         since: Optional[str] = None) -> int:
        """增量拉取：只拉上次之后的新增/变化。默认 = 全量重扫（since 转发，
        文件型忽略）。网络型来源覆写为真正的时间窗增量。"""
        return self.pull(limit, since=since)

    def pull_missing(self, limit: Optional[int] = None) -> int:
        """补差拉取：从头枚举，只拉缺失条目。默认 = 全量重扫。"""
        return self.pull(limit)

    def pull_quick(self, limit: Optional[int] = None,
                   since: Optional[str] = None) -> int:
        """快速补采修饰（网络型：本次走查切大页传输加速，如 REST 窗口切 graphql）。
        默认 = 常规拉取（文件型无传输概念，导入目录本就快）。"""
        return self.pull(limit, since=since)

    def pull_numbers(self, numbers: list[int], force: bool = False,
                     limit: Optional[int] = None) -> int:
        """按编号单条补拉（REST，无需 GraphQL token）。默认 = 全量重扫
        （文件型无编号概念，保持旧 pipeline 行为：照常重扫资产层）。"""
        return self.pull(limit)

    @abstractmethod
    def canonicalize(self) -> list[KbDocument]:
        """从 raw_dir 再生 canonical 文档（确定性、可重放）。"""
