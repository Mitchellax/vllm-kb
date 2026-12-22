"""数据源抽象层：所有来源（github / gitcode / markdown / pdf / word / excel / html / image）实现统一接口。

接口约定（新来源只需实现这两个方法 + 注册 type）：
    pull() -> int                     把原始数据拉取/导入到 raw_dir（幂等、可续传），返回新增条数
    canonicalize() -> list[KbDocument] 从原始数据再生 canonical 文档（确定性、可重放）

布局约定：
    - 原始数据按来源分目录存储：data/raw/{source_id}/...（不同来源互不干扰）；
    - 二进制/文本资产（PDF/Markdown/图片原件）统一存 data/assets/{sub}/（不可变，sha256 记录）；
    - 解析产物（Markdown 正文、结构化表格 JSON、OCR 结果）存 data/parsed/{sub}/（可重跑）；
    - canonical 统一单文件（storage.canonical_file），不按来源拆分；
    - doc 的唯一标识（source_id）由来源自己保证跨来源不冲突（github/gitcode 源用 repo 命名空间）。

新增来源类型：继承 BaseSource + 注册到 _REGISTRY，即可接入全链路
（canonical 合并 -> 分块 -> 嵌入 -> 图/向量 -> 置信度 -> 检索），无需改动其他模块。

**文件型来源**（pdf / markdown / word / excel / html 这类"一个文件一篇文档"的来源）
继承 `FileSource` 中间层（kind 声明 / import_dir / 资产与 parsed 目录 / 统一 pull），
另有一层接缝：
- 文档种类的知识（`source_type` / 资产子目录 / source_id 前缀 / 后缀 / 分块策略）统一声明在
  `doc_kinds.py`，**不要在各来源类里再散落一份**；
- 文件发现 / 版本族收敛 / 同名消歧 / 身份构造统一走 `source_files.discover`
  （经 `_discover_for` 装配），**不要在来源类里自己 glob**。

模块布局（2026-12 拆包自单一 sources.py；对外导入路径 `vllm_kb.sources` 不变）：
    base.py        BaseSource 抽象基类
    common.py      跨来源共享件（资产缓存/复制、发现装配、标题策略、提取 schema 位）
    file_base.py   FileSource 文件型中间层
    github.py / gitcode.py / markdown.py / pdf.py / excel.py / word.py / html.py / image.py  各适配器
    word_parser.py Word OOXML 纯函数解析器
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..config import PROJECT_ROOT, SourceCfg

if TYPE_CHECKING:  # 仅类型标注用，避免循环导入
    from ..config import AppConfig

# ---- 共享件（保留原模块级名字的导入路径：tests/脚本直接引用）----
from .common import (  # noqa: F401
    _BASE64_IMG_RE,
    _DECORATIVE_MAX_DIM,
    _IMG_EXT,
    _PDF_EXTRACT_SCHEMA,
    _WORD_EXTRACT_SCHEMA,
    _asset_entry,
    _copy_asset,
    _discover_for,
    _image_dimensions,
    _is_decorative_image,
    _load_sha_cache,
    _sha256,
    _sha_cache_file,
    _stem_title,
    save_sha_cache,
)

# ---- 抽象基类与适配器 ----
from .base import BaseSource  # noqa: F401
from .file_base import FileSource  # noqa: F401
from .github import GithubSource  # noqa: F401
from .gitcode import GitcodeSource  # noqa: F401
from .markdown import MarkdownSource  # noqa: F401
from .pdf import PdfSource  # noqa: F401
from .excel import ExcelSource  # noqa: F401
from .word import WordSource  # noqa: F401
from .html import HtmlSource  # noqa: F401
from .image import ImageSource  # noqa: F401

# ---- Word 解析辅助（tests 直接引用的模块级名字保持不变）----
from .word_parser import (  # noqa: F401
    _CFB_MAGIC,
    _iter_docx_blocks,
    _redact_paths,
    _word_alt_text,
    _word_bad_file_reason,
    _word_heading_level,
    _word_image_entry,
    _word_image_ext,
    _word_images_in,
    _word_img_placeholder,
    _word_inline_text,
    _word_list_prefix,
    _word_outline_level,
    _word_paragraph_text,
    _word_walk,
)

# ---- 注册表工厂 ----
_REGISTRY: dict[str, type[BaseSource]] = {
    "github": GithubSource,
    "gitcode": GitcodeSource,
    "markdown": MarkdownSource,
    "pdf": PdfSource,
    "image": ImageSource,
    "excel": ExcelSource,
    "word": WordSource,
    "html": HtmlSource,
}


def register_source(source_type: str, cls: type[BaseSource]) -> None:
    """注册新的来源类型（第三方 adapter 接入点）。

    **文件型**来源还应：① 在 `doc_kinds.KINDS` 里声明种类；② 设 `cls.kind` 指向它。
    两处不一致会被 `tests/test_doc_kinds.py` 的护栏测试拦住。
    """
    _REGISTRY[source_type] = cls


def create_source(cfg: SourceCfg, project_root: Path = PROJECT_ROOT,
                  app_cfg: Optional["AppConfig"] = None) -> BaseSource:
    cls = _REGISTRY.get(cfg.type)
    if cls is None:
        raise ValueError(f"未知数据源类型: {cfg.type}（已注册: {sorted(_REGISTRY)}）")
    return cls(cfg, project_root, app_cfg=app_cfg)


def build_sources(app_cfg: "AppConfig", project_root: Path = PROJECT_ROOT) -> list[BaseSource]:
    """按配置构建生效的数据源列表（跳过 enabled=false 与未注册类型，并提示）。"""
    sources: list[BaseSource] = []
    for sc in app_cfg.effective_sources():
        if not sc.enabled:
            print(f"[sources] 来源 {sc.id} ({sc.type}) 已禁用（enabled=false），跳过")
            continue
        try:
            sources.append(create_source(sc, project_root, app_cfg=app_cfg))
        except ValueError as e:
            print(f"[warn] 跳过来源 {sc.id}: {e}")
    if not sources:
        print("[sources] 没有生效的数据源（请在 config.json 配置 sources）")
    return sources
