"""FileSource：文件型来源中间层（markdown / pdf / excel / word / html）。

收敛六份逐字重复的样板：`kind` 声明、导入目录、资产/parsed 目录、统一的
pull()（发现 → 资产层复制 → 登记）。子类只保留差异（解析逻辑、特有配置、
日志名词、旧格式提示）。

职责边界：
- 文件"发现"分两层：**pull 的采集发现**在这里（目录递归 / 单文件，按 kind.patterns）；
  **canonicalize 的文档发现**走 `source_files.discover`（经 `_discover_for` 装配，
  带版本族收敛 / 同名消歧）——见 doc_kinds.py 的接缝说明；
- ImageSource 不继承本类（它不产文档、没有导入目录，是 OCR 能力源不是文档源）。
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Optional

from ..config import PROJECT_ROOT, SourceCfg
from ..doc_kinds import DocKind
from .base import BaseSource
from .common import _asset_entry, _copy_asset

if TYPE_CHECKING:  # 仅类型标注用，避免循环导入
    from ..config import AppConfig


class FileSource(BaseSource):
    """文件型来源基类：导入目录 → 资产层 → 解析。

    子类必填类属性：
    - `kind`：`doc_kinds.BY_SOURCE[...]` 声明表条目（source_type/资产子目录/后缀）；
    - `pull_noun`：日志名词（md/pdf/excel/word/html）；
    - `parsed_subdir`：解析产物子目录（`data/parsed/<sub>`）；无解析产物的来源留空，
      此时调用 `_parsed_dir()` 会显式报错（而不是静默建目录）。
    """

    kind: ClassVar[DocKind]
    pull_noun: ClassVar[str] = ""
    parsed_subdir: ClassVar[str] = ""
    # 配置键契约（未知键在构造时告警；说明文案同时是文档）
    CONFIG_KEYS: ClassVar[dict[str, str]] = {"path": "导入目录或单文件路径（默认 data/imports/{id}）"}

    def __init__(self, cfg: SourceCfg, project_root: Path = PROJECT_ROOT,
                 app_cfg: Optional["AppConfig"] = None):
        super().__init__(cfg, project_root, app_cfg=app_cfg)
        if self.kind is None:  # 子类未声明声明表条目
            raise TypeError(f"{type(self).__name__} 缺少 kind（doc_kinds.BY_SOURCE 条目）")
        self.import_dir = self.resolve(self.cfg.get("path", f"data/imports/{self.id}"))

    # ---------- 布局 ----------

    def _assets_dir(self) -> Path:
        return self.resolve(f"data/assets/{self.kind.asset_sub}")

    def _parsed_dir(self) -> Path:
        if not self.parsed_subdir:
            raise NotImplementedError(
                f"{type(self).__name__} 未声明 parsed_subdir（无解析产物的来源不应调用）")
        return self.resolve(f"data/parsed/{self.parsed_subdir}")

    # ---------- 采集 ----------

    def _pull_files(self) -> list[Path]:
        """导入路径下的本类文件（path 可为文件或目录；目录按 kind.patterns 递归）。"""
        p = self.import_dir
        if p.is_dir():
            out: list[Path] = []
            for pat in self.kind.patterns:
                out.extend(sorted(p.rglob(pat)))
            return out
        if p.is_file() and p.suffix.lower() in self.kind.suffixes:
            return [p]
        return []

    def _empty_hint(self) -> str:
        """导入路径无本类文件时的指向性提示（默认无；Word/Html 覆写为旧格式提示）。"""
        return ""

    def pull(self, limit: Optional[int] = None, since: Optional[str] = None) -> int:
        """统一采集：发现 → 资产层复制（幂等）→ 登记。返回新增条数。

        limit / since 忽略——文件型来源的导入目录天然全量，且采集范围由目录内容
        决定（这是基类契约的一部分：pipeline 对所有来源统一传这两个参数，文件型
        显式收下不使用）。

        资产层（data/assets/{kind.asset_sub}）不可变、按 sha256 判重——文件内容未变
        时不重复复制；登记进 asset_registry 供审核台预览反查。
        """
        if not self.import_dir.exists():
            print(f"[sources:{self.id}] 导入目录不存在: {self.import_dir}")
            return 0
        files = self._pull_files()
        if not files:
            print(f"[sources:{self.id}] 导入路径无 {self.pull_noun} 文件: {self.import_dir}"
                  f"{self._empty_hint()}")
            return 0
        added = 0
        registered: list[tuple] = []
        for f in files:
            rel, sha, copied = _copy_asset(f, self.resolve("data/assets"),
                                           self.kind.asset_sub)
            registered.append(_asset_entry(rel, sha, self.kind.source_type,
                                           self.resolve(rel)))
            if copied:
                added += 1
        self._register_asset_mappings(registered)
        print(f"[sources:{self.id}] 资产层扫描完成（新增 {added} 个 {self.pull_noun}）")
        return added
