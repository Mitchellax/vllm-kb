"""组件配套关系矩阵 + 组件查询解析。

配套矩阵（默认 data/compatibility/vllm-ascend.json）：以 vllm-ascend 版本为主键，
记录配套的 vllm / cann / pytorch / pytorch-ascend / npu-driver 版本；新镜像另带
build-info 通用 components（mooncake/memfabric/flash_*/deep_* 等）、平台差异
platforms 与来源 evidence（旧矩阵无这些字段时留空，旧查询保持兼容）。
- 来源：quay.io ascend/vllm-ascend 镜像 build history（scripts/fetch_quay_tags.py 辅助），
  或人工核对后手工填写（脚本无法解析时）；
- 只管理正式版与 rc 版；nightly 与 "-release"（branch 镜像）不维护；
- 查询时按 "组件:版本" 反向查配套（expand），把其他组件文档的版本权重关联进来。

查询格式："vllm-ascend:0.18.0 GLM5.1 PD分离P节点挂死"
    -> component="vllm-ascend", version="0.18.0", rest="GLM5.1 PD分离P节点挂死"（语义检索词）
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from .components import COMPONENTS
from .confidence import parse_version, version_distance


# 组件别名组：旧固定列（vllm-ascend/pytorch-ascend/pytorch/npu-driver）与
# build-info 规范组件名（vllm_ascend/torch_npu/torch/npu_driver）互通。
_COMPONENT_ALIAS_GROUPS = (
    ("vllm-ascend", "vllm_ascend"),
    ("pytorch-ascend", "pytorch_ascend", "torch_npu", "torch-npu", "framework_pt_adapter"),
    ("pytorch", "torch"),
    ("npu-driver", "npu_driver"),
    ("triton-ascend", "triton_ascend"),
)
_COMPONENT_ALIASES: dict[str, tuple[str, ...]] = {}
for _group in _COMPONENT_ALIAS_GROUPS:
    for _name in _group:
        _COMPONENT_ALIASES[_name] = tuple(x for x in _group if x != _name)

_LEGACY_FIELD_BY_COMPONENT = {
    "vllm-ascend": "vllm_ascend",
    "vllm_ascend": "vllm_ascend",
    "vllm": "vllm",
    "cann": "cann",
    "pytorch": "pytorch",
    "torch": "pytorch",
    "pytorch-ascend": "pytorch_ascend",
    "pytorch_ascend": "pytorch_ascend",
    "torch_npu": "pytorch_ascend",
    "torch-npu": "pytorch_ascend",
    "framework_pt_adapter": "pytorch_ascend",
    "npu-driver": "npu_driver",
    "npu_driver": "npu_driver",
}


def _component_group(component: str) -> set[str]:
    for group in _COMPONENT_ALIAS_GROUPS:
        if component in group:
            return set(group)
    return {component}


def _normalize_component_version(version: str) -> str:
    """反查用的宽松规范化：去 +local、去 v 前缀、小写（get 仍保持旧精确语义）。"""
    s = re.sub(r"\+.*$", "", str(version or "").strip())
    return s.lstrip("vV").lower()


class CompanionRow(BaseModel):
    """一行配套：vllm-ascend 版本 -> 其余组件配套版本。

    JSON 键使用组件名（含连字符，如 "vllm-ascend"），通过 alias 映射到字段。
    source 记录来源（自动匹配 / 人工），便于核对。

    commit 溯源字段（回答"这个镜像对应哪个 commit"）：
    - image_created：镜像最后推送时间（ISO-8601 UTC）；
    - vllm_commit / vllm_commit_date：镜像锁定的 vllm 代码 commit 与其日期
      （官方仓镜像按 tag 解析；fork 行改用 vllm_sha + vllm_commit_date）；
    - vllm_repo / vllm_ref / vllm_base / vllm_sha / image_digest：fork 行（0day
      开发分支镜像）的仓/分支/基线/锁定 commit/镜像 digest。
    """

    model_config = ConfigDict(populate_by_name=True)

    vllm_ascend: str = Field(default="", alias="vllm-ascend")
    vllm: str = ""
    cann: str = ""
    pytorch: str = ""
    pytorch_ascend: str = Field(default="", alias="pytorch-ascend")
    npu_driver: str = Field(default="", alias="npu-driver")
    notes: str = ""  # 已知问题/注意事项（可含 NPU 驱动已知问题、SOC/python 环境）
    source: str = ""  # 来源：自动(镜像env+release) / 人工 / 待人工
    # ---- commit 溯源（矩阵自动写入；旧矩阵无这些字段时留空）----
    vllm_commit: str = ""        # vllm 代码 commit（官方仓 tag 解析；fork 行同 vllm_sha）
    vllm_commit_date: str = ""   # 上述 commit 的提交日期（ISO-8601）
    # vllm-ascend 自身版本/分支/commit（0day/分支镜像；从镜像源码层或 dist-info 补齐）
    vllm_ascend_version: str = ""  # 包版本（如 0.19.1rc2.dev1265+g50e0ce608，可能受浅克隆 tag 影响）
    vllm_ascend_ref: str = ""      # 分支/ref（如 releases/v0.25.1rc）
    vllm_ascend_commit: str = ""   # vllm-ascend commit SHA
    image_created: str = ""      # 镜像最后推送时间（ISO-8601 UTC）
    vllm_repo: str = ""          # fork 仓 owner/name
    vllm_ref: str = ""           # fork 分支
    vllm_base: str = ""          # fork 基线版本
    vllm_sha: str = ""           # fork 镜像 clone 层锁定的 commit
    image_digest: str = ""       # 镜像 manifest digest（fork SHA 扫描锚）
    # ---- 多项目扩展（build-info / 平台差异 / 证据；旧矩阵无这些字段时留空）----
    components: dict[str, dict] = Field(default_factory=dict)
    platform: str = ""           # 平台标签（a2/a3/a5/310p + 可选 -openeuler）
    tag: str = ""                # 实际镜像 tag（行键为 base version）
    platforms: dict[str, dict] = Field(default_factory=dict)  # 组内逐 tag build-info 摘要
    evidence: list[str] = Field(default_factory=list)          # 来源：build-info/image history/env/release/requirements
    install_method: str = ""     # 组件安装方式（旧镜像源码构建 mooncake -> source）
    source_url: str = ""         # 源码构建来源 URL（如 Mooncake clone URL）


class CompanionMatrix:
    """配套矩阵：精确匹配 + 最近版本匹配 + 反向配套展开。"""

    def __init__(self, rows: list[CompanionRow]):
        self.rows = rows
        self.generated_at: str = ""  # 矩阵生成时间（文件顶层 generated_at）
        self._by: dict[tuple[str, str], list[CompanionRow]] = {}
        for r in rows:
            seen: set[tuple[str, str]] = set()
            # 旧固定列 + components 进主索引；platforms 仅用于反查（避免 expand 把
            # 平台专属组件当成所有平台的共同配套）。
            for comp, key in list(self._iter_versions(r)) + list(self._iter_platform_versions(r)):
                if not comp or not key or (comp, key) in seen:
                    continue
                seen.add((comp, key))
                self._by.setdefault((comp, key), []).append(r)

    @staticmethod
    def _iter_versions(r: CompanionRow):
        yield "vllm-ascend", r.vllm_ascend
        yield "vllm", r.vllm
        yield "cann", r.cann
        yield "pytorch", r.pytorch
        yield "pytorch-ascend", r.pytorch_ascend
        yield "npu-driver", r.npu_driver
        for comp, entry in (r.components or {}).items():
            if not comp:
                continue
            ver = entry.get("version") if isinstance(entry, dict) else entry
            if ver:
                yield str(comp), str(ver)

    @staticmethod
    def _iter_platform_versions(r: CompanionRow):
        """平台差异里的组件版本（仅进反查索引；expand 仍按聚合行 components）。"""
        for pentry in (r.platforms or {}).values():
            if not isinstance(pentry, dict):
                continue
            comps = pentry.get("components") or {}
            if not isinstance(comps, dict):
                continue
            for comp, entry in comps.items():
                if not comp:
                    continue
                ver = entry.get("version") if isinstance(entry, dict) else entry
                if ver:
                    yield str(comp), str(ver)

    def _versions_for(self, row: CompanionRow, component: str) -> list[str]:
        """该行中某组件的所有版本（旧固定列 + components + platforms；别名互通）。"""
        names = (component,) + _COMPONENT_ALIASES.get(component, ())
        out: list[str] = []
        for name in names:
            field = _LEGACY_FIELD_BY_COMPONENT.get(name)
            if field:
                v = getattr(row, field, "")
                if v and v not in out:
                    out.append(v)
        for name in names:
            entry = (row.components or {}).get(name)
            v = entry.get("version") if isinstance(entry, dict) else entry
            if v and str(v) not in out:
                out.append(str(v))
        for pentry in (row.platforms or {}).values():
            if not isinstance(pentry, dict):
                continue
            comps = pentry.get("components") or {}
            if not isinstance(comps, dict):
                continue
            for name in names:
                entry = comps.get(name)
                v = entry.get("version") if isinstance(entry, dict) else entry
                if v and str(v) not in out:
                    out.append(str(v))
        return out

    @classmethod
    def load(cls, path: str | Path | None) -> Optional["CompanionMatrix"]:
        """加载矩阵；文件缺失/为空返回 None（配套功能静默降级）。加载后对不完整行告警。"""
        if not path:
            return None
        p = Path(path)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data.get("rows", []) if isinstance(data, dict) else data
        if not rows:
            return None
        matrix = cls([CompanionRow.model_validate(r) for r in rows])
        if isinstance(data, dict):
            matrix.generated_at = str(data.get("generated_at") or "")
        matrix._warn_gaps()
        return matrix

    def _warn_gaps(self) -> None:
        """配套行不完整（缺 vllm/cann/pytorch/pytorch-ascend）时告警（每进程一次）。

        npu-driver(HDK) 不与镜像版本耦合（特定 HDK 有特定问题），缺失符合预期，不告警。
        组件值可来自旧固定列或 build-info 的 components（别名互通），缺 cann 等仍告警。
        """
        global _GAP_WARNED
        if _GAP_WARNED["done"]:
            return
        required = ("vllm", "cann", "pytorch", "pytorch-ascend")
        gaps: list[tuple[str, list[str]]] = []
        for r in self.rows:
            missing = [f for f in required if not self._versions_for(r, f)]
            if missing:
                gaps.append((r.vllm_ascend or r.tag or "?", missing))
        if gaps:
            sample = gaps[0]
            print(
                f"[warn] 配套矩阵 {len(gaps)}/{len(self.rows)} 行不完整"
                f"（如 {sample[0]} 缺 {', '.join(sample[1])}）："
                "运行 python scripts/build_companion_matrix.py 自动匹配，或人工补齐",
                flush=True,
            )
        _GAP_WARNED["done"] = True

    def get(self, component: str, version: str) -> list[CompanionRow]:
        """精确匹配（字符串相等，容忍 v 前缀差异；旧固定列与规范组件名别名互通）。"""
        cands = list(self._by.get((component, version), []))
        if cands:
            return cands
        # 容忍 "0.18.0" vs "v0.18.0" 之类；兼容 vllm-ascend/vllm_ascend、
        # pytorch-ascend/torch_npu、pytorch/torch 等别名
        norm = str(version or "").lstrip("vV")
        names = (component,) + _COMPONENT_ALIASES.get(component, ())
        for (comp, key), rows in self._by.items():
            if comp not in names or key.lstrip("vV") != norm:
                continue
            for row in rows:
                if row not in cands:
                    cands.append(row)
        return cands

    def lookup(self, component: str, version: str) -> list[CompanionRow]:
        """反查：返回含该组件版本的行（通用组件/平台专属组件均可；去 +local 与 v 前缀）。

        与 get 的区别：lookup 额外做宽松规范化（+local、大小写、v 前缀），用于
        "哪个镜像含 mooncake 0.3.14.post1 / deep_gemm_ascend x.y" 这类反查；
        不做 nearest 模糊匹配（模糊由 expand/nearest 负责）。
        """
        rows = self.get(component, version)
        if rows:
            return rows
        norm = _normalize_component_version(version)
        if not norm:
            return []
        out: list[CompanionRow] = []
        for row in self.rows:
            if any(_normalize_component_version(v) == norm
                   for v in self._versions_for(row, component)):
                out.append(row)
        return out

    def nearest(self, component: str, version: str, k: int = 3) -> list[CompanionRow]:
        """按版本距离取最近的 k 行（无精确匹配时的模糊配套）。"""
        tv = parse_version(version)
        if tv is None:
            return []
        scored = []
        for row in self.rows:
            dists = []
            for v in self._versions_for(row, component):
                rv = parse_version(v)
                if rv is not None:
                    dists.append(version_distance(tv, rv))
            if not dists:
                continue
            scored.append((min(dists), row))
        scored.sort(key=lambda t: t[0])
        return [r for _, r in scored[:k]]

    def expand(self, component: str, version: str) -> dict[str, list[str]]:
        """反向配套：查询 (component, version) -> 其他组件 -> 版本列表（去重、保序）。

        例如 query("vllm-ascend", "0.18.0") -> {"vllm": ["0.12.1"], "cann": ["8.1.RC2"], ...}
        未知组件返回 {}（不抛错）；同组件别名（vllm-ascend/vllm_ascend 等）不作为配套输出。
        """
        rows = self.get(component, version) or self.nearest(component, version, k=3)
        self_group = _component_group(component)
        out: dict[str, list[str]] = {}
        for row in rows:
            for comp, key in self._iter_versions(row):
                if comp in self_group or not key:
                    continue
                if key not in out.setdefault(comp, []):
                    out[comp].append(key)
        return out

    def resolve(self, component: str, version: str) -> dict[str, list[str]]:
        """查询组件自身的候选版本（精确优先，其次最近版本）。"""
        exact = self.get(component, version)
        if exact:
            return {component: [version]}
        near = self.nearest(component, version, k=3)
        versions: list[str] = []
        for row in near:
            for v in self._versions_for(row, component):
                if v and v not in versions:
                    versions.append(v)
        return {component: versions}


def _field_for(component: str) -> str:
    return _LEGACY_FIELD_BY_COMPONENT.get(component, component.replace("-", "_"))


# ---------------- 组件查询解析 ----------------

# "vllm-ascend:0.18.0 GLM5.1 PD分离P节点挂死" / "vllm-ascend:glm5 GLM5 挂死"（模型专属镜像名也可作版本）
_COMPONENT_QUERY_RE = re.compile(
    r"^\s*([A-Za-z0-9_\-]+)\s*:\s*([A-Za-z0-9][A-Za-z0-9._\-]*)\s+(.+)$", re.S
)

# 缺口告警每进程只打一次，避免反复加载矩阵时刷屏
_GAP_WARNED = {"done": False}


def parse_component_query(query: str) -> tuple[Optional[str], Optional[str], str]:
    """解析 "组件:版本 其余内容" 前缀；无前缀则视为普通查询。

    返回 (component, version, semantic_rest)。
    """
    m = _COMPONENT_QUERY_RE.match(query)
    if m:
        return m.group(1), m.group(2), m.group(3).strip()
    return None, None, query.strip()
