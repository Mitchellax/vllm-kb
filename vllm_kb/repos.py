"""多仓检索的 repo 维度工具（2026-12 多项目扩展）。

repo（= 来源项目/仓库）与 component（主题/组件）分离：
- GitHub/GitCode 来源的文档：repo = source 配置的 id（vllm-ascend / vllm / mooncake /
  memcache / memfabric / Ascend/pytorch / cann/hccl …），canonical 里写 extra.repo_id；
- 文件型文档（doc_*）没有 repo 归属，不参与 repo 过滤；
- 旧数据没有 extra.repo_id 时，从 source_id 的 repo 段（github:vllm-project-vllm-ascend:…）
  经 source 配置反查 id；查不到时回退 slug（仍可被显式 repo=slug 命中）。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional

if TYPE_CHECKING:
    from .config import AppConfig

# 内置 repo slug → repo id（source 配置未覆盖/旧库回填时兜底；与 v4 固定仓命名一致）
_BUILTIN_SLUGS: dict[str, str] = {
    "vllm-project-vllm-ascend": "vllm-ascend",
    "vllm-project-vllm": "vllm",
    "kvcache-ai-Mooncake": "mooncake",
    "Ascend-memcache": "memcache",
    "Ascend-memfabric_hybrid": "memfabric",
    "Ascend-pytorch": "Ascend/pytorch",
    "Ascend-op-plugin": "Ascend/op-plugin",
}


def repo_id_map(cfg: Optional["AppConfig"]) -> dict[str, str]:
    """repo slug / owner-repo → repo id（来自 source 配置；含 github 与 gitcode）。"""
    out: dict[str, str] = {}
    out.update(_BUILTIN_SLUGS)
    if cfg is None:
        return out
    for src in cfg.effective_sources():
        if src.type not in ("github", "gitcode"):
            continue
        repo = str(src.get("repo", "") or "")
        rid = src.id
        if repo:
            out[repo.replace("/", "-")] = rid
            out[repo] = rid
        out[rid] = rid
    return out


def repo_id_from_source_id(source_id: str, cfg: Optional["AppConfig"] = None) -> str:
    """从 source_id 推导 repo id；文件型/无命名空间来源返回空串。"""
    sid = str(source_id or "")
    if not sid:
        return ""
    parts = sid.split(":")
    if len(parts) < 2 or parts[0] not in ("github", "gitcode"):
        return ""
    slug = parts[1]
    mapping = repo_id_map(cfg)
    if slug in mapping:
        return mapping[slug]
    if slug.startswith("cann-"):
        return "cann/" + slug[len("cann-"):]
    return mapping.get(slug.replace("-", "/")) or slug


def repo_id_for_doc(source_id: str, extra: Optional[dict] = None,
                    cfg: Optional["AppConfig"] = None) -> str:
    """文档的 repo id：extra.repo_id 优先，其次 source_id 推导。"""
    rid = str((extra or {}).get("repo_id") or "").strip()
    if rid:
        return rid
    return repo_id_from_source_id(source_id, cfg)


def safe_repo_slug(repo_id: str) -> str:
    """repo id → 安全的目录/键名（cann/hccl → cann__hccl）。"""
    s = str(repo_id or "").strip().replace("\\", "/")
    s = s.replace("/", "__").replace(":", "__")
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in s) or "unknown"


def repos_for_component(component: Optional[str],
                        cfg: Optional["AppConfig"] = None) -> list[str]:
    """按 component 推断 repo（component=仓库主组件时）：如 vllm → vllm、cann → 全部
    CANN 固定仓、pytorch-ascend → torch_npu；无匹配返回 []。"""
    comp = str(component or "").strip()
    if not comp or cfg is None:
        return []
    out: list[str] = []
    for src in cfg.effective_sources():
        if src.type not in ("github", "gitcode"):
            continue
        if src.id == comp or str(src.get("component", "") or "") == comp:
            if src.id not in out:
                out.append(src.id)
    return out


def normalize_repos(repo: Optional[str | Iterable[str]],
                    cfg: Optional["AppConfig"] = None,
                    component: Optional[str] = None) -> list[str]:
    """解析检索接口的 repo 参数。

    - None/空串 → 若 component 能映射到仓库（component=仓库主组件，如 vllm/cann/
      mooncake）则取该仓库集合；否则配置默认仓（`retrieval.default_repos`，
      默认 ["vllm-ascend"]）；
    - "all" → 仅当 `retrieval.allow_all_repos` 显式开启时返回 []（= 不过滤），否则报错；
    - 逗号分隔/可迭代 → 去重后的 repo id 列表。
    """
    if repo is None or (isinstance(repo, str) and not repo.strip()):
        if cfg is None:
            return []
        inferred = repos_for_component(component, cfg)
        if inferred:
            return inferred
        return list(cfg.retrieval.default_repos or [])
    if isinstance(repo, str):
        s = repo.strip()
        if s.lower() == "all":
            if cfg is not None and cfg.retrieval.allow_all_repos:
                return []
            raise ValueError(
                "repo=all 暂不支持：请显式指定仓库（逗号分隔，如 repo=vllm-ascend,vllm），"
                "或把 retrieval.allow_all_repos 设为 true 后再用")
        items = [x.strip() for x in s.split(",")]
    else:
        items = [str(x).strip() for x in repo]
    out: list[str] = []
    for x in items:
        if not x:
            continue
        if x.lower() == "all":
            if cfg is not None and cfg.retrieval.allow_all_repos:
                return []
            raise ValueError("repo=all 暂不支持：请显式指定仓库（逗号分隔）")
        if x not in out:
            out.append(x)
    return out


def repo_matches(meta_repo: str, source_id: str, repos: Iterable[str],
                 cfg: Optional["AppConfig"] = None) -> bool:
    """文档是否属于 repos 集合（空集合 = 不过滤）。"""
    want = set(repos or [])
    if not want:
        return True
    rid = meta_repo or repo_id_from_source_id(source_id, cfg)
    return rid in want
