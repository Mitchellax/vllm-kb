"""版本化代码仓：预存主要镜像版本的源码快照 + 符号索引 + 按需读取。

设计：
- 快照以 zip 存储（每版本 ~14MB，41 版本 ~570MB 原始下载 / 磁盘占用小），
  解压目录为缓存（data/code/snapshots/{version}/），首次访问按需解压；
- 符号索引（SQLite）：算子名/内核名/函数名 -> {version, file, line, snippet, kind}，
  构建时一次性提取（不依赖网络，离线可用）；
  - kind：def（函数/类/方法，Python 用 ast 精确提取）、op（aclnn/npu/内核名）、
    env（环境变量）、msg（报错字面量：raise/assert/logger.error 的字符串参数——
    支持"报错文本 -> 定义处 file:line"的索引命中，无需全文 grep）；
- 检索流程：签名/关键词 + 版本 -> 符号索引定位 -> 解压读取代码片段；
- 全部只读：本模块不提供任何写入口给 API（构建由 scripts/build_code_snapshots.py 触发）。

目录布局：
    data/code/
        index.sqlite3                  # 符号索引（只读连接）
        zips/{version}.zip             # 源码快照（zip）
        snapshots/{version}/...        # 解压缓存（可删，zip 是事实源）
        forks/{model}/                 # 0day fork 仓（vllm 源码）快照 + 独立索引
        images/{tag}/                  # 0day 镜像内 vllm-ascend 插件源码（从镜像层提取）

命名空间（repo 参数）：
    vllm-ascend（默认）/ vllm / fork:{model} / img:{tag}；img（无 tag）= 聚合视图（只列已提取镜像）。
"""
from __future__ import annotations

import ast
import json
import re
import sqlite3
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import AppConfig, CodeRepoCfg

# 符号提取规则（Python：ast 精确提取；C++：正则；算子/环境变量：跨语言正则）
_PY_DEF_RE = re.compile(
    r"^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(|"
    r"^class\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.M,
)
_CPP_DEF_RE = re.compile(
    r"\b(class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)|"
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*(?:const)?\s*\{",
)
# C++ 控制流关键字被 _CPP_DEF_RE 误当成符号（实测 while 被索引 1500+ 次），显式过滤
_CPP_KEYWORD_STOP = {
    "while", "switch", "if", "for", "return", "sizeof", "delete", "new",
    "catch", "try", "do", "else", "case", "default", "goto", "throw",
}
# fork 命名空间（0day 开发分支快照）模型目录名白名单（防路径穿越）
_FORK_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")
# 镜像 tag 白名单（img:{tag}；quay tag 形如 glm5.2 / hy4-a3 / DeepSeekV4-flash-0731）
_IMG_TAG_RE = _FORK_MODEL_RE
_OP_ATTR_RE = re.compile(r"\b(aclnn[A-Z][A-Za-z0-9_]*|npu[A-Z][A-Za-z0-9_]*)")
_KERNEL_NAME_RE = re.compile(r"\b(dispatch_ffn_combine|mega_moe|[a-z0-9_]+_combine|[a-z0-9_]+_dispatch)\b")
_ENV_NAME_RE = re.compile(r"\b(VLLM_ASCEND_[A-Z0-9_]+|HCCL_[A-Z0-9_]+)")

# 报错字面量提取：logger 调用方的记录方法（vllm-ascend 用 logger = init_logger(__name__)）
_MSG_ATTRS = {"error", "warning", "fatal", "critical", "exception"}
# 报错字面量长度下限（太短无区分度）/ 上限（防超长模板占索引）
_MSG_MIN_LEN, _MSG_MAX_LEN = 8, 300

# 重要文件白名单（提取符号时只扫这些目录，控制索引体积）
_INDEXED_SUBDIRS = ("csrc", "vllm_ascend")
_EXCLUDE_DIRS = ("tests", "third_party", "docs", "examples", "benchmarks")
# 默认扫描的文件后缀（v4：grep 补 .h/.hpp/.cc/.cxx/.c/.rs；旧行为 .py/.cpp 保留）
# 注：profile.extensions 非空时以 profile 为准；空则用本默认（兼容旧行为并补齐 C/C++/Rust）。
_DEFAULT_EXTENSIONS = (".py", ".cpp", ".hpp", ".h", ".cc", ".cxx", ".c", ".rs")

# 版本解析：支持 v?X.Y.Z + 后缀，也容忍 npu-v0.3.9 / memcache_release_0.1.0 这类 tag 前缀。
# 例：v0.18.0rc1 -> ((0,18,0), "rc", 1)；v0.3.8.post1 -> ((0,3,8), "post", 1)。
_VER_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])v?(\d+)\.(\d+)(?:\.(\d+))?"
    r"(?:[.\-_]?(dev|alpha|beta|preview|pre|rc|post|a|b)(?:[.\-_]?(\d+))?)?",
    re.I,
)
_VER_KIND_ALIASES = {"a": "alpha", "b": "beta", "preview": "pre"}
_VER_KIND_RANK = {
    "dev": 0, "alpha": 0, "beta": 1, "pre": 2, "rc": 2, "release": 3, "post": 4,
}
# 版本选择分组：release/post 算正式发布（.post 保留）；rc 由 include_rc 控制；
# alpha/beta/pre/dev 一律不纳入（vllm-ascend 只看护 rc）。
_RELEASE_KINDS = ("release", "post")
_RC_KINDS = ("rc",)
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class CodeIndexError(RuntimeError):
    pass


def parse_version_key(tag: str) -> Optional[tuple[tuple[int, int, int], str, int]]:
    """解析 tag 为 (核心版本, 类型, 尾号)，无法解析返回 None。

    类型：release | post | rc | pre | alpha | beta | dev。
    - `v0.18.0` → ((0,18,0), "release", 0)
    - `v0.18.0rc1` → ((0,18,0), "rc", 1)
    - `v0.3.8.post1` → ((0,3,8), "post", 1)
    - `npu-v0.3.9` → ((0,3,9), "release", 0)（前缀不参与版本比较）
    - `memcache_release_0.1.0` → ((0,1,0), "release", 0)
    - `latest` / `""` / `main` → None（由调用方决定是否保留非版本键）
    """
    if not tag:
        return None
    m = _VER_KEY_RE.search(str(tag))
    if not m:
        return None
    core = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
    raw_kind = (m.group(4) or "").lower()
    kind = _VER_KIND_ALIASES.get(raw_kind, raw_kind) if raw_kind else "release"
    number = int(m.group(5) or 0)
    return core, kind, number


def version_sort_key(v: str) -> tuple:
    """版本排序键（绝不抛异常）：数值核心 → 预发布/正式/post 序号 → 尾号。

    与 scripts/build_vllm_snapshots.py 的 version_sort_key 同思路，放到 code_index
    供 available_versions / 构建脚本复用，避免脚本间循环导入。解析不出的值
    （main / fork SHA / img tag 等）统一排最后并按原字符串稳定排序。
    """
    key = parse_version_key(v)
    if key is None:
        return (1, (0, 0, 0), 0, 0, str(v))
    core, kind, number = key
    return (0, core, _VER_KIND_RANK.get(kind, 3), number, "")


def select_versions(tags, min_version: str = "", include_rc: bool = False) -> list[str]:
    """从 tag 列表选出要缓存的版本（按版本升序，去重）。

    - `min_version`：版本下限（按核心 X.Y.Z 比较；如 v0.3.8.post1 的核心是 0.3.8）；
      空 = 不设下限；无法解析时忽略下限并告警（不抛异常）；
    - `include_rc=True`：纳入 rc（同 core 也纳入，如 min v0.18.0 含 v0.18.0rc1）；
      alpha/beta/pre/dev 仍排除（只 release + rc）；
    - release-only（include_rc=False）：排除 rc/alpha/beta/pre/dev，保留 `.post`；
    - 非法/空 tag（latest、空串、无 X.Y 版本核心）忽略；`npu-v0.3.9`、
      `memcache_release_0.1.0` 这类带前缀的 tag 可解析；
    - 不做"最近 N 个"/时间窗口过滤（最早版本由 min_version 控制）。

    放在 code_index 便于 API/脚本/测试共用；scripts/build_repo_snapshots.py 直接复用。
    """
    min_core = None
    if min_version:
        mk = parse_version_key(min_version)
        if mk is None:
            print(f"[warn] min_version {min_version!r} 无法解析，忽略版本下限")
        else:
            min_core = mk[0]
    picked: dict[str, bool] = {}
    for raw in tags or []:
        if not isinstance(raw, str):
            continue
        tag = raw.strip()
        if not tag:
            continue
        key = parse_version_key(tag)
        if key is None:
            continue
        core, kind, _num = key
        if min_core is not None and core < min_core:
            continue
        if kind in _RELEASE_KINDS:
            pass
        elif kind in _RC_KINDS:
            if not include_rc:
                continue
        else:
            continue
        picked[tag] = True
    return sorted(picked, key=lambda t: (version_sort_key(t), t))


def normalize_iso_datetime(value) -> str:
    """把日期/ISO 时间归一为 UTC `YYYY-MM-DDTHH:MM:SSZ`；解析失败原样返回。"""
    s = str(value or "").strip()
    if not s:
        return ""
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return s


def derive_date(*candidates) -> str:
    """从 release/tag/commit 时间中取首个可解析日期，返回 `YYYY-MM-DD`。"""
    for c in candidates:
        s = str(c or "").strip()
        if not s:
            continue
        if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
            return s
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            m = re.match(r"^(\d{4}-\d{2}-\d{2})", s)
            if m:
                return m.group(1)
    return ""


def safe_repo_slug(repo_id: str) -> str:
    """profile id → 安全存储目录名：`/` 换成 `__`，其余只允许字母/数字/._-。"""
    rid = str(repo_id or "").strip()
    if not rid:
        raise CodeIndexError("非法 repo id：空")
    slug = rid.replace("/", "__")
    if ".." in rid or slug in (".", "..") or not _SAFE_SLUG_RE.match(slug):
        raise CodeIndexError(
            f"非法 repo id {rid!r}（仅限字母/数字/./_/-，可用 / 分层）")
    return slug


def profile_for_repo(cfg: AppConfig, repo: str) -> Optional[CodeRepoCfg]:
    """按 repo id 找 code.repos profile（enabled 与否都返回：读侧仍可访问已存快照）。"""
    for r in getattr(getattr(cfg, "code", None), "repos", []) or []:
        if getattr(r, "id", None) == repo:
            return r
    return None


def configured_repo_ids(cfg: AppConfig) -> list[str]:
    """配置里声明的 profile id 列表（保持配置顺序、去重）。"""
    out: list[str] = []
    for r in getattr(getattr(cfg, "code", None), "repos", []) or []:
        rid = getattr(r, "id", "") or ""
        if rid and rid not in out:
            out.append(rid)
    return out


def _normalize_dir(d: str) -> str:
    """目录配置归一：去首尾斜杠；"." / "" / "/" 表示仓库根（返回空串）。"""
    s = str(d or "").strip().replace("\\", "/")
    if s in ("", ".", "./", "/"):
        return ""
    return s.strip("/")


def _normalize_extensions(exts) -> tuple[str, ...]:
    out: list[str] = []
    for e in exts or ():
        s = str(e or "").strip().lower()
        if not s:
            continue
        if s.startswith("*."):
            s = s[1:]
        if not s.startswith("."):
            s = "." + s
        if s not in out:
            out.append(s)
    return tuple(out)


class VersionedCode:
    """版本化代码仓访问器（只读）。

    cfg: AppConfig（读 storage.code_root / code.versions）
    repo: 仓库子目录名——"vllm-ascend"（默认，data/code/）| "vllm"（data/code/vllm/）
          | 配置 profile id（cfg.code.repos[].id；新仓 data/code/repos/{safe_slug}/，
            如 mooncake / cann/hccl → cann__hccl；vllm-ascend/vllm 仍用旧根目录）
          | "fork:{model}"（0day 开发分支快照，data/code/forks/{model}/，
            模型名仅限字母/数字/./_/-，防路径穿越）
          | "img:{tag}"（0day 镜像内 vllm-ascend 插件源码，data/code/images/{tag}/，
            tag 为该镜像的 quay tag，字符集同上，防路径穿越）。

    版本键除 tag 外还支持 `main`（常驻默认分支快照，snapshots/main/）；日期/commit/
    分支信息由 meta/{version}.json + 仓级 meta.json 提供（version_info/snapshot_date/
    branches）。
    """

    def __init__(self, cfg: AppConfig, repo: str = "vllm-ascend"):
        self.cfg = cfg
        self.repo = repo
        # 多仓 profile（2026-12）：repo 命中 cfg.code.repos[].id 时，读侧按 profile
        # 解析 index_dirs/exclude_dirs/extensions；legacy vllm-ascend/vllm 仍用旧目录。
        self.profile: Optional[CodeRepoCfg] = profile_for_repo(cfg, repo)
        self.root = cfg.resolve(cfg.storage.code_root)
        if repo.startswith("fork:"):
            model = repo[5:]
            if not _FORK_MODEL_RE.match(model) or model in (".", ".."):
                raise CodeIndexError(
                    f"非法 fork 模型名 {model!r}（仅限字母/数字/./_/-）")
            self.root = self.root / "forks" / model
        elif repo.startswith("img:"):
            tag = repo[4:]
            if not _IMG_TAG_RE.match(tag) or tag in (".", ".."):
                raise CodeIndexError(
                    f"非法镜像 tag {tag!r}（仅限字母/数字/./_/-）")
            self.root = self.root / "images" / tag
        elif repo == "vllm-ascend":
            pass  # legacy 根目录：data/code/
        elif repo == "vllm":
            self.root = self.root / "vllm"  # legacy 目录：data/code/vllm/
        elif self.profile is not None:
            # 新仓统一放 data/code/repos/{safe_slug}/（cann/hccl → cann__hccl）
            self.root = self.root / "repos" / safe_repo_slug(repo)
        elif repo:
            # 未配置 profile 的未知 repo：保持旧行为 data/code/{repo} 兼容（API 白名单
            # 会限制可访问范围）；同时拒绝路径穿越/盘符/反斜杠。
            if "\\" in repo or ":" in repo or repo.startswith("/"):
                raise CodeIndexError(f"非法 repo 名 {repo!r}")
            parts = repo.split("/")
            if any(p in ("", ".", "..") or not _SAFE_SLUG_RE.match(p) for p in parts):
                raise CodeIndexError(f"非法 repo 名 {repo!r}")
            self.root = self.root / Path(*parts)
        self.index_path = self.root / "index.sqlite3"
        self.zips_dir = self.root / "zips"
        self.snapshots_dir = self.root / "snapshots"
        # 多仓 profile 的元信息：每版本 meta/{version}.json + 仓级 meta.json 清单。
        # （fork/img 仍只有仓级 meta.json，读侧兼容。）
        self.meta_path = self.root / "meta.json"
        self.meta_dir = self.root / "meta"
        # 生效的扫描范围/排除目录/文件后缀（profile 优先；空则按仓类型给默认）：
        # - 旧两仓：vllm-ascend → csrc+vllm_ascend；vllm / fork → vllm/（保持旧行为）；
        # - 新 profile（mooncake/cann/* 等）空 index_dirs → 全仓（沿用 exclude_dirs 过滤，
        #   贴合"各仓偏全量"；CANN 大仓可在 profile 里配 index_dirs 收敛）；
        # - 无 profile 的旧命名空间（含未知 repo）→ 旧默认 _INDEXED_SUBDIRS。
        if self.profile is not None and self.profile.index_dirs:
            self.index_dirs = tuple(_normalize_dir(x) for x in self.profile.index_dirs)
        elif self.repo == "vllm" or self.repo.startswith("fork:"):
            self.index_dirs = ("vllm",)
        elif (self.profile is not None and self.repo != "vllm-ascend"
              and not self.repo.startswith(("fork:", "img:"))):
            self.index_dirs = ("",)  # 仓库根（全仓）
        else:
            self.index_dirs = _INDEXED_SUBDIRS
        if self.profile is not None and self.profile.exclude_dirs:
            self.exclude_dirs = tuple(
                d for d in (_normalize_dir(x) for x in self.profile.exclude_dirs) if d)
        else:
            self.exclude_dirs = _EXCLUDE_DIRS
        if self.profile is not None and self.profile.extensions:
            self.extensions = _normalize_extensions(self.profile.extensions) or _DEFAULT_EXTENSIONS
        else:
            self.extensions = _DEFAULT_EXTENSIONS
        # img 内容去重（2026-10 业务维护反馈：同源码镜像不重复入库）：meta 带
        # dedup_source 时，快照实体在源 tag 目录（本 tag 只保留 index+meta），
        # 快照路径解析统一重定向；索引/检索版本键仍是本 tag，语义不变。
        self.dedup_source: str | None = None
        if repo.startswith("img:"):
            try:
                self.dedup_source = json.loads(
                    (self.root / "meta.json").read_text(encoding="utf-8")
                ).get("dedup_source") or None
            except (OSError, json.JSONDecodeError):
                pass

    @property
    def _preset_hint(self) -> str:
        """命名空间对应的"如何预存"提示（错误信息里给 agent 可执行指引）。"""
        if self.repo.startswith("img:"):
            return f"运行 scripts/build_image_snapshots.py --tag {self.repo[4:]}"
        if self.repo.startswith("fork:"):
            return "运行 scripts/build_fork_snapshots.py"
        if self.repo == "vllm":
            return "运行 scripts/build_vllm_snapshots.py"
        if self.repo == "vllm-ascend":
            return "运行 scripts/build_code_snapshots.py"
        if self.profile is not None:
            return f"运行 scripts/build_repo_snapshots.py --repo-id {self.repo}"
        return "运行 scripts/build_code_snapshots.py"

    @property
    def _built_hint(self) -> str:
        """索引重建提示（按命名空间给对应脚本，与 _preset_hint 同源一处维护）。"""
        return f"{self._preset_hint} --index-only"

    # ---------------- 版本与快照 ----------------

    @property
    def available_versions(self) -> list[str]:
        """已预存（有 zip 或已解压）的版本列表（含 `main` 分支快照，按版本排序）。

        img 去重镜像：meta 在即已入库。`main` 由构建脚本写到 snapshots/main/（或
        meta 指向的目录）；排序用版本键，`main` 等非版本键排最后。
        """
        if self.dedup_source and self.repo.startswith("img:"):
            tag = self.repo[4:]
            return [tag] if (self.root / "meta.json").exists() else []
        versions: set[str] = set()
        if self.zips_dir.exists():
            for p in self.zips_dir.glob("*.zip"):
                versions.add(p.stem)
        if self.snapshots_dir.exists():
            for p in self.snapshots_dir.iterdir():
                if p.is_dir() and not p.name.startswith(".") and not p.name.endswith(".old"):
                    versions.add(p.name)
        # main 可能由 meta 指向独立快照目录（默认就是 snapshots/main/）
        if "main" not in versions and self._main_snapshot_dir().is_dir():
            versions.add("main")
        return sorted(versions, key=lambda v: (version_sort_key(v), v))

    def has_version(self, version: str) -> bool:
        if self.dedup_source and self.repo.startswith("img:"):
            return version == self.repo[4:] and (self.root / "meta.json").exists()
        if version == "main":
            return self._main_snapshot_dir().is_dir() or (self.zips_dir / "main.zip").exists()
        return (self.zips_dir / f"{version}.zip").exists() or (self.snapshots_dir / version).is_dir()

    def _snapshot_dir(self, version: str) -> Path:
        """快照根目录；img 去重镜像重定向到 dedup_source 的快照实体。"""
        if self.dedup_source and self.repo.startswith("img:"):
            return self.root.parent / self.dedup_source / "snapshots" / self.dedup_source
        if version == "main":
            return self._main_snapshot_dir()
        return self.snapshots_dir / version

    def _main_snapshot_dir(self) -> Path:
        """main 分支快照目录：默认 snapshots/main/，meta 可指向其它安全目录名。"""
        try:
            info = self.version_info("main")
        except Exception:
            info = {}
        snap_name = (info or {}).get("snapshot") or "main"
        if (not isinstance(snap_name, str) or snap_name in (".", "..")
                or "/" in snap_name or "\\" in snap_name):
            snap_name = "main"
        cand = self.snapshots_dir / snap_name
        if cand.is_dir() and any(cand.iterdir()):
            return cand
        return self.snapshots_dir / "main"

    def snapshot_exists(self, version: str) -> bool:
        if self.dedup_source and self.repo.startswith("img:"):
            return self._snapshot_dir(version).is_dir()      # 实体在源 tag
        snap = self._main_snapshot_dir() if version == "main" else self.snapshots_dir / version
        if not snap.is_dir():
            return False
        if (snap / "vllm_ascend").exists():
            return True
        return any(snap.iterdir())

    def ensure_snapshot(self, version: str) -> Path:
        """确保版本已解压，返回快照根目录（zip 存在时按需解压）。"""
        snap = self._snapshot_dir(version)
        if snap.is_dir() and any(snap.iterdir()):
            return snap
        if self.repo.startswith("img:"):
            # img 命名空间：版本键就是镜像 tag；给出"已提取镜像"清单，便于 agent 自我纠正
            extracted = [d.name for d in self.root.parent.iterdir()
                         if d.is_dir()] if self.root.parent.is_dir() else []
            raise CodeIndexError(
                f"镜像 {self.repo[4:]!r} 的插件源码未提取（已提取：{extracted or '(无)'}）。"
                f"{self._preset_hint} 提取。"
            )
        zpath = self.zips_dir / f"{version}.zip"
        if not zpath.exists():
            if version == "main":
                hint = self._preset_hint
                if not hint.startswith("运行 scripts/build_repo_snapshots.py"):
                    hint = (f"运行 scripts/build_repo_snapshots.py --repo-id {self.repo}"
                            "（需在 config.code.repos 配置 profile）")
                raise CodeIndexError(
                    f"main 分支快照未预存：可用版本 {self.available_versions or '(无)'}。"
                    f"{hint} 预存（或加 --main-only 只刷新 main）。"
                )
            raise CodeIndexError(
                f"版本 {version} 未预存：可用版本 {self.available_versions or '(无)'}。"
                f"{self._preset_hint} 预存。"
            )
        snap.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(snap)
        return snap

    # ---------------- 版本元信息（日期/commit/分支） ----------------

    def _read_root_meta(self) -> dict:
        """读仓级 meta.json（容错：不存在/损坏/非 dict → {}）。"""
        try:
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def version_info(self, version: str) -> dict:
        """返回版本的元信息：`{date, commit, ref, commit_date, tag_date, release_date,
        fetched_at, ...}`；无 meta 时返回 {}。

        读取顺序：
        1. `meta/{version}.json`（多仓构建脚本写的每版本 meta）；
        2. 仓级 `meta.json` 的 `versions[version]` / `main` / 单版本 meta（fork/img 兼容）。

        `date` 为 `YYYY-MM-DD`（release_date > tag_date > commit_date）；`main` 的
        date = HEAD commit 日。fork/img 的旧 meta（sha/tag 等）也会被归一化返回。
        """
        if not version or not isinstance(version, str):
            return {}
        if "/" in version or "\\" in version or version in (".", ".."):
            return {}
        meta: dict = {}
        p = self.meta_dir / f"{version}.json"
        try:
            if p.is_file():
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            meta = {}
        if not meta:
            root = self._read_root_meta()
            if root:
                if version == "main" and isinstance(root.get("main"), dict):
                    meta = dict(root["main"])
                elif isinstance(root.get("versions"), dict) and isinstance(
                        root["versions"].get(version), dict):
                    meta = dict(root["versions"][version])
                elif isinstance(root.get("versions"), list):
                    for item in root["versions"]:
                        if isinstance(item, dict) and item.get("version") == version:
                            meta = dict(item)
                            break
                elif root.get("version") == version:
                    meta = dict(root)
                elif isinstance(root.get(version), dict):
                    meta = dict(root[version])
                elif (not root.get("versions") and not root.get("main")
                      and version != "main"
                      and (str(root.get("sha", "")).startswith(version)
                           or root.get("tag") == version
                           or root.get("version") == version)):
                    # fork/img 旧 meta：单一命名空间，version 键由调用方保证
                    meta = dict(root)
        if not meta:
            return {}
        info = dict(meta)
        commit = info.get("commit") or info.get("sha") or ""
        if commit:
            info["commit"] = commit
        info.setdefault("commit", "")
        info.setdefault("ref", "")
        info.setdefault("commit_date", "")
        info.setdefault("tag_date", "")
        info.setdefault("release_date", "")
        info.setdefault("fetched_at", "")
        date = derive_date(info.get("date")) or derive_date(
            info.get("release_date"), info.get("tag_date"), info.get("commit_date"))
        info["date"] = date or ""
        if version == "main":
            if not info.get("ref"):
                info["ref"] = info.get("branch") or "main"
            info.setdefault("branch", info.get("ref") or "main")
            info.setdefault("is_default", True)
        return info

    def snapshot_date(self, version: str) -> str:
        """快照日期 `YYYY-MM-DD`：tag=release/tag/commit 日；main=HEAD commit 日；无则 ""。"""
        info = self.version_info(version)
        return info.get("date") or derive_date(
            info.get("release_date"), info.get("tag_date"), info.get("commit_date")) or ""

    @property
    def branches(self) -> list[dict]:
        """分支信息列表 `[{name, commit, commit_date, is_default}]`（main 快照）。"""
        root = self._read_root_meta()
        out: list[dict] = []
        raw = root.get("branches") if isinstance(root, dict) else None
        if isinstance(raw, list):
            for b in raw:
                if isinstance(b, dict) and b.get("name"):
                    out.append({
                        "name": b.get("name", ""),
                        "commit": b.get("commit", ""),
                        "commit_date": b.get("commit_date", ""),
                        "is_default": bool(b.get("is_default", False)),
                    })
        if out:
            return out
        main = self.version_info("main")
        if main:
            name = main.get("ref") or main.get("branch") or "main"
            out.append({
                "name": name,
                "commit": main.get("commit", ""),
                "commit_date": main.get("commit_date", ""),
                "is_default": True,
            })
        return out

    def find_file(self, version: str, path: str) -> Optional[Path]:
        """按仓库相对路径（如 csrc/mc2/.../dispatch_ffn_combine.cpp）找文件。"""
        snap = self._repo_root(self.ensure_snapshot(version))
        rel = path.lstrip("/")
        cand = snap / rel
        return cand if cand.is_file() else None

    def read_file(self, version: str, path: str, max_chars: int = 6000,
                  mark_truncation: bool = True) -> Optional[str]:
        """读取指定版本源码文件（截断保护：默认 max_chars 字符）。

        mark_truncation=True（默认）：截断时在末尾追加明确标记
        "\n... (已截断，共 N 字符，仅前 max_chars)"，调用方（agent）能识别
        内容不完整，而不是拿到一段被静默切掉的代码。
        """
        f = self.find_file(version, path)
        if f is None:
            return None
        text = f.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            if mark_truncation:
                return text[:max_chars] + f"\n... (已截断：全文 {len(text)} 字符，仅前 {max_chars})"
            return text[:max_chars]
        return text

    # ---------------- 符号索引 ----------------

    def _connect_index(self, write: bool = False) -> sqlite3.Connection:
        self.root.mkdir(parents=True, exist_ok=True)
        if write:
            conn = sqlite3.connect(str(self.index_path))
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS symbols (
                  version TEXT NOT NULL,
                  symbol  TEXT NOT NULL,
                  file    TEXT NOT NULL,
                  line    INTEGER,
                  snippet TEXT,
                  kind    TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_sym_ver ON symbols(symbol, version);
                """
            )
            # schema 迁移：旧索引无 kind 列（提取规则升级前构建）——自动补列，
            # 之后需 --index-only 重建才有 kind 数据（kind 为 NULL 的行不被 kind 过滤检索命中）
            cols = [r[1] for r in conn.execute("PRAGMA table_info(symbols)")]
            if "kind" not in cols:
                conn.execute("ALTER TABLE symbols ADD COLUMN kind TEXT")
            return conn
        if not self.index_path.exists():
            raise CodeIndexError(f"符号索引不存在：{self._preset_hint} 构建")
        conn = sqlite3.connect(f"file:{self.index_path}?mode=ro", uri=True)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(symbols)")]
        if "kind" not in cols:
            conn.close()
            raise CodeIndexError(
                "符号索引 schema 过旧（缺 kind 列，提取规则升级前构建）："
                f"先停检索 API，{self._built_hint} 重建，再重启"
            )
        return conn

    def search_symbols(
        self,
        symbol: str,
        version: Optional[str] = None,
        limit: int = 20,
        kind: Optional[str] = None,
    ) -> list[dict]:
        """符号精确检索：符号名 + 可选版本/kind 过滤。"""
        conn = self._connect_index(write=False)
        try:
            conds = ["symbol = ?"]
            args: list = [symbol.lower()]
            if kind:
                conds.append("kind = ?")
                args.append(kind)
            if version:
                conds.append("version = ?")
                args.append(version)
            sql = "SELECT version, file, line, snippet FROM symbols WHERE " + " AND ".join(conds)
            sql += " LIMIT ?"
            args.append(limit)
            rows = conn.execute(sql, args).fetchall()
            return [
                {"version": r[0], "file": r[1], "line": r[2], "snippet": r[3]}
                for r in rows
            ]
        finally:
            conn.close()

    def search_messages(
        self,
        fragment: str,
        version: Optional[str] = None,
        limit: int = 20,
    ) -> list[dict]:
        """报错字面量检索：raise/assert/logger.error 的错误字符串参数含该片段（LIKE 子串）。

        把"报错文本来自代码常量"的逆向定位从全文 grep 升级为索引命中：
        `code <报错片段> --kind msg --version <版本>` 直接给出定义处 file:line。
        片段中的 % _ 按字面处理（转义），不做通配。
        """
        conn = self._connect_index(write=False)
        try:
            esc = fragment.lower().replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
            sql = "SELECT version, file, line, snippet FROM symbols WHERE kind = 'msg' AND symbol LIKE ? ESCAPE '\\'"
            args: list = [f"%{esc}%"]
            if version:
                sql += " AND version = ?"
                args.append(version)
            sql += " LIMIT ?"
            args.append(limit)
            rows = conn.execute(sql, args).fetchall()
            return [
                {"version": r[0], "file": r[1], "line": r[2], "snippet": r[3]}
                for r in rows
            ]
        finally:
            conn.close()

    def grep(
        self,
        keyword: str,
        version: Optional[str] = None,
        limit: int = 20,
        path_sub: Optional[str] = None,
        per_version: bool = False,
    ) -> list[dict]:
        """关键词全文检索（在已解压快照里 grep）。返回文件:行号 + 行内容。

        - path_sub：限定文件路径子串（如 "worker/model_runner_v1.py"）——避免全仓命中
          把目标文件的行挤出结果（教训：dummy graph capture 修复曾被其他命中淹没）；
        - per_version=True：每个版本各自收集（不因全局 limit 提前截断），
          返回各版本命中的行号，便于对比"哪个版本引入/移动了该代码"。

        profile 生效时：后缀用 profile.extensions（默认补 .h/.hpp/.cc/.cxx/.c/.rs），
        排除目录用 profile.exclude_dirs；**不按 index_dirs 收敛**（index_dirs 只约束
        符号索引 build_index_for_version；grep 保持旧的全仓全文检索行为，CANN 大仓可
        用 path_sub / exclude_dirs 收窄）。旧命名空间（无 profile）行为不变。
        """
        versions = [version] if version else self.available_versions
        hits: list[dict] = []
        kw_lower = keyword.lower()
        for v in versions:
            try:
                snap = self._repo_root(self.ensure_snapshot(v))
            except CodeIndexError:
                if version:
                    raise  # 显式指定版本未预存：明确报错（API 转 404），不静默返回空
                continue  # 全量遍历：跳过缺失版本
            v_hits: list[dict] = []
            for p in snap.rglob("*"):
                if not p.is_file():
                    continue
                rel = p.relative_to(snap).as_posix()
                if p.suffix.lower() not in self.extensions:
                    continue
                if self._is_excluded(rel):
                    continue
                if path_sub and path_sub.lower() not in rel.lower():
                    continue
                try:
                    for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        if kw_lower in line.lower():
                            v_hits.append({
                                "version": v, "file": rel, "line": lineno,
                                "snippet": line.strip()[:160],
                            })
                            if not per_version and len(hits) >= limit:
                                return hits
                except Exception:
                    continue
            if per_version:
                hits.extend(v_hits[:limit])
            else:
                hits.extend(v_hits)
                if len(hits) >= limit:
                    return hits
        return hits

    def _in_index_dirs(self, rel: str) -> bool:
        """相对路径是否落在 index_dirs 内（空目录列表/根目录标记 → 全仓）。"""
        if not self.index_dirs or "" in self.index_dirs:
            return True
        dirs = tuple(d for d in self.index_dirs if d)
        return any(rel == d or rel.startswith(d + "/") for d in dirs)

    def _is_excluded(self, rel: str) -> bool:
        """相对路径是否命中排除目录（目录名任意层级；也支持 a/b 相对路径）。"""
        parts = rel.split("/")
        for d in self.exclude_dirs or ():
            d = str(d or "").strip("/")
            if not d:
                continue
            if d in parts:
                return True
            if "/" in d and (rel == d or rel.startswith(d + "/")):
                return True
        return False

    # ---------------- 构建（由脚本调用） ----------------

    def build_index_for_version(self, version: str, force: bool = False) -> "int | None":
        """为单个已解压版本构建符号索引。返回索引符号数；**已有索引且非 force → 跳过返回 None**。

        **幂等**（2026-10 业务维护反馈）：tag 内容发布后不变，快照与索引已存在时重建
        纯属浪费——每轮 deploy/update 对全部已存版本重建符号索引是"已存在仓检查时间
        太长"的主因。--reindex（脚本侧）强制重建。
        """
        snap = self.ensure_snapshot(version)
        if not force:
            try:
                conn = self._connect_index(write=False)
                try:
                    n = conn.execute("SELECT COUNT(*) FROM symbols WHERE version = ?",
                                     (version,)).fetchone()[0]
                finally:
                    conn.close()
            except (sqlite3.OperationalError, CodeIndexError):
                # OperationalError=库在表不在（首次）；CodeIndexError=索引库文件不存在
                n = 0
            if n:
                return None
        conn = self._connect_index(write=True)
        count = 0
        # profile 的 index_dirs/extensions 优先；空则按仓类型默认（vllm/fork → vllm/，
        # 新 profile → 全仓，旧 vllm-ascend/未知 → csrc+vllm_ascend）；extensions
        # 默认补齐 .c/.rs（_DEFAULT_EXTENSIONS）。
        indexed_dirs = self.index_dirs
        exts = self.extensions
        try:
            conn.execute("DELETE FROM symbols WHERE version = ?", (version,))
            # 兼容 zip 解压带顶层目录（vllm-ascend-0.23.0rc1/）：统一到真实根
            root = self._repo_root(snap)
            for p in root.rglob("*"):
                if not p.is_file():
                    continue
                rel = p.relative_to(root).as_posix()
                if not self._in_index_dirs(rel):
                    continue
                if self._is_excluded(rel):
                    continue
                if p.suffix.lower() in exts:
                    self._index_file(conn, version, rel, p)
                    count += 1
            conn.commit()
        finally:
            conn.close()
        return count

    @staticmethod
    def _repo_root(snap: Path) -> Path:
        """快照目录下真实仓库根：若只有一个子目录（zip 顶层目录），下钻。"""
        if snap.is_dir():
            subdirs = [d for d in snap.iterdir() if d.is_dir()]
            if len(subdirs) == 1:
                # zip 顶层目录（vllm-ascend-0.23.0rc1/ 或 vllm-0.22.1/）
                return subdirs[0]
        return snap

    @staticmethod
    def _index_file(conn: sqlite3.Connection, version: str, rel: str, p: Path) -> None:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return
        lines = text.splitlines()
        # (kind, name_lower, line_no, snippet) 集合：同文件内按此去重
        syms: set[tuple[str, str, int, str]] = set()
        if p.suffix == ".py":
            _extract_python_ast(text, lines, syms)
        else:
            _extract_cpp_regex(text, lines, syms)
        # 算子/内核/环境变量（跨语言，对 .py 与 C++ 都生效）
        _extract_pattern_symbols(text, lines, syms)
        for kind, sym, ln, sn in syms:
            conn.execute(
                "INSERT OR IGNORE INTO symbols (version, symbol, file, line, snippet, kind) "
                "VALUES (?,?,?,?,?,?)",
                (version, sym, rel, ln, sn, kind),
            )


def _line_snippet(lines: list[str], line_no: int) -> str:
    return lines[line_no - 1].strip()[:120] if 0 < line_no <= len(lines) else ""


def _extract_python_ast(text: str, lines: list[str], syms: set) -> None:
    """Python 符号提取：标准库 ast 精确解析（替代行级正则）。

    - FunctionDef/AsyncFunctionDef/ClassDef（含缩进方法、嵌套、多行签名、async）→ kind=def；
    - 字符串/注释里的"def xxx(" 不会误命中（正则会）；
    - 报错字面量（raise/assert/logger.error 的字符串参数）→ kind=msg；
    - ast 解析失败（语法错误/非 Python 内容）→ 退回行级正则（保底，不丢符号）。

    第三方源码含大量 `"\\d"` 这类 invalid escape：Python 3.12 起 ast.parse 对
    其发 SyntaxWarning 且默认显示（3.14 起直接 SyntaxError）——建索引时刷屏。
    这里只做符号提取、不改第三方代码，故屏蔽该警告（SyntaxError 仍由调用方
    兜底到行级正则）。注意：本 docstring 与全模块源码自身必须用合法转义/
    raw 字符串——import 期（编译时）的 SyntaxWarning 不受下方 catch_warnings
    控制（它只覆盖运行时 ast.parse 阶段）。
    """
    try:
        with warnings.catch_warnings():
            # 第三方源码的 invalid escape 与我们无关：仅屏蔽 ast.parse 期间警告
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
    except (SyntaxError, ValueError):
        # 保底：行级正则（只提取 def/class，算子等由 _extract_pattern_symbols 负责）
        for m in _PY_DEF_RE.finditer(text):
            name = m.group(1) or m.group(2)
            if name:
                line_no = text[: m.start()].count("\n") + 1
                syms.add(("def", name.lower(), line_no, _line_snippet(lines, line_no)))
        return
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(("def", node.name.lower(), node.lineno, _line_snippet(lines, node.lineno)))
            continue
        msg = _extract_message_literal(node)
        if msg and _MSG_MIN_LEN <= len(msg) <= _MSG_MAX_LEN:
            syms.add(("msg", msg.lower(), node.lineno, _line_snippet(lines, node.lineno)))


def _extract_message_literal(node: ast.AST) -> Optional[str]:
    """从语句节点提取报错字面量（字符串参数），无则返回 None。

    - raise RuntimeError("...") / raise ValueError("a", "b")：取首个字符串参数；
    - assert cond, "..."：取 msg；
    - logger.error("...") / log.warning / logging.fatal / self.logger.exception("...") 等；
    - f-string 模板（ast.JoinedStr）不提取——动态内容无法与用户报错子串匹配，
      静态前缀仍可经普通全文 grep 兜底。
    """
    if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
        a = node.exc.args[0]
        return a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else None
    if isinstance(node, ast.Assert) and isinstance(node.msg, ast.Constant) \
            and isinstance(node.msg.value, str):
        return node.msg.value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in _MSG_ATTRS and _is_logger_base(node.func.value) and node.args:
        a = node.args[0]
        return a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else None
    return None


def _is_logger_base(v: ast.AST) -> bool:
    """调用基座是否像 logger：logger/log/logging/_logger 或 *logger 属性链。"""
    if isinstance(v, ast.Name):
        return v.id in ("logger", "log", "logging", "_logger") or v.id.endswith("logger")
    if isinstance(v, ast.Attribute):
        return v.attr.endswith("logger") or _is_logger_base(v.value)
    return False


def _extract_cpp_regex(text: str, lines: list[str], syms: set) -> None:
    """C++ 符号提取（正则；模板/重载等盲区由 grep 兜底）。"""
    for m in _CPP_DEF_RE.finditer(text):
        name = m.group(2) or m.group(3)
        if name and len(name) >= 4 and name.lower() not in _CPP_KEYWORD_STOP:
            line_no = text[: m.start()].count("\n") + 1
            syms.add(("def", name.lower(), line_no, _line_snippet(lines, line_no)))


def _extract_pattern_symbols(text: str, lines: list[str], syms: set) -> None:
    """跨语言符号模式：aclnn/npu 算子、内核名、环境变量。"""
    for m in _OP_ATTR_RE.finditer(text):
        line_no = text[: m.start()].count("\n") + 1
        syms.add(("op", m.group(1).lower(), line_no, _line_snippet(lines, line_no)))
    for m in _KERNEL_NAME_RE.finditer(text):
        line_no = text[: m.start()].count("\n") + 1
        syms.add(("op", m.group(1).lower(), line_no, _line_snippet(lines, line_no)))
    for m in _ENV_NAME_RE.finditer(text):
        line_no = text[: m.start()].count("\n") + 1
        syms.add(("env", m.group(1).lower(), line_no, _line_snippet(lines, line_no)))


def load_versioned_code(cfg: Optional[AppConfig] = None) -> VersionedCode:
    cfg = cfg or AppConfig.load()
    return VersionedCode(cfg)


def list_image_snapshots(code_root: Path) -> list[dict]:
    """列出已提取的镜像插件源码快照（data/code/images/*/meta.json）。

    返回 [{tag, group, variants, image_digest, image_created, vllm_commit,
    vllm_commit_date, vllm_baseline, layer_size, extracted_at, plugin_commit,
    indexed, extracted}]（按 tag 排序）；无 meta.json 的目录也会列出（tag 从目录名取，
    其余字段空），避免"拉了层但没写 meta"时对 agent 不可见。

    group/variants：矩阵行键（组名）与平台变体 tag——agent 常按"用户说的镜像名"
    （可能是组名，如 hy4）找前缀，两者都给出来便于对应。
    """
    root = Path(code_root) / "images"
    out: list[dict] = []
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        ent: dict = {"tag": d.name, "group": d.name, "variants": [],
                     "image_digest": "", "image_created": "",
                     "vllm_commit": "", "vllm_commit_date": "", "vllm_baseline": "",
                     "layer_size": 0, "extracted_at": "", "plugin_commit": "",
                     "indexed": (d / "index.sqlite3").exists()}
        meta_path = d / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict):
                    ent.update({k: meta.get(k, ent[k]) for k in ent if k in meta})
                    if meta.get("dedup_source"):
                        # 内容去重：快照实体在源 tag（同源码镜像不重复入库）
                        ent["same_as"] = meta["dedup_source"]
            except Exception:
                pass
        snaps = d / "snapshots"
        ent["extracted"] = bool(ent.get("same_as")) or \
            (snaps.is_dir() and any(p.is_dir() for p in snaps.iterdir()))
        out.append(ent)
    return out
