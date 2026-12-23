"""多仓代码缓存构建：最早版本下限 + 常驻 main 分支 + 日期元信息（v4 §4）。

与旧脚本的分工（旧脚本保留不破坏）：
- scripts/build_code_snapshots.py：vllm-ascend 单仓（data/code/ 根目录）；
- scripts/build_vllm_snapshots.py：vllm 主仓（data/code/vllm/）；
- scripts/build_fork_snapshots.py / build_image_snapshots.py：0day fork/img 命名空间；
- **本脚本**：按 config.code.repos[] profile 构建多仓（Mooncake / memcache /
  memfabric / Ascend/pytorch / CANN 固定仓等；id 为 vllm-ascend/vllm 时仍写旧目录）。

存储（新仓；vllm-ascend 根与 vllm 旧目录保持兼容）：
    data/code/repos/{safe_slug}/
        zips/{version}.zip          # GitHub codeload zip（tag/分支）
        snapshots/{version}/...     # 解压缓存（GitCode 为浅克隆后的工作树，带一层包装目录）
        snapshots/main/...          # main 分支快照（每次更新刷新 HEAD）
        meta/{version}.json         # 每版本 meta（date/commit/ref/commit_date/tag_date/release_date/fetched_at）
        meta/main.json              # main 分支 meta（ref=实际分支、commit=HEAD、date=HEAD commit 日）
        meta.json                   # 仓级清单（versions/branches/main/updated_at）
        index.sqlite3               # 本仓符号索引（按仓隔离）

版本选择（纯函数 select_versions / parse_version_key）：
- `min_version` 是版本下限（按核心 X.Y.Z 比较；空=不设下限）；
- `include_rc=True`：纳入同 core 的 rc/pre（如 min v0.18.0 含 v0.18.0rc1）；
- release-only：排除 rc/alpha/beta/pre/dev，保留 `.post`；
- 不做"最近 N 个"/时间窗口；`npu-v*`、`memcache_release_*` 等 tag 前缀可解析；
- `main` 始终维护（不由 select_versions 选择）。

版本键（快照/meta/索引键）：
- `vllm` profile 沿用旧约定去 tag 前导 v（`v0.22.1` → `0.22.1`），与已有
  data/code/vllm 兼容；vllm-ascend 及其它仓保留 tag 原名；`main` 键统一 `main`。

索引范围（VersionedCode）：profile.index_dirs 显式配置优先；空时 vllm-ascend 用
csrc+vllm_ascend、vllm 用 vllm/、新仓默认全仓（沿用 exclude_dirs 过滤）。

获取通道：
- GitHub：REST `/repos/{repo}/tags` + `/releases` + `/commits/{ref}` 取日期；
  源码走 codeload `{base_url}/{repo}/zip/refs/tags|heads/{ref}`（不用 API zipball）；
- GitCode：`git ls-remote --tags` 列 tag、`git ls-remote --symref HEAD` 探测默认分支，
  浅克隆（`git clone --depth 1 --branch <ref>`）取工作树；不使用 GitCode archive URL
  （实测 404）。`--insecure` 同时给 git 设置 GIT_SSL_NO_VERIFY。

幂等/安全：
- 已存在 zip/快照且 tag 未变 → 跳过下载/解压；索引已有且非 --reindex → 跳过；
- main 每次先查 HEAD：未变则只刷新 fetched_at/分支信息，不重下；变了才重下；
- 下载先写 `.part` + zip 魔数校验，解压先到临时目录再原子替换；任何网络/解压失败
  都不删除已有快照与 meta（旧内容原样保留）。

用法（项目根）：
    python scripts/build_repo_snapshots.py                 # 构建全部 enabled profile
    python scripts/build_repo_snapshots.py --repo-id mooncake --repo-id cann/hccl
    python scripts/build_repo_snapshots.py --list          # 列出选择/已存/缺失（不下载）
    python scripts/build_repo_snapshots.py --main-only     # 只刷新 main 分支快照
    python scripts/build_repo_snapshots.py --index-only    # 只重建已存版本符号索引
    python scripts/build_repo_snapshots.py --reindex       # 强制重建索引（配合上面）
    python scripts/build_repo_snapshots.py --insecure      # 跳过 SSL 校验（真实业务环境）
    python scripts/build_repo_snapshots.py --base-url http://mirror:8080   # GitHub codeload 镜像
    python scripts/build_repo_snapshots.py --api-base http://api-mirror    # GitHub API 镜像
    python scripts/build_repo_snapshots.py --git-base https://gitcode.com  # GitCode 基地址
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm_kb.code_index import (  # noqa: E402
    CodeIndexError,
    VersionedCode,
    derive_date,
    normalize_iso_datetime,
    parse_version_key,
    safe_repo_slug,
    select_versions,
    version_sort_key,
)
from vllm_kb.config import AppConfig, CodeRepoCfg  # noqa: E402

DEFAULT_DOWNLOAD_BASE = "https://codeload.github.com"
DEFAULT_API_BASE = "https://api.github.com"
DEFAULT_GIT_BASE = "https://gitcode.com"
DEFAULT_GITHUB_GIT_BASE = "https://github.com"

def version_key_for_tag(profile: CodeRepoCfg, tag: str) -> str:
    """tag → 存储版本键（快照/meta/索引键）。

    - vllm 旧约定：版本键去前导 v（`v0.22.1` → `0.22.1`），与已有 data/code/vllm 兼容；
    - vllm-ascend 及其它仓保留 tag 原名（`v0.23.0` / `v0.3.9` / `v1.3.1`）；
    - `main` 键统一为 `main`（不经过本函数）。
    """
    t = str(tag or "").strip()
    if profile.id == "vllm" and len(t) > 1 and t[0] in ("v", "V") and t[1].isdigit():
        return t[1:]
    return t


def _tag_ref_candidates(profile: CodeRepoCfg, tag: str) -> list[str]:
    """tag 的候选 ref：vllm 显式版本可能写成旧键（0.22.1），下载时先试 v0.22.1。"""
    t = str(tag or "").strip()
    if (profile.id == "vllm" and t and not t.startswith(("v", "V"))
            and parse_version_key(t) is not None):
        return ["v" + t, t]
    return [t]


# ---------------- 通用小工具 ----------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _insecure_from_env() -> bool:
    return os.environ.get("VLLM_KB_INSECURE", "").strip().lower() in ("1", "true", "yes", "on")


def _read_json_dict(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def _is_valid_zip(path: Path) -> bool:
    """是否为可读 zip（避免把错误页/截断残片当成已下载快照）。"""
    try:
        return Path(path).is_file() and zipfile.is_zipfile(path)
    except OSError:
        return False


def _atomic_write_json(path: Path, data: dict) -> None:
    """原子写 JSON（先写 .tmp 再 os.replace；失败不留半截文件）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _merge_meta(old: dict, new: dict) -> dict:
    """合并 meta：新值非空覆盖旧值；新值为空时保留旧值（网络部分失败不丢旧日期）。"""
    out = dict(old or {})
    for k, v in (new or {}).items():
        if v not in (None, "", [], {}):
            out[k] = v
        elif k not in out:
            out[k] = v
    return out


def _replace_dir(src: Path, target: Path) -> None:
    """用 src 原子替换 target 目录（保留旧目录直到替换成功）。"""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = target.with_name(target.name + ".old")
    if backup.exists():
        if backup.is_dir():
            shutil.rmtree(backup, ignore_errors=True)
        else:
            backup.unlink(missing_ok=True)
    if target.exists():
        target.rename(backup)
    try:
        Path(src).rename(target)
    except Exception:
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        if backup.is_dir():
            shutil.rmtree(backup, ignore_errors=True)
        else:
            backup.unlink(missing_ok=True)


def extract_zip_to_snapshot(zip_path: Path, target_dir: Path) -> None:
    """解压 zip 到临时目录后原子替换快照目录；失败时旧快照保留。"""
    target_dir = Path(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".extract-", dir=str(target_dir.parent)))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        _replace_dir(tmp, target_dir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


# ---------------- GitHub：REST 元信息 + codeload zip ----------------

def _opener(insecure: bool):
    from vllm_kb.net import get_opener

    return get_opener(insecure)


def _api_headers() -> dict:
    headers = {"User-Agent": "vllm-kb"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _api_get_json(url: str, insecure: bool = False, timeout: int = 30):
    from vllm_kb.net import get_session, parse_json

    r = get_session(insecure).get(url, timeout=timeout, headers=_api_headers())
    return parse_json(r, url)


def github_list_tags(repo: str, insecure: bool = False,
                     api_base: str = DEFAULT_API_BASE) -> list[str]:
    """GitHub REST 列 tag 名（分页；失败告警并返回已取到的部分，不抛异常）。"""
    tags: list[str] = []
    page = 1
    while True:
        url = f"{api_base.rstrip('/')}/repos/{repo}/tags?per_page=100&page={page}"
        try:
            batch = _api_get_json(url, insecure=insecure)
        except Exception as e:
            print(f"[warn] {repo} 列 tag 失败（page {page}）: {e}")
            break
        if not isinstance(batch, list) or not batch:
            break
        for t in batch:
            if isinstance(t, dict) and t.get("name"):
                tags.append(str(t["name"]))
        if len(batch) < 100:
            break
        page += 1
    return tags


def github_list_releases(repo: str, insecure: bool = False,
                         api_base: str = DEFAULT_API_BASE) -> dict[str, dict]:
    """GitHub Releases → {tag: {release_date, prerelease}}（失败返回已取部分）。"""
    out: dict[str, dict] = {}
    page = 1
    while True:
        url = f"{api_base.rstrip('/')}/repos/{repo}/releases?per_page=100&page={page}"
        try:
            batch = _api_get_json(url, insecure=insecure)
        except Exception as e:
            print(f"[warn] {repo} 列 release 失败（page {page}）: {e}")
            break
        if not isinstance(batch, list) or not batch:
            break
        for rel in batch:
            if not isinstance(rel, dict) or rel.get("draft"):
                continue
            tag = str(rel.get("tag_name") or "")
            if not tag:
                continue
            out[tag] = {
                "release_date": normalize_iso_datetime(
                    rel.get("published_at") or rel.get("created_at") or ""),
                "prerelease": bool(rel.get("prerelease", False)),
            }
        if len(batch) < 100:
            break
        page += 1
    return out


def github_commit_info(repo: str, ref: str, insecure: bool = False,
                       api_base: str = DEFAULT_API_BASE) -> dict:
    """GitHub commit 信息：ref 可为 tag/branch/commit；返回 {commit, commit_date}。"""
    if not ref:
        return {}
    url = (f"{api_base.rstrip('/')}/repos/{repo}/commits/"
           f"{urllib.parse.quote(str(ref), safe='')}")
    try:
        data = _api_get_json(url, insecure=insecure)
    except Exception as e:
        print(f"[warn] {repo}@{ref} 取 commit 信息失败: {e}")
        return {}
    if not isinstance(data, dict):
        return {}
    sha = str(data.get("sha") or "")
    commit = data.get("commit") if isinstance(data.get("commit"), dict) else {}
    committer = commit.get("committer") if isinstance(commit.get("committer"), dict) else {}
    author = commit.get("author") if isinstance(commit.get("author"), dict) else {}
    date = normalize_iso_datetime(
        committer.get("date") or author.get("date") or "")
    if not sha and not date:
        return {}
    return {"commit": sha, "commit_date": date}


def github_default_branch(repo: str, insecure: bool = False,
                          api_base: str = DEFAULT_API_BASE) -> str:
    """GitHub 仓库默认分支（/repos/{repo}.default_branch）；失败返回 ""。"""
    try:
        data = _api_get_json(f"{api_base.rstrip('/')}/repos/{repo}", insecure=insecure)
    except Exception as e:
        print(f"[warn] {repo} 探测默认分支失败: {e}")
        return ""
    if isinstance(data, dict):
        return str(data.get("default_branch") or "")
    return ""


def download_zip(repo: str, ref: str, dest: Path, insecure: bool = False,
                 base_url: str = DEFAULT_DOWNLOAD_BASE, ref_type: str = "tag",
                 force: bool = False, max_retries: int = 3) -> bool:
    """下载 GitHub codeload zip 到 dest（幂等；失败保留已有 dest；zip 魔数校验）。

    - ref_type="tag" → /zip/refs/tags/{ref}；"branch" → /zip/refs/heads/{ref}；
    - 先写 `.part`，校验 PK\\x03\\x04 后原子替换；404/410 不重试；
    - `force=True` 时即使 dest 已存在也重下（main 刷新用），失败时旧 dest 原样保留。
    返回 True 表示本轮成功下载；False 表示已存在跳过或下载失败（调用方用 dest.exists()
    区分：失败且无旧文件时 dest 不存在）。
    """
    dest = Path(dest)
    if not force and dest.exists() and dest.stat().st_size > 1000:
        return False
    kind = "heads" if ref_type == "branch" else "tags"
    safe_ref = urllib.parse.quote(str(ref), safe="/")
    url = f"{base_url.rstrip('/')}/{repo}/zip/refs/{kind}/{safe_ref}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[repo] 下载 {repo}@{ref} ({ref_type}) ...", flush=True)
    last_err = ""
    for attempt in range(max(1, max_retries)):
        tmp = dest.with_name(dest.name + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "vllm-kb"})
            with _opener(insecure).open(req, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            with open(tmp, "rb") as f:
                if f.read(4) != b"PK\x03\x04":
                    raise ValueError("响应不是 zip（魔数校验失败，可能是错误页）")
            tmp.replace(dest)
            print(f"[repo] {repo}@{ref} 下载完成 ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                print(f"[repo] [!] {repo}@{ref} HTTP {e.code}（tag/分支不存在或已删除）",
                      flush=True)
                tmp.unlink(missing_ok=True)
                return False
            last_err = f"HTTP {e.code}"
        except Exception as e:
            last_err = str(e)
        tmp.unlink(missing_ok=True)
        if attempt < max(1, max_retries) - 1:
            wait = 2 ** attempt
            print(f"[repo] {repo}@{ref} 下载失败({last_err})，{wait}s 后重试", flush=True)
            time.sleep(wait)
    print(f"[warn] {repo}@{ref} 下载失败（重试 {max_retries} 次）: {last_err}", flush=True)
    return False


# ---------------- GitCode：git ls-remote + 浅克隆 ----------------

def _git_url(repo: str, git_base: str = DEFAULT_GIT_BASE) -> str:
    return f"{git_base.rstrip('/')}/{repo}.git"


def _run_git(args, cwd: Optional[Path] = None, timeout: int = 900,
             insecure: bool = False) -> subprocess.CompletedProcess:
    """执行 git（禁用交互提示；insecure 时跳过 SSL 校验）。测试可 mock 本函数。

    - `-c core.longpaths=true`：Windows 上 CANN/ops 仓路径超过 260 字符会导致
      checkout 失败（实测 ops-transformer `unable to checkout working tree`）；Linux 无副作用。
    - `GIT_LFS_SKIP_SMUDGE=1`：跳过 LFS 大文件（图片等二进制）拉取，保留指针文件；
      代码检索只需要源码，避免 LFS 拉取失败/耗时。
    """
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    env.setdefault("GIT_LFS_SKIP_SMUDGE", "1")
    if insecure:
        env["GIT_SSL_NO_VERIFY"] = "1"
    try:
        return subprocess.run(
            ["git", "-c", "core.longpaths=true", *args],
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as e:  # git 未安装
        return subprocess.CompletedProcess(["git", *args], 127, "", f"git 未安装: {e}")
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(["git", *args], 124, "", f"git 超时: {e}")


def _git_output(args, cwd: Optional[Path] = None, timeout: int = 900,
                insecure: bool = False) -> str:
    cp = _run_git(args, cwd=cwd, timeout=timeout, insecure=insecure)
    if cp.returncode != 0:
        raise RuntimeError(f"git {' '.join(str(a) for a in args)} 失败: "
                           f"{(cp.stderr or '').strip()[:300]}")
    return cp.stdout or ""


def parse_ls_remote_tags(output: str) -> dict[str, str]:
    """解析 `git ls-remote --tags`：{tag: commit_sha}（annotated tag 优先 peeled ^{}）。"""
    tags: dict[str, str] = {}
    peeled: dict[str, str] = {}
    for line in (output or "").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        sha, ref = parts[0], parts[1]
        if not ref.startswith("refs/tags/"):
            continue
        name = ref[len("refs/tags/"):]
        if name.endswith("^{}"):
            peeled[name[:-3]] = sha
        elif name:
            tags[name] = sha
    tags.update(peeled)
    return tags


def parse_ls_remote_heads(output: str) -> dict[str, str]:
    """解析 `git ls-remote --heads`：{branch: sha}。"""
    heads: dict[str, str] = {}
    for line in (output or "").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        sha, ref = parts[0], parts[1]
        if ref.startswith("refs/heads/"):
            heads[ref[len("refs/heads/"):]] = sha
    return heads


def parse_ls_remote_symref(output: str) -> tuple[str, str]:
    """解析 `git ls-remote --symref <url> HEAD` → (默认分支名, HEAD sha)。"""
    branch = ""
    sha = ""
    for line in (output or "").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "ref:" and len(parts) >= 3 and parts[2] == "HEAD":
            ref = parts[1]
            if ref.startswith("refs/heads/"):
                branch = ref[len("refs/heads/"):]
        elif len(parts) >= 2 and parts[1] == "HEAD" and re.match(r"^[0-9a-fA-F]{7,}$", parts[0]):
            sha = parts[0]
    return branch, sha


def _git_default_branch(url: str, insecure: bool = False) -> tuple[str, str]:
    """git 探测默认分支（symref 优先；失败回退 main/master/首个分支）。"""
    out = ""
    try:
        out = _git_output(["ls-remote", "--symref", url, "HEAD"], insecure=insecure)
    except Exception as e:
        print(f"[warn] git ls-remote --symref 失败: {e}")
    branch, sha = parse_ls_remote_symref(out)
    if branch:
        return branch, sha
    try:
        heads = parse_ls_remote_heads(
            _git_output(["ls-remote", "--heads", url], insecure=insecure))
    except Exception as e:
        print(f"[warn] git ls-remote --heads 失败: {e}")
        heads = {}
    for cand in ("main", "master"):
        if cand in heads:
            return cand, heads[cand]
    if heads:
        name = sorted(heads)[0]
        return name, heads[name]
    return "", ""


def _git_head_sha(url: str, branch: str, insecure: bool = False) -> str:
    """git ls-remote 取指定分支 HEAD sha（GitHub API 失败时的兜底）。"""
    if not branch:
        return ""
    try:
        heads = parse_ls_remote_heads(
            _git_output(["ls-remote", "--heads", url, f"refs/heads/{branch}"],
                        insecure=insecure))
    except Exception as e:
        print(f"[warn] git ls-remote 分支 {branch} 失败: {e}")
        return ""
    return heads.get(branch, "")


def gitcode_ls_remote_tags(repo: str, insecure: bool = False,
                           git_base: str = DEFAULT_GIT_BASE) -> dict[str, str]:
    """GitCode `git ls-remote --tags` → {tag: commit_sha}；失败返回 {}。"""
    url = _git_url(repo, git_base)
    try:
        out = _git_output(["ls-remote", "--tags", url], insecure=insecure)
    except Exception as e:
        print(f"[warn] {repo} git ls-remote --tags 失败: {e}")
        return {}
    return parse_ls_remote_tags(out)


def gitcode_list_tags(repo: str, insecure: bool = False,
                      git_base: str = DEFAULT_GIT_BASE) -> list[str]:
    """GitCode tag 名列表（按版本升序）。"""
    tags = gitcode_ls_remote_tags(repo, insecure=insecure, git_base=git_base)
    return sorted(tags, key=lambda t: (version_sort_key(t), t))


def gitcode_default_branch(repo: str, main_ref: str = "", insecure: bool = False,
                           git_base: str = DEFAULT_GIT_BASE) -> tuple[str, str]:
    """GitCode main 分支：main_ref 显式指定优先，否则自动探测默认分支。"""
    url = _git_url(repo, git_base)
    if main_ref:
        try:
            heads = parse_ls_remote_heads(
                _git_output(["ls-remote", "--heads", url, f"refs/heads/{main_ref}"],
                            insecure=insecure))
            return main_ref, heads.get(main_ref, "")
        except Exception as e:
            print(f"[warn] {repo} 取分支 {main_ref} 失败: {e}")
            return main_ref, ""
    return _git_default_branch(url, insecure=insecure)


def gitcode_fetch_snapshot(repo: str, ref: str, target_dir: Path, wrapper: str,
                           insecure: bool = False, git_base: str = DEFAULT_GIT_BASE,
                           is_branch: bool = False) -> Optional[dict]:
    """浅克隆 GitCode 仓 ref 到 target_dir（工作树包一层 wrapper 目录）。

    返回 `{commit, commit_date, tag_date}`；失败返回 None（旧快照保留）。
    克隆在临时目录完成，成功后原子替换 target_dir；不写 `.git`。
    """
    url = _git_url(repo, git_base)
    target_dir = Path(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".clone-", dir=str(target_dir.parent)))
    clone_dir = tmp / "repo"
    try:
        print(f"[repo] git clone {repo}@{ref} ...", flush=True)
        cp = _run_git(["clone", "--depth", "1", "--single-branch", "--branch", str(ref),
                       url, str(clone_dir)], insecure=insecure)
        if cp.returncode != 0:
            print(f"[warn] {repo}@{ref} git clone 失败: {(cp.stderr or '').strip()[:300]}",
                  flush=True)
            return None
        try:
            commit = _git_output(["rev-parse", "HEAD"], cwd=clone_dir,
                                 insecure=insecure).strip()
            commit_date = normalize_iso_datetime(
                _git_output(["log", "-1", "--format=%cI"], cwd=clone_dir,
                            insecure=insecure).strip())
        except Exception as e:
            print(f"[warn] {repo}@{ref} 读取 commit 信息失败: {e}", flush=True)
            commit, commit_date = "", ""
        tag_date = commit_date
        if not is_branch:
            try:
                td = _git_output(
                    ["for-each-ref", f"refs/tags/{ref}",
                     "--format=%(taggerdate:iso-strict)"],
                    cwd=clone_dir, insecure=insecure).strip()
                if td:
                    tag_date = normalize_iso_datetime(td)
            except Exception:
                pass
        # 包一层 wrapper 目录：与 codeload zip 的顶层目录同构，VersionedCode._repo_root
        # 下钻一层后得到真实仓库根（即使仓库根只有一个子目录也不会多钻）。
        tmp_snap = tmp / "snap"
        (tmp_snap / wrapper).parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(clone_dir, tmp_snap / wrapper,
                        ignore=shutil.ignore_patterns(".git"), symlinks=False)
        _replace_dir(tmp_snap, target_dir)
        return {"commit": commit, "commit_date": commit_date, "tag_date": tag_date}
    except Exception as e:
        print(f"[warn] {repo}@{ref} 抓取失败: {e}", flush=True)
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------- meta 构造/写入 ----------------

def _tag_meta(profile: CodeRepoCfg, version: str, *, commit: str = "",
              commit_date: str = "", tag_date: str = "", release_date: str = "",
              old: Optional[dict] = None, ref: str = "") -> dict:
    old = old or {}
    commit = commit or str(old.get("commit") or "")
    commit_date = normalize_iso_datetime(commit_date or old.get("commit_date") or "")
    tag_date = normalize_iso_datetime(
        tag_date or commit_date or old.get("tag_date") or "")
    release_date = normalize_iso_datetime(release_date or old.get("release_date") or "")
    date = derive_date(release_date, tag_date, commit_date) or str(old.get("date") or "")
    return {
        "version": version,
        "repo": profile.id,
        "repo_slug": profile.repo,
        "host": profile.host,
        "ref": ref or version,
        "ref_type": "tag",
        "commit": commit,
        "commit_date": commit_date,
        "tag_date": tag_date,
        "release_date": release_date,
        "date": date,
        "fetched_at": _now_iso(),
    }


def _main_meta(profile: CodeRepoCfg, branch: str, *, commit: str = "",
               commit_date: str = "", old: Optional[dict] = None) -> dict:
    old = old or {}
    old_commit = str(old.get("commit") or "")
    commit = commit or old_commit
    # HEAD 未变（或旧 meta 无 commit）才沿用旧 commit_date/date；HEAD 变了但新日期
    # 取不到时宁可留空，不写旧 commit 的日期（避免"新代码配旧日期"）。
    same_commit = (not old_commit) or (not commit) or (commit == old_commit)
    if not commit_date and same_commit:
        commit_date = str(old.get("commit_date") or "")
    commit_date = normalize_iso_datetime(commit_date or "")
    date = derive_date(commit_date) or (str(old.get("date") or "") if same_commit else "")
    return {
        "version": "main",
        "repo": profile.id,
        "repo_slug": profile.repo,
        "host": profile.host,
        "ref": branch,
        "branch": branch,
        "ref_type": "branch",
        "is_default": True,
        "commit": commit,
        "commit_date": commit_date,
        "tag_date": "",
        "release_date": "",
        "date": date,
        "fetched_at": _now_iso(),
        "snapshot": "main",
    }


def write_version_meta(code: VersionedCode, profile: CodeRepoCfg,
                       version: str, meta: dict) -> dict:
    """写每版本 meta/{version}.json，并合并更新仓级 meta.json（versions/main/branches）。"""
    old = _read_json_dict(code.meta_dir / f"{version}.json")
    if not old:
        root = _read_json_dict(code.meta_path)
        if version == "main" and isinstance(root.get("main"), dict):
            old = dict(root["main"])
        elif isinstance(root.get("versions"), dict) and isinstance(
                root["versions"].get(version), dict):
            old = dict(root["versions"][version])
    # commit 变了但新日期没取到：不要沿用旧 commit 的日期（宁可空，避免"新代码旧日期"）
    old_commit = str(old.get("commit") or "")
    new_commit = str(meta.get("commit") or "")
    if old_commit and new_commit and old_commit != new_commit:
        for k in ("commit_date", "tag_date", "date"):
            if not meta.get(k):
                old.pop(k, None)
    merged = _merge_meta(old, meta)
    _atomic_write_json(code.meta_dir / f"{version}.json", merged)

    root = _read_json_dict(code.meta_path)
    root.update({
        "repo": profile.id,
        "repo_slug": profile.repo,
        "host": profile.host,
        "component": profile.component,
        "updated_at": _now_iso(),
    })
    if version == "main":
        root["main"] = merged
        branch = merged.get("ref") or merged.get("branch") or "main"
        root["branches"] = [{
            "name": branch,
            "commit": merged.get("commit", ""),
            "commit_date": merged.get("commit_date", ""),
            "is_default": True,
        }]
    else:
        versions = root.get("versions") if isinstance(root.get("versions"), dict) else {}
        versions[version] = merged
        root["versions"] = versions
    _atomic_write_json(code.meta_path, root)
    return merged


# ---------------- 单仓构建 ----------------

def _profile_versions(profile: CodeRepoCfg, *, insecure: bool, api_base: str,
                      git_base: str) -> list[str]:
    """确定要缓存的 tag 版本列表：显式 versions 优先，否则按 host 拉 tag 再 select。"""
    explicit = [str(v).strip() for v in (profile.versions or []) if str(v).strip()]
    if explicit:
        return [v for v in dict.fromkeys(explicit) if v != "main"]
    host = (profile.host or "github").lower()
    if host == "github":
        tags = github_list_tags(profile.repo, insecure=insecure, api_base=api_base)
    elif host == "gitcode":
        tags = gitcode_list_tags(profile.repo, insecure=insecure, git_base=git_base)
    else:
        print(f"[warn] {profile.id}: 未知 host {profile.host!r}（支持 github|gitcode）")
        return []
    return select_versions(tags, profile.min_version, profile.include_rc)


def _update_github_tag(code: VersionedCode, profile: CodeRepoCfg, version: str, *,
                       tag: str = "",
                       release_date: str = "", insecure: bool = False,
                       base_url: str = DEFAULT_DOWNLOAD_BASE,
                       api_base: str = DEFAULT_API_BASE,
                       reindex: bool = False) -> bool:
    """更新一个 GitHub tag 快照（下载/解压/日期/索引；失败保留旧快照与 meta）。"""
    tag = str(tag or version).strip()
    old = code.version_info(version)
    old_commit = str(old.get("commit") or "")
    dest_zip = code.zips_dir / f"{version}.zip"
    snap_dir = code.snapshots_dir / version

    # 1) 下载 zip（已存在且快照/meta 完整则跳过；tag 内容不可变，不强制重下）
    need_fetch = not (_is_valid_zip(dest_zip) and snap_dir.is_dir()
                      and any(snap_dir.iterdir()) and old_commit)
    actual_ref = str(old.get("ref") or tag)
    if need_fetch:
        fetched_ref = ""
        for ref in _tag_ref_candidates(profile, tag):
            if _is_valid_zip(dest_zip):
                fetched_ref = ref
                break
            download_zip(profile.repo, ref, dest_zip, insecure=insecure,
                         base_url=base_url, ref_type="tag", force=dest_zip.exists())
            if _is_valid_zip(dest_zip):
                fetched_ref = ref
                break
        if not _is_valid_zip(dest_zip):
            print(f"[warn] {profile.id}@{tag}: 下载失败且无本地 zip，跳过（保留已有快照）")
            return False
        actual_ref = fetched_ref or tag
    elif old.get("ref"):
        actual_ref = str(old["ref"])

    # 2) 解压（快照缺失时；或旧 meta 缺失但 zip 在）
    if not snap_dir.is_dir() or not any(snap_dir.iterdir()):
        try:
            extract_zip_to_snapshot(dest_zip, snap_dir)
        except Exception as e:
            print(f"[warn] {profile.id}@{tag}: 解压失败（保留已有快照）: {e}")
            return False

    # 3) 日期/commit：旧 meta 已有同 commit 的 commit_date 时复用；否则查 API
    commit = old_commit
    commit_date = str(old.get("commit_date") or "") if old_commit else ""
    if not commit_date:
        info = github_commit_info(profile.repo, actual_ref,
                                  insecure=insecure, api_base=api_base)
        if info:
            commit = commit or str(info.get("commit") or "")
            commit_date = str(info.get("commit_date") or "")
    meta = _tag_meta(profile, version, commit=commit, commit_date=commit_date,
                     tag_date=commit_date, release_date=release_date, old=old,
                     ref=actual_ref)
    write_version_meta(code, profile, version, meta)

    # 4) 索引（幂等；--reindex 强制）
    try:
        n = code.build_index_for_version(version, force=reindex)
        if n is not None:
            print(f"[repo] {profile.id}@{version} 符号索引 {n} 个文件（快照 {snap_dir}）")
    except Exception as e:
        print(f"[warn] {profile.id}@{version} 建索引失败: {e}")
    return True


def _update_gitcode_tag(code: VersionedCode, profile: CodeRepoCfg, version: str, *,
                        tag: str = "",
                        insecure: bool = False, git_base: str = DEFAULT_GIT_BASE,
                        reindex: bool = False) -> bool:
    """更新一个 GitCode tag 快照（浅克隆/日期/索引；失败保留旧快照与 meta）。"""
    tag = str(tag or version).strip()
    old = code.version_info(version)
    old_commit = str(old.get("commit") or "")
    snap_dir = code.snapshots_dir / version
    if snap_dir.is_dir() and any(snap_dir.iterdir()) and old_commit:
        # 已存在且 meta 有 commit：tag 不可变，直接刷新 meta（日期沿用）与索引
        meta = _tag_meta(profile, version, commit=old_commit,
                         commit_date=str(old.get("commit_date") or ""),
                         tag_date=str(old.get("tag_date") or ""),
                         release_date=str(old.get("release_date") or ""), old=old,
                         ref=str(old.get("ref") or tag))
        write_version_meta(code, profile, version, meta)
        try:
            n = code.build_index_for_version(version, force=reindex)
            if n is not None:
                print(f"[repo] {profile.id}@{version} 符号索引 {n} 个文件（快照 {snap_dir}）")
        except Exception as e:
            print(f"[warn] {profile.id}@{version} 建索引失败: {e}")
        return True
    info = gitcode_fetch_snapshot(profile.repo, tag, snap_dir,
                                  safe_repo_slug(profile.id), insecure=insecure,
                                  git_base=git_base, is_branch=False)
    if not info:
        print(f"[warn] {profile.id}@{tag}: 抓取失败，跳过（保留已有快照）")
        return False
    commit = str(info.get("commit") or old_commit)
    commit_date = str(info.get("commit_date") or old.get("commit_date") or "")
    tag_date = str(info.get("tag_date") or commit_date or old.get("tag_date") or "")
    meta = _tag_meta(profile, version, commit=commit, commit_date=commit_date,
                     tag_date=tag_date, release_date=str(old.get("release_date") or ""),
                     old=old, ref=tag)
    write_version_meta(code, profile, version, meta)
    changed = bool(old_commit and commit and old_commit != commit)
    try:
        n = code.build_index_for_version(version, force=reindex or changed)
        if n is not None:
            print(f"[repo] {profile.id}@{version} 符号索引 {n} 个文件（快照 {snap_dir}）")
    except Exception as e:
        print(f"[warn] {profile.id}@{version} 建索引失败: {e}")
    return True


def update_main_snapshot(code: VersionedCode, profile: CodeRepoCfg, *,
                         insecure: bool = False,
                         base_url: str = DEFAULT_DOWNLOAD_BASE,
                         api_base: str = DEFAULT_API_BASE,
                         git_base: str = DEFAULT_GIT_BASE,
                         reindex: bool = False) -> Optional[dict]:
    """刷新 main 分支快照：先查 HEAD；未变不重下；变了才重下并重建 main 索引。

    网络失败/解压失败 → 返回 None，已有 snapshots/main 与 meta 原样保留。
    """
    host = (profile.host or "github").lower()
    old = code.version_info("main")
    old_commit = str(old.get("commit") or "")

    if host == "gitcode":
        branch, head = gitcode_default_branch(profile.repo, profile.main_ref,
                                              insecure=insecure, git_base=git_base)
        if not branch:
            print(f"[warn] {profile.id}: 无法探测 main 分支（保留已有快照/meta）")
            return None
        snap_dir = code.snapshots_dir / "main"
        if head and old_commit == head and snap_dir.is_dir() and any(snap_dir.iterdir()):
            meta = _main_meta(profile, branch, commit=head,
                              commit_date=str(old.get("commit_date") or ""), old=old)
            write_version_meta(code, profile, "main", meta)
            try:
                n = code.build_index_for_version("main", force=reindex)
                if n is not None:
                    print(f"[repo] {profile.id}@main 符号索引 {n} 个文件（HEAD 未变）")
            except Exception as e:
                print(f"[warn] {profile.id}@main 建索引失败: {e}")
            return meta
        info = gitcode_fetch_snapshot(profile.repo, branch, snap_dir,
                                      safe_repo_slug(profile.id), insecure=insecure,
                                      git_base=git_base, is_branch=True)
        if not info:
            print(f"[warn] {profile.id}: main 抓取失败（保留已有快照/meta）")
            return None
        commit = str(info.get("commit") or head or old_commit)
        commit_date = str(info.get("commit_date") or "")
        meta = _main_meta(profile, branch, commit=commit, commit_date=commit_date, old=old)
        write_version_meta(code, profile, "main", meta)
        try:
            n = code.build_index_for_version("main", force=True)
            if n is not None:
                print(f"[repo] {profile.id}@main 符号索引 {n} 个文件")
        except Exception as e:
            print(f"[warn] {profile.id}@main 建索引失败: {e}")
        return meta

    # GitHub：默认分支（API 优先，git ls-remote 兜底）
    branch = profile.main_ref or github_default_branch(profile.repo, insecure=insecure,
                                                       api_base=api_base)
    if not branch:
        branch, _ = _git_default_branch(_git_url(profile.repo, DEFAULT_GITHUB_GIT_BASE),
                                        insecure=insecure)
    if not branch:
        print(f"[warn] {profile.id}: 无法探测 main 分支（保留已有快照/meta）")
        return None
    info = github_commit_info(profile.repo, branch, insecure=insecure, api_base=api_base)
    head = str(info.get("commit") or "")
    if not head:
        head = _git_head_sha(_git_url(profile.repo, DEFAULT_GITHUB_GIT_BASE), branch,
                             insecure=insecure)
    if not head:
        print(f"[warn] {profile.id}: 取 main HEAD 失败（保留已有快照/meta）")
        return None
    snap_dir = code.snapshots_dir / "main"
    if old_commit == head and snap_dir.is_dir() and any(snap_dir.iterdir()):
        meta = _main_meta(profile, branch, commit=head,
                          commit_date=str(info.get("commit_date") or old.get("commit_date") or ""),
                          old=old)
        write_version_meta(code, profile, "main", meta)
        try:
            n = code.build_index_for_version("main", force=reindex)
            if n is not None:
                print(f"[repo] {profile.id}@main 符号索引 {n} 个文件（HEAD 未变）")
        except Exception as e:
            print(f"[warn] {profile.id}@main 建索引失败: {e}")
        return meta
    dest_zip = code.zips_dir / "main.zip"
    ok = download_zip(profile.repo, branch, dest_zip, insecure=insecure,
                      base_url=base_url, ref_type="branch", force=True)
    if not ok:
        print(f"[warn] {profile.id}: main 下载失败（保留已有快照/meta）")
        return None
    try:
        extract_zip_to_snapshot(dest_zip, snap_dir)
    except Exception as e:
        print(f"[warn] {profile.id}: main 解压失败（保留已有快照/meta）: {e}")
        return None
    meta = _main_meta(profile, branch, commit=head,
                      commit_date=str(info.get("commit_date") or ""),
                      old=old)
    write_version_meta(code, profile, "main", meta)
    try:
        n = code.build_index_for_version("main", force=True)
        if n is not None:
            print(f"[repo] {profile.id}@main 符号索引 {n} 个文件")
    except Exception as e:
        print(f"[warn] {profile.id}@main 建索引失败: {e}")
    return meta


def build_profile(cfg: AppConfig, profile: CodeRepoCfg, *,
                  insecure: bool = False,
                  base_url: str = DEFAULT_DOWNLOAD_BASE,
                  api_base: str = DEFAULT_API_BASE,
                  git_base: str = DEFAULT_GIT_BASE,
                  main_only: bool = False,
                  index_only: bool = False,
                  reindex: bool = False) -> dict:
    """构建单个 profile：main 分支 + 选中 tag 版本；返回摘要（测试可直接调用）。"""
    summary: dict = {"repo": profile.id, "root": "", "versions": [], "main": None,
                     "errors": []}
    if not profile.enabled:
        print(f"[repo] {profile.id}: enabled=false，跳过")
        summary["errors"].append("disabled")
        return summary
    try:
        code = VersionedCode(cfg, repo=profile.id)
    except CodeIndexError as e:
        print(f"[repo] {profile.id}: {e}")
        summary["errors"].append(str(e))
        return summary
    summary["root"] = str(code.root)
    print(f"[repo] === {profile.id} ({profile.host}:{profile.repo}) → {code.root} ===")

    if index_only:
        for v in code.available_versions:
            try:
                n = code.build_index_for_version(v, force=reindex)
                if n is not None:
                    print(f"[repo] {profile.id}@{v} 符号索引 {n} 个文件")
            except Exception as e:
                print(f"[warn] {profile.id}@{v} 建索引失败: {e}")
                summary["errors"].append(f"index:{v}")
        return summary

    # main 始终维护（即使 tags 拉取失败）
    try:
        main_meta = update_main_snapshot(code, profile, insecure=insecure,
                                         base_url=base_url, api_base=api_base,
                                         git_base=git_base, reindex=reindex)
        summary["main"] = main_meta
        if main_meta is None:
            summary["errors"].append("main")
    except Exception as e:
        print(f"[warn] {profile.id}: main 更新异常（保留已有快照/meta）: {e}")
        summary["errors"].append("main")

    if main_only:
        return summary

    versions = _profile_versions(profile, insecure=insecure, api_base=api_base,
                                 git_base=git_base)
    if not versions:
        print(f"[warn] {profile.id}: 未选出任何 tag 版本（检查 min_version/include_rc 或网络）")
    host = (profile.host or "github").lower()
    releases: dict[str, dict] = {}
    if host == "github" and versions:
        releases = github_list_releases(profile.repo, insecure=insecure, api_base=api_base)
    for tag in versions:
        # vllm 旧约定：版本键去前导 v；其余仓版本键=tag 原名
        version = version_key_for_tag(profile, tag)
        try:
            if host == "gitcode":
                ok = _update_gitcode_tag(code, profile, version, tag=tag,
                                         insecure=insecure,
                                         git_base=git_base, reindex=reindex)
            else:
                rel = releases.get(tag) or {}
                if not rel and profile.id == "vllm" and not tag.startswith("v"):
                    rel = releases.get("v" + tag) or {}
                ok = _update_github_tag(
                    code, profile, version, tag=tag,
                    release_date=str(rel.get("release_date") or ""),
                    insecure=insecure, base_url=base_url, api_base=api_base,
                    reindex=reindex)
        except Exception as e:
            print(f"[warn] {profile.id}@{tag} 更新异常（保留已有快照/meta）: {e}")
            ok = False
        if ok:
            if version not in summary["versions"]:
                summary["versions"].append(version)
        else:
            summary["errors"].append(version)
    return summary


# ---------------- 列表/CLI ----------------

def _list_profile(cfg: AppConfig, profile: CodeRepoCfg, *, insecure: bool = False,
                  api_base: str = DEFAULT_API_BASE,
                  git_base: str = DEFAULT_GIT_BASE) -> None:
    try:
        code = VersionedCode(cfg, repo=profile.id)
    except CodeIndexError as e:
        print(f"[repo] {profile.id}: {e}")
        return
    stored = list(code.available_versions)
    tags = _profile_versions(profile, insecure=insecure, api_base=api_base,
                             git_base=git_base)
    versions = [version_key_for_tag(profile, t) for t in tags]
    missing = [v for v in versions if v not in set(stored)]
    main = code.version_info("main")
    print(f"[repo] {profile.id} ({profile.host}:{profile.repo}) root={code.root}")
    print(f"  选中 tag {len(versions)} 个（min_version={profile.min_version or '-'}, "
          f"include_rc={profile.include_rc}）: {versions}")
    print(f"  已存 {len(stored)} 个: {stored}")
    print(f"  缺失 {len(missing)} 个: {missing}")
    if main:
        print(f"  main: ref={main.get('ref') or '-'} commit={main.get('commit') or '-'} "
              f"date={main.get('date') or '-'} (branches={code.branches})")
    elif code.snapshot_exists("main"):
        print("  main: 已预存快照（无 meta；重跑构建补齐日期/分支信息）")
    else:
        print("  main: 未预存")


def _filter_profiles(cfg: AppConfig, repo_ids: Optional[list[str]]) -> list[CodeRepoCfg]:
    profiles = [p for p in (cfg.code.repos or []) if p.enabled]
    if not repo_ids:
        return profiles
    wanted = set(repo_ids)
    known = {p.id for p in (cfg.code.repos or [])}
    for rid in repo_ids:
        if rid not in known:
            print(f"[warn] --repo-id {rid!r} 不在 config.code.repos 中（可用：{sorted(known)}）")
    return [p for p in profiles if p.id in wanted]


def main() -> None:
    ap = argparse.ArgumentParser(description="多仓代码快照构建（最早版本 + main 分支 + 日期）")
    ap.add_argument("--repo-id", action="append", default=None,
                    help="只构建指定 profile id（可多次，如 --repo-id mooncake --repo-id cann/hccl）")
    ap.add_argument("--list", action="store_true",
                    help="只列出选中/已存/缺失版本与 main 信息，不下载")
    ap.add_argument("--main-only", action="store_true", help="只刷新 main 分支快照")
    ap.add_argument("--index-only", action="store_true",
                    help="不下载/不刷新，只重建已存版本符号索引")
    ap.add_argument("--reindex", action="store_true",
                    help="强制重建符号索引（默认幂等：已有索引跳过）")
    ap.add_argument("--insecure", action="store_true",
                    help="跳过 SSL 证书校验（亦可用环境变量 VLLM_KB_INSECURE=1）")
    ap.add_argument("--base-url", default=None,
                    help=f"GitHub codeload 下载源前缀（默认 {DEFAULT_DOWNLOAD_BASE}；"
                         f"亦可用环境变量 VLLM_KB_CODE_BASE）")
    ap.add_argument("--api-base", default=None,
                    help=f"GitHub API 地址（默认 {DEFAULT_API_BASE}；"
                         f"亦可用环境变量 VLLM_KB_CODE_API）")
    ap.add_argument("--git-base", default=None,
                    help=f"GitCode git 基地址（默认 {DEFAULT_GIT_BASE}；"
                         f"亦可用环境变量 VLLM_KB_GITCODE_BASE）")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    insecure = args.insecure or _insecure_from_env()
    base_url = args.base_url or os.environ.get("VLLM_KB_CODE_BASE", DEFAULT_DOWNLOAD_BASE)
    api_base = args.api_base or os.environ.get("VLLM_KB_CODE_API", DEFAULT_API_BASE)
    git_base = args.git_base or os.environ.get("VLLM_KB_GITCODE_BASE", DEFAULT_GIT_BASE)
    if insecure:
        print("[repo] --insecure：跳过 SSL 证书校验（真实业务环境）")
    if base_url != DEFAULT_DOWNLOAD_BASE:
        print(f"[repo] GitHub 下载源 {base_url}")
    if api_base != DEFAULT_API_BASE:
        print(f"[repo] GitHub API {api_base}")
    if git_base != DEFAULT_GIT_BASE:
        print(f"[repo] GitCode 基地址 {git_base}")

    # 代码快照构建不需要 embedding 密钥；require_keys=False 避免未配 key 时无法跑构建
    cfg = AppConfig.load(args.config, require_keys=False)
    profiles = _filter_profiles(cfg, args.repo_id)
    if not profiles:
        print("[repo] 没有可构建的 profile（config.code.repos 为空或全部 disabled）。"
              "单仓旧脚本：build_code_snapshots.py（vllm-ascend）/ build_vllm_snapshots.py（vllm）。")
        return

    if args.list:
        for p in profiles:
            _list_profile(cfg, p, insecure=insecure, api_base=api_base, git_base=git_base)
        return

    summaries = []
    for p in profiles:
        try:
            summaries.append(build_profile(
                cfg, p, insecure=insecure, base_url=base_url, api_base=api_base,
                git_base=git_base, main_only=args.main_only,
                index_only=args.index_only, reindex=args.reindex))
        except Exception as e:
            # 单仓异常不拖垮其余仓（网络/磁盘等）；已有快照/meta 不动
            print(f"[warn] {p.id}: 构建异常（保留已有快照/meta）: {e}")
            summaries.append({"repo": p.id, "root": "", "versions": [], "main": None,
                              "errors": [str(e)]})
    print("[repo] 完成：")
    for s in summaries:
        print(f"  [{s['repo']}] versions={s['versions']} main="
              f"{(s['main'] or {}).get('ref', '-')} errors={s['errors']}")


if __name__ == "__main__":
    main()
