"""自动生成/更新 vllm-ascend 组件配套矩阵（quay 镜像 + GitHub release 自动匹配）。

数据源与自动匹配规则：
1. quay tag 清单（复用 fetch_quay_tags）→ 看护 tag → 按基础版本去重（去平台后缀 -a3/-310p/-openeuler）；
2. 镜像 config Env → **cann** 版本（路径里 cann-X.Y.Z）、SOC 型号、python 版本（进 notes）；
2.5 镜像 build history（buildkit created_by）→ **vllm** 配套版本（官方仓 VLLM_TAG，构建锁定）；
    fork 仓（0day 开发分支镜像）→ vllm_repo/vllm_ref/vllm_base（基线版本），
    锁定 commit 由 clone 层 .git 扫描固化（见 extract_fork_sha）；
3. vllm-ascend GitHub release 说明 → **vllm** 配套版本
   （"aligns ... with upstream vLLM v0.23.0" / "based on vLLM v0.19.1"；
    无说明时启发式：vllm-ascend 版本号跟踪上游 vllm，剥 rc 后缀）；
4. 镜像时间戳与 commit 溯源（回答"这个镜像对应哪个 commit"）：
   - `image_created`：quay tag 最后推送时间（ISO-8601 UTC）；
   - `vllm_commit` / `vllm_commit_date`：镜像锁定的 vllm tag 经 GitHub 解析出的
     commit（`commits/tags/{tag}`）；fork 行改为扫描 clone 层得到的 fork 仓 SHA +
     该 SHA 的 commit 日期（此时 `vllm_commit` 是 fork 仓的 commit，不是官方仓）。

自动无法确定的（npu-driver 等）→ 告警并留空，人工修复：
人工已填写的字段优先保留（merge 时手工非空替换，自动只填空字段）。

镜像 build-info（矩阵主证据，P0 多项目扩展）：
  vllm-ascend 镜像构建末尾写 `/usr/share/vllm-ascend/build-info.json`（schema v2），
  位于 manifest 末尾的小层（实测 ~0.1MB）。`fetch_build_info` 按 manifest digest
  缓存原始快照（data/cache/build_info.json，--refresh-cache 强制刷新），通过
  config history 的 `collect.py` 层定位（回退：从末尾扫描 size<5MB 的层），
  只下载该层 blob 并解析 tar 内 JSON，无需拉整镜像。
  **有 build-info 的镜像只填 build-info 中出现的组件**；`not found`/缺失即缺失，
  不跨平台、不用 env/history/release/requirements 回填。组内多平台 tag 的
  build-info 不同时，保留按 base version 的聚合行，并写 `platforms` 覆盖每个 tag。
  旧镜像（无 build-info）才走 env/buildkit/release/requirements 回退；其中源码
  构建的 mooncake 从 history `MOONCAKE_TAG` + clone URL 提取（install_method=source）。

torch / pytorch-ascend：requirements.txt 提取（本地快照 zip 优先——54 个版本逐
tag 走 GitHub API 会撞未认证限流 60 次/小时；快照由 build_code_snapshots 预拉，
同源同内容），快照未预存的 tag 走 GitHub API 兜底（结果跨运行缓存，tag 内容
不可变 → 永久有效；缓存后全命中时 GitHub API 请求为 0）。

跨运行缓存（data/cache/，--refresh-cache 强制刷新）：
  fork_sha.json             clone 层 digest → 锁定 SHA（层不可变，永久有效；
                            首次扫描后不再重下 75MB 层）
  github_releases.json      release 说明（历史不可变，TTL 7 天兜底新 release）
  github_requirements.json  requirements 兜底结果（含 404，永久有效）
  github_tag_commits.json   tag → commit SHA + 日期（tag 指向的 commit 不可变，永久有效）
  image_config.json         镜像 config 探测结果（键=manifest_digest，内容寻址：
                            digest 不变 = env/history 提取结果不变；tag 重推自动 miss）
  build_info.json           镜像 build-info 原始快照（键=manifest_digest；内容寻址：
                             失败不写/不覆盖旧值；tag 重推自动 miss）
缓存消除三类重复网络成本：镜像 config 逐组探测（无缓存时一次整跑 ~85 分钟的大头）、
fork 层 75MB 下载（业务环境慢链路上分钟级）与
GitHub API 用量（releases ~6 请求 + requirements ~40 请求/次 → 命中后 0）。

用法：
    python scripts/build_companion_matrix.py                 # 下载+匹配+写回+缺口报告
    python scripts/build_companion_matrix.py --strict        # 存在缺口时退出码 1（CI 用）
    python scripts/build_companion_matrix.py --no-write      # 只报告不写回
    python scripts/build_companion_matrix.py --insecure      # 真实业务环境：跳过 SSL 证书校验
    python scripts/build_companion_matrix.py --quay-base http://mirror:8080 --github-base http://mirror/api/v3
        # 业务侧 http 镜像（quay / GitHub API）；亦可用环境变量 VLLM_KB_QUAY_BASE / VLLM_KB_GITHUB_BASE / VLLM_KB_INSECURE
"""
import argparse
import json
import os
import re
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_quay_tags as fq  # noqa: E402

OFFICIAL_VLLM_REPO = "vllm-project/vllm"  # 官方 vllm 仓（非此 owner/name 即视为开发 fork）

COMPANION_FIELDS = ["vllm", "cann", "pytorch", "pytorch-ascend", "npu-driver", "vllm_base"]
# npu-driver(HDK) 与镜像版本不耦合（特定 HDK 有特定问题），缺失符合预期，不计入缺口告警
REQUIRED_FIELDS = ["vllm", "cann", "pytorch", "pytorch-ascend"]

# tag 平台后缀（同 base 版本的变体归组；cann 同系列回退按此口径）：
# -310p/-a3/-a5/-a2 = 机器型号；-openeuler = **openEuler 系统打包**（无该后缀 = ubuntu，
# 是 OS 维度、与机器型号正交——2026-10 业务澄清）
PLATFORM_SUFFIXES = ("-openeuler", "-310p", "-a3", "-a5", "-a2")
_CANN_RE = re.compile(r"cann-(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
_PYTHON_RE = re.compile(r"python(\d+\.\d+(?:\.\d+)?)")
# 镜像 Env 里的 vllm tag（如 VLLM_TAG=v0.26.0）——比 release 说明更直接的配套证据
_VLLM_TAG_RE = re.compile(r"(?:^|[\s;])VLLM_TAG\s*=\s*v?(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
# ---- buildkit history（created_by）提取：vllm 构建参数三形态 ----
# 形态 1/2：ARG 声明（ARG VLLM_TAG=v0.23.0）或 RUN 内联参数（RUN |5 K=V ... /bin/bash -c ...）
# 值不跨空白：VLLM_COMMIT= 后跟空格即空值（不能吞掉后续的 /bin/bash）
_BK_ARG_RE = re.compile(r"(?:^|[\s;])VLLM_(REPO|TAG|COMMIT)=([^\s]*)", re.IGNORECASE)
# 形态 3：旧式 Dockerfile 把 clone 硬编码在 RUN 命令行（git clone --depth 1 --branch glm52 <url>）
_GIT_CLONE_RE = re.compile(r"git\s+clone\s.*?(?:--branch|-b)\s+(\S+)\s+(\S+)", re.IGNORECASE)
# github URL -> owner/name（容忍 .git 后缀与 / 路径）
_REPO_SLUG_RE = re.compile(
    r"github\.com[/:]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?=[\s/]|$)",
    re.IGNORECASE,
)
# fork 基线版本：Env VLLM_VERSION / history SETUPTOOLS_SCM_PRETEND_VERSION / 分支名内版本号
_ENV_VLLM_VERSION_RE = re.compile(r"^VLLM_VERSION=v?(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
_PRETEND_VER_RE = re.compile(
    r'SETUPTOOLS_SCM_PRETEND_VERSION="?(v?\d+\.\d+(?:\.\d+)?)', re.IGNORECASE)
# 官方仓 buildkit ref 的版本号形态（v0.23.0 / 0.23.0rc1）；分支名（dev_hy4/glm52）不匹配
_REF_VERSION_RE = re.compile(r"^v?(\d+\.\d+(?:\.\d+)?(?:rc\d+)?)")
_UPSTREAM_VLLM_RE = re.compile(
    r"(?i)(?:upstream\s+vllm|based\s+on\s+vllm|align(?:ing|s)?\s+the\s+plugin\s+with\s+upstream\s+vllm)"
    r"[^\d]*v?(\d+\.\d+(?:\.\d+)?)"
)
_VLLM_ANY_RE = re.compile(r"(?i)\bvllm\s+v?(\d+\.\d+(?:\.\d+)?)")
_BASE_VERSION_RE = re.compile(r"^v?(\d+\.\d+(?:\.\d+)?)")

# ---- build-info（镜像构建末尾 /usr/share/vllm-ascend/build-info.json，schema v2）----
# 快照形态：{"schema_version": 2, "build": {"dockerfile": "Dockerfile.a5"},
#            "architecture": "x86_64", "components": {"cann": {"version": ...}, ...}}
_BUILD_INFO_PATH = "usr/share/vllm-ascend/build-info.json"
_BUILD_INFO_SCHEMA = 2
_BUILD_INFO_SMALL_LAYER = 5 * 1024 * 1024   # 末尾小层扫描上限（build-info 层 ~0.1MB）
# build-info 中探针未取到的哨兵值（collect.py: 退出码 3 -> "not found"；其他失败 -> "unknown"）
_BUILD_INFO_MISSING = {
    "", "not found", "not_found", "notfound", "unknown",
    "n/a", "na", "none", "null", "-",
}
# build-info 原始组件键 -> 规范组件键（其余同名；framework_pt_adapter 即 torch-npu）
_BUILD_INFO_CANONICAL = {
    "vllm_ascend": "vllm_ascend",
    "vllm-ascend": "vllm_ascend",
    "framework_pt_adapter": "torch_npu",
    "pytorch-ascend": "torch_npu",
    "torch-npu": "torch_npu",
    "torch_npu": "torch_npu",
    "triton_ascend": "triton_ascend",
    "triton-ascend": "triton_ascend",
    "npu_driver": "npu_driver",
    "npu-driver": "npu_driver",
}
# 旧固定列 <- build-info 规范组件（有 build-info 时 legacy 列只从这些组件填）
_BUILD_INFO_LEGACY = {
    "vllm-ascend": "vllm_ascend",
    "vllm": "vllm",
    "cann": "cann",
    "pytorch": "torch",
    "pytorch-ascend": "torch_npu",
    "npu-driver": "npu_driver",
}
# 平台标签：机器型号 + OS（与 CI suffix 对应：''->a2, openeuler->a2-openeuler, a3, a3-openeuler ...）
_PLATFORM_ARCHES = ("a2", "a3", "a5", "310p")
_PLATFORM_NIGHTLY_TOKENS = ("nightly", "ntightly", "daily")
_EVIDENCE_ORDER = ["build-info", "image history", "env", "release", "requirements"]
# 旧镜像源码构建 mooncake：history 的 ARG/内联 MOONCAKE_TAG + clone URL
_MOONCAKE_TAG_RE = re.compile(
    r"(?:^|[\s;\"'])MOONCAKE_TAG\s*=\s*[\"']?([^\s\"'\\;]+)", re.IGNORECASE)
_MOONCAKE_PIP_RE = re.compile(
    r"mooncake-transfer-engine-npu\s*={2,3}\s*[\"']?([^\s\"';&|\\]+)", re.IGNORECASE)
_MOONCAKE_URL_RE = re.compile(r"https?://[^\s\"'\\]+", re.IGNORECASE)


# ---------------- tag 处理 ----------------

def strip_platform_suffix(tag: str) -> str:
    """去掉平台/OS 后缀，得到基础版本（v0.18.0-a3-openeuler -> v0.18.0；kimi-k3-a3 -> kimi-k3）。"""
    base = tag
    changed = True
    while changed:
        changed = False
        for suf in PLATFORM_SUFFIXES:
            if base.endswith(suf):
                base = base[: -len(suf)]
                changed = True
    return base


def group_base_versions(tags: list[dict]) -> dict[str, list[dict]]:
    """看护 tag 按基础版本分组（同一版本的平台变体归一组）。"""
    groups: dict[str, list[dict]] = {}
    for t in tags:
        if not fq.is_managed(t["name"]):
            continue
        groups.setdefault(strip_platform_suffix(t["name"]), []).append(t)
    return groups


def pick_representative(group: list[dict]) -> dict:
    """优先取无平台后缀的原名 tag（如 v0.18.0），否则取排序后第一个。"""
    base = strip_platform_suffix(group[0]["name"])
    for t in group:
        if t["name"] == base:
            return t
    return sorted(group, key=lambda t: t["name"])[0]


# ---------------- quay 镜像 env ----------------

def _quay_api(qbase: str) -> str:
    """quay API 前缀（业务侧镜像时替换域名）。"""
    return f"{qbase.rstrip('/')}/api/v1/repository/ascend/vllm-ascend"


def _quay_v2(qbase: str) -> str:
    return f"{qbase.rstrip('/')}/v2/ascend/vllm-ascend"


def get_quay_token(insecure: bool = False, qbase: str = "https://quay.io",
                   timeout: int = 30, max_retries: int = 3) -> str:
    """拉取 quay pull token（整个矩阵的入口，失败即整步失败）。

    默认重试 3 次：实测这一步的失败是"注册表代理掐 TLS"（`SSLError/SSLEOFError`，
    每次约 10s；`get_session` 内部已带"直连重试"兜底）与瞬时抖动。矩阵一次整跑约 85 分钟，
    不该在第一步就把整步判死（该步骤在 deploy 里非致命，但重跑成本高）。
    """
    from vllm_kb.net import get_session, parse_json

    last: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            r = get_session(insecure).get(
                f"{qbase.rstrip('/')}/v2/auth",
                params={"service": "quay.io", "scope": "repository:ascend/vllm-ascend:pull"},
                timeout=timeout,
            )
            r.raise_for_status()
            return parse_json(r, "quay token 响应")["token"]
        except Exception as e:   # noqa: BLE001 —— 网络类失败一律重试，原因原样带出
            last = e
            if attempt < max_retries:
                wait = 2 * attempt
                print(f"[quay] /v2/auth 失败（第 {attempt}/{max_retries} 次）："
                      f"{type(e).__name__}: {str(e)[:100]}；{wait}s 后重试", flush=True)
                time.sleep(wait)
    raise RuntimeError(
        f"quay /v2/auth 连续 {max_retries} 次失败（最后一次 {type(last).__name__}: {last}）"
    ) from last


def fetch_image_config(tag_info: dict, token: str, timeout: int = 60, max_retries: int = 4,
                       insecure: bool = False, qbase: str = "https://quay.io",
                       with_layer_sizes: bool = False) -> dict:
    """拉取镜像 config（manifest list -> amd64 子清单 -> config blob）。

    返回 {"env": [...], "history": [{"created_by": str, "empty_layer": bool}, ...],
    "layers": [digest, ...]}；失败返回全空。history 的 created_by 含 buildkit 构建参数
    （ARG 值 / RUN 内联参数 / git clone 命令行），是 vllm 配套版本与 fork 仓信息
    的最直接证据（Env 里通常没有）；layers 为子 manifest 层 digest 列表（按序对应
    history 非空条目，供 clone 层定位）。

    默认 60s / 4 次（原 30s / 3 次）：config blob 由 quay 302 到 `cdn0N.quay.io`，
    实测同一 URL 在抖动的链路上有 **0.6s 成功**、也有 **90s 读超时**（连续 3 次全废），
    30s 会把能拿到的证据误判为缺失（config 一空，该行的 vllm 配套版本 / fork 信息就没了）。

    令牌过期自愈：quay 的 pull token 是 JWT，实测 `exp - iat = 3600` 秒；整个矩阵
    长跑（实测一次 5149 秒）必然跨过有效期，之后所有 blob 请求返回 401
    （日志里表现为"从某个 tag 起集体 401 UNAUTHORIZED"）。收到 401 就换新令牌再试，
    而不是把过期当"这个 tag 没有 config"。
    """
    from vllm_kb.net import get_session

    digest = tag_info["manifest_digest"]
    session = get_session(insecure)
    api = _quay_api(qbase)
    v2 = _quay_v2(qbase)
    for attempt in range(max_retries + 1):
        try:
            m = session.get(f"{api}/manifest/{digest}", timeout=timeout)
            m.raise_for_status()
            md = json.loads(m.json()["manifest_data"])
            if md.get("manifests"):
                arch = next(
                    (x for x in md["manifests"] if x["platform"].get("architecture") == "amd64"),
                    md["manifests"][0],
                )
                cm = session.get(f"{api}/manifest/{arch['digest']}", timeout=timeout)
                cm.raise_for_status()
                md = json.loads(cm.json()["manifest_data"])
            cfg_digest = md["config"]["digest"]
            blob_url = f"{v2}/blobs/{cfg_digest}"
            blob = session.get(blob_url,
                               headers={"Authorization": "Bearer " + token},
                               timeout=timeout)
            if getattr(blob, "status_code", 200) == 401:
                token = get_quay_token(insecure=insecure, qbase=qbase)
                print(f"[matrix] {tag_info['name']} 令牌已过期(401)，换新令牌重发", flush=True)
                # 换完立刻重发（不消耗重试预算）：401 说的是令牌过期，不是这个 tag 有问题
                blob = session.get(blob_url,
                                   headers={"Authorization": "Bearer " + token},
                                   timeout=timeout)
            blob.raise_for_status()
            cfg = blob.json()
            env = cfg.get("config", {}).get("Env", []) or []
            history = [
                {
                    "created_by": str(h.get("created_by") or ""),
                    "empty_layer": bool(h.get("empty_layer")),
                }
                for h in cfg.get("history", []) or []
            ]
            layers = [str(l.get("digest") or "") for l in md.get("layers", []) or []]
            out = {"env": [str(e) for e in env], "history": history, "layers": layers}
            if with_layer_sizes:
                # 层大小供 build-info 小层扫描；默认返回形态保持旧接口不变
                out["layer_sizes"] = [int(l.get("size") or 0)
                                      for l in md.get("layers", []) or []]
            return out
        except Exception as e:
            if attempt == max_retries:
                print(f"[matrix] 拉取 {tag_info['name']} 镜像 config 失败: {e}")
                return {"env": [], "history": [], "layers": []}
            wait = 2 ** attempt
            print(f"[matrix] {tag_info['name']} 拉取失败({e})，{wait}s 后重试", flush=True)
            time.sleep(wait)
    return {"env": [], "history": [], "layers": []}


# ---------------- 镜像 build-info（版本矩阵主证据） ----------------

def platform_from_dockerfile(dockerfile: str) -> str:
    """Dockerfile basename -> 平台标签（a2/a3/a5/310p + 可选 -openeuler）。

    CI 8 个 Dockerfile：Dockerfile（A2）、Dockerfile.openEuler（A2 openEuler）、
    Dockerfile.a3/.a5/.310p 及各自 .openEuler 变体；nightly 同构（.nightly.a5）。
    无法识别返回 ''。
    """
    name = str(dockerfile or "").strip()
    if not name:
        return ""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    if not base.lower().startswith("dockerfile"):
        return ""
    tokens = [t.lower() for t in re.split(r"[._\-]+", base) if t][1:]
    arch = ""
    os_ = ""
    for t in tokens:
        if t in _PLATFORM_ARCHES:
            arch = t
        elif t in ("openeuler", "openeuler22", "openeuler24"):
            os_ = "openeuler"
    if not arch:
        # 无机器型号 token：Dockerfile / Dockerfile.openEuler / nightly -> A2；
        # 其他未知 Dockerfile 不猜。
        if all(t in _PLATFORM_NIGHTLY_TOKENS or t == "openeuler" for t in tokens):
            arch = "a2"
        else:
            return ""
    return arch + ("-openeuler" if os_ else "")


def platform_from_tag(tag: str) -> str:
    """tag -> 平台标签（无法从 tag 判断时按 CI 约定默认 A2）。"""
    tokens = [t.lower() for t in re.split(r"[-_]", str(tag or "")) if t]
    arch = ""
    os_ = ""
    for t in tokens:
        if t in _PLATFORM_ARCHES:
            arch = t
        elif t == "openeuler":
            os_ = "openeuler"
    return (arch or "a2") + ("-openeuler" if os_ else "")


def _normalize_build_info_version(raw: str) -> str:
    """版本规范化：去 `+local`（PEP 440 本地段），其余原样保留（CANN .P253 / -beta.2、.postN、v 前缀）。"""
    return re.sub(r"\+.*$", "", str(raw or "").strip()).strip()


def _is_missing_build_info_value(raw) -> bool:
    if raw is None:
        return True
    s = str(raw).strip().lower()
    return s in _BUILD_INFO_MISSING or s.startswith("not found")


def extract_build_info(bi) -> dict:
    """解析 build-info 快照（schema v2）为矩阵组件结构。

    返回 {"components": {canonical: {"version", "raw_version", "commit_sha"}},
          "missing": [canonical, ...], "platform": "a3", "dockerfile": "Dockerfile.a3"}。
    - canonical 映射：vllm_ascend -> vllm_ascend；framework_pt_adapter -> torch_npu；
      其余同名（兼容 vllm-ascend / pytorch-ascend / torch-npu 等旧别名）。
    - `not found` / `unknown` / 空值不写入 components，只记入 missing（诚实缺失）。
    - 版本去 `+local` 后进 version，原值保留在 raw_version。
    """
    out = {"components": {}, "missing": [], "platform": "", "dockerfile": ""}
    if not isinstance(bi, dict):
        return out
    if "components" not in bi and _is_build_info_snapshot(bi.get("build_info")):
        # 兼容 {"build_info": {...}} 包装形态
        bi = bi["build_info"]
    build = bi.get("build") if isinstance(bi.get("build"), dict) else {}
    dockerfile = str(bi.get("dockerfile") or build.get("dockerfile") or "")
    out["dockerfile"] = dockerfile
    out["platform"] = (platform_from_dockerfile(dockerfile)
                       or str(bi.get("platform") or build.get("platform") or ""))
    if isinstance(bi.get("missing"), list):
        # 幂等：输入已是 extract_build_info 结果时保留显式 missing
        out["missing"] = [str(x) for x in bi["missing"] if x]

    raw_components = bi.get("components")
    items: list[tuple[str, object]] = []
    if isinstance(raw_components, dict):
        items = [(str(k), v) for k, v in raw_components.items()]
    elif isinstance(raw_components, list):
        for item in raw_components:
            if not isinstance(item, dict):
                continue
            key = item.get("key") or item.get("name") or item.get("component")
            if not key:
                continue
            fields = item.get("fields") if isinstance(item.get("fields"), dict) else item
            items.append((str(key), fields))

    for raw_key, raw_val in items:
        canonical = _BUILD_INFO_CANONICAL.get(str(raw_key), str(raw_key))
        if not canonical:
            continue
        commit = ""
        if isinstance(raw_val, dict):
            raw_ver = raw_val.get("raw_version")
            if raw_ver is None or (isinstance(raw_ver, str) and not raw_ver.strip()):
                raw_ver = raw_val.get("version")
            if raw_ver is None:
                raw_ver = ""
            commit = (raw_val.get("commit_sha") or raw_val.get("commit")
                      or raw_val.get("sha") or "")
        elif isinstance(raw_val, str):
            raw_ver = raw_val
        else:
            raw_ver = ""
        if _is_missing_build_info_value(raw_ver):
            if canonical not in out["missing"]:
                out["missing"].append(canonical)
            out["components"].pop(canonical, None)
            continue
        raw_text = str(raw_ver).strip()
        commit_text = str(commit or "").strip()
        if _is_missing_build_info_value(commit_text):
            commit_text = ""
        out["components"][canonical] = {
            "version": _normalize_build_info_version(raw_text),
            "raw_version": raw_text,
            "commit_sha": commit_text,
        }
        if canonical in out["missing"]:
            out["missing"].remove(canonical)
    return out


def _locate_build_info_layers(history: list, layers: list,
                              layer_sizes: list | None = None) -> list[int]:
    """定位 build-info 所在层的候选索引（按优先级）。

    1. history 非空条目中 `created_by` 含 `collect.py` 的层（history 非空条目与
       layers 按序一一对应，empty_layer=True 不占层）；
    2. 从末尾向前扫描 size < 5MB 的小层（build-info 在末尾 ~0.1MB 层；size 未知
       时也作为候选，兼容旧调用/测试）。
    """
    n = len(layers or [])
    if n == 0:
        return []
    candidates: list[int] = []
    j = -1
    for h in history or []:
        if not isinstance(h, dict):
            continue
        if h.get("empty_layer"):
            continue
        j += 1
        cb = str(h.get("created_by") or "")
        if "collect.py" in cb.lower() and 0 <= j < n and j not in candidates:
            candidates.append(j)
    sizes = list(layer_sizes or [])
    for idx in range(n - 1, -1, -1):
        size = sizes[idx] if idx < len(sizes) else None
        try:
            size = int(size) if size is not None else None
        except (TypeError, ValueError):
            size = None
        if size is not None and size > 0 and size >= _BUILD_INFO_SMALL_LAYER:
            continue
        if idx not in candidates:
            candidates.append(idx)
    return candidates


def _extract_build_info_from_tar(data: bytes):
    """从层 tar（gzip 或未压缩）中读取 /usr/share/vllm-ascend/build-info.json。"""
    import gzip
    import io
    import tarfile

    if not data:
        return None
    for open_ in (lambda: gzip.GzipFile(fileobj=io.BytesIO(data)),
                  lambda: io.BytesIO(data)):
        try:
            tf = tarfile.open(fileobj=open_(), mode="r|")
        except (OSError, EOFError, tarfile.ReadError):
            continue
        try:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name.lstrip("./").lower()
                if not name.endswith(_BUILD_INFO_PATH):
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                try:
                    obj = json.loads(f.read().decode("utf-8", "replace"))
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    return obj
        except (OSError, EOFError, tarfile.ReadError):
            continue
        finally:
            try:
                tf.close()
            except Exception:
                pass
    return None


def _download_build_info_layer(session, v2: str, layer_digest: str, token: str,
                               timeout: int = 60, insecure: bool = False,
                               qbase: str = "https://quay.io"):
    """下载单个层 blob 并解析 build-info；401 换令牌重试一次。"""
    url = f"{v2}/blobs/{layer_digest}"
    headers = {"Authorization": "Bearer " + token}
    last: Exception | None = None
    for attempt in range(2):
        try:
            r = session.get(url, headers=headers, timeout=timeout)
            if getattr(r, "status_code", 200) == 401 and attempt == 0:
                token = get_quay_token(insecure=insecure, qbase=qbase)
                headers = {"Authorization": "Bearer " + token}
                continue
            r.raise_for_status()
            data = getattr(r, "content", None)
            if not isinstance(data, (bytes, bytearray)):
                data = b"".join(r.iter_content(1 << 20))
            return _extract_build_info_from_tar(bytes(data))
        except Exception as e:   # noqa: BLE001 —— 网络/解析失败交给调用方静默降级
            last = e
            if attempt == 0:
                time.sleep(1)
    if last is not None:
        raise last
    return None


def fetch_build_info(tag_info: dict, token: str, timeout: int = 60, max_retries: int = 4,
                     insecure: bool = False, qbase: str = "https://quay.io",
                     refresh: bool = False, refresh_cache: bool = False,
                     cfg: dict | None = None, cache_only: bool = False):
    """获取镜像 build-info 快照；无/失败返回 None（不抛、不写缓存）。

    - 缓存：data/cache/build_info.json，键=manifest_digest（内容寻址；tag 重推自动
      miss）；`refresh`/`refresh_cache` 强制重抓；失败不缓存、不覆盖旧值。
    - 层定位：优先 history `collect.py` 层，回退从末尾扫描 size<5MB 的层；
      只下载该层 blob（~0.1MB），不拉整镜像。
    - cfg：调用方已拿到的 `fetch_image_config` 结果（含 history/layers/layer_sizes）；
      传入可复用 config 探测，避免重复拉 manifest/config。cfg 无 layers 时直接
      返回 None（不触网；兼容只 mock config 的旧测试/旧缓存）。
    - cache_only=True：只查缓存，不触网（build_rows 在 config 缓存命中时用）。
    """
    from vllm_kb.net import get_session

    digest = str((tag_info or {}).get("manifest_digest") or "")
    refresh = bool(refresh or refresh_cache)
    if not refresh and digest:
        cache = _cache_load(_BUILD_INFO_CACHE)
        hit = _cached_build_info_value(cache.get(digest) if isinstance(cache, dict) else None)
        if hit is not None:
            return hit
    if cache_only:
        return None
    if cfg is not None and _is_build_info_snapshot(cfg.get("build_info")):
        # 兼容：config 结果已内嵌 build-info（合并式抓取/测试替身）
        bi = cfg["build_info"]
        if digest:
            cache = _cache_load(_BUILD_INFO_CACHE)
            if not isinstance(cache, dict):
                cache = {}
            cache[digest] = bi
            _cache_save(_BUILD_INFO_CACHE, cache)
        return bi
    if cfg is None:
        cfg = fetch_image_config(tag_info, token, timeout=timeout, max_retries=max_retries,
                                 insecure=insecure, qbase=qbase, with_layer_sizes=True)
    layers: list[str] = []
    derived_sizes: list[int] = []
    for x in (cfg.get("layers") or []):
        if isinstance(x, dict):
            layers.append(str(x.get("digest") or ""))
            derived_sizes.append(int(x.get("size") or 0))
        else:
            layers.append(str(x))
            derived_sizes.append(0)
    if not layers:
        return None
    history = list(cfg.get("history") or [])
    layer_sizes = list(cfg.get("layer_sizes") or [])
    if not layer_sizes and any(derived_sizes):
        layer_sizes = derived_sizes
    indices = _locate_build_info_layers(history, layers, layer_sizes)
    if not indices:
        return None
    try:
        session = get_session(insecure)
    except Exception:   # noqa: BLE001 —— 建会话失败静默降级
        return None
    v2 = _quay_v2(qbase)
    for idx in indices:
        layer_digest = layers[idx]
        if not layer_digest:
            continue
        try:
            bi = _download_build_info_layer(session, v2, layer_digest, token,
                                            timeout=timeout, insecure=insecure, qbase=qbase)
        except Exception:   # noqa: BLE001 —— 单层失败尝试下一候选；全部失败静默 None
            bi = None
        if _is_build_info_snapshot(bi):
            if digest:
                cache = _cache_load(_BUILD_INFO_CACHE)
                if not isinstance(cache, dict):
                    cache = {}
                cache[digest] = bi
                _cache_save(_BUILD_INFO_CACHE, cache)
            return bi
    return None


def _repo_slug(url: str) -> str:
    """github 仓库 URL -> owner/name（https://github.com/a/b.git -> a/b）。非 github 域返回 ''。"""
    m = _REPO_SLUG_RE.search(url or "")
    return f"{m.group(1)}/{m.group(2)}" if m else ""


def extract_buildkit_info(history: list) -> dict:
    """从镜像 build history 的 created_by 提取 vllm 构建参数（三形态）。

    1. ARG 声明：ARG VLLM_REPO=... / ARG VLLM_TAG=... / ARG VLLM_COMMIT=...
    2. RUN 内联参数：RUN |N K=V ... /bin/bash -c ...（buildkit 携带的 ARG 值，
       同一参数会在多条 history 重复出现，取首个非空）
    3. 旧式硬编码：git clone --depth 1 --branch <ref> <url>（ref/url 写死在命令行）

    返回 {repo, ref, commit, is_fork}：repo 为 owner/name（空=未识别）；
    is_fork = repo 非空且非官方仓（0day 开发分支镜像）。
    """
    repo_url = ref = commit = ""
    clone_ref = clone_url = ""
    for h in history:
        cb = h.get("created_by", "") if isinstance(h, dict) else str(h or "")
        if not cb:
            continue
        m = _GIT_CLONE_RE.search(cb)
        if m and not clone_ref:
            r, u = m.group(1), m.group(2)
            # `-b $VLLM_TAG $VLLM_REPO` 形态是 shell 变量，非真实值（真实值由 ARG 提供）
            if not r.startswith("$") and not u.startswith("$"):
                clone_ref, clone_url = r, u
        for km in _BK_ARG_RE.finditer(cb):
            key, val = km.group(1).upper(), km.group(2)
            if key == "REPO" and val and not repo_url:
                repo_url = val
            elif key == "TAG" and val and not ref:
                ref = val
            elif key == "COMMIT" and val and not commit:
                commit = val
    if not ref and clone_ref:
        ref = clone_ref
    if not repo_url and clone_url:
        repo_url = clone_url
    slug = _repo_slug(repo_url)
    return {
        "repo": slug,
        "ref": ref,
        "commit": commit,
        "is_fork": bool(slug) and slug != OFFICIAL_VLLM_REPO,
    }


def _fork_base_version(env: list[str], history: list, ref: str) -> str:
    """fork 镜像的 vllm 基线版本（fork 分支基于的官方版本），三重回退：

    Env VLLM_VERSION（如 hy4 镜像）→ history SETUPTOOLS_SCM_PRETEND_VERSION（pip 安装层）
    → 分支名内嵌版本号。均无证据时返回 ''（vllm 字段留空待人工）。
    """
    for e in env:
        m = _ENV_VLLM_VERSION_RE.match(e)
        if m:
            return m.group(1)
    for h in history:
        cb = h.get("created_by", "") if isinstance(h, dict) else str(h or "")
        m = _PRETEND_VER_RE.search(cb)
        if m:
            return m.group(1).lstrip("v")
    m = _REF_VERSION_RE.match(ref or "")
    return m.group(1) if m else ""


def extract_from_image(env: list[str], history: list) -> dict[str, str]:
    """从镜像 config（Env + build history）提取配套信息。

    - Env：cann 版本 / SOC 型号 / python 版本 / vllm_tag（少见）
    - history created_by（buildkit 参数）：
      - 官方仓 + 版本号 ref → vllm_tag（构建锁定，最高优先级证据）
      - fork 仓 → vllm_repo / vllm_ref / vllm_base（基线版本）/ vllm_commit
    """
    out = extract_from_env(env)
    out["vllm_tag_src"] = "镜像env(VLLM_TAG)" if out["vllm_tag"] else ""
    bk = extract_buildkit_info(history)
    out["vllm_repo"] = bk["repo"]
    out["vllm_ref"] = bk["ref"]
    out["vllm_commit"] = bk["commit"]
    out["is_fork"] = bk["is_fork"]
    if not bk["is_fork"] and bk["ref"] and not bk["commit"]:
        # 官方仓 + 版本号 ref：buildkit 锁定的配套版本（v0.23.0 -> 0.23.0）
        m = _REF_VERSION_RE.match(bk["ref"])
        if m and not out["vllm_tag"]:
            out["vllm_tag"] = m.group(1)
            out["vllm_tag_src"] = "镜像buildkit(VLLM_TAG)"
    out["vllm_base"] = _fork_base_version(env, history, bk["ref"]) if bk["is_fork"] else ""
    return out


def extract_mooncake_from_history(history: list) -> dict:
    """从旧镜像 build history 提取 Mooncake 证据（无 build-info 时才用）。

    - 源码构建（v0.11–v0.22）：`ARG MOONCAKE_TAG=v0.3.9` + `git clone ... kvcache-ai/Mooncake`
      -> version/raw_version=MOONCAKE_TAG，install_method=source，source_url=clone URL；
    - pip 安装（v0.23+）：`MOONCAKE_TAG=0.3.11.post1` + `pip install
      mooncake-transfer-engine-npu==...` -> install_method=pip；
    - 无 `MOONCAKE_TAG` 且无字面 pip 版本（如 v0.9.0-dsv3.2 本地 wheel、v0.9.1/v0.10
      无 mooncake）-> 返回 {}，不伪造。
    """
    tag = ""
    pip_ver = ""
    source_url = ""
    pip_seen = False
    source_seen = False
    for h in history or []:
        cb = h.get("created_by", "") if isinstance(h, dict) else str(h or "")
        if not cb:
            continue
        low = cb.lower()
        if not tag:
            for m in _MOONCAKE_TAG_RE.finditer(cb):
                val = m.group(1).strip().strip("\"'")
                if val and not val.startswith("$") and not _is_missing_build_info_value(val):
                    tag = val
                    break
        if not pip_ver:
            m = _MOONCAKE_PIP_RE.search(cb)
            if m:
                val = m.group(1).strip().strip("\"'")
                if val and not val.startswith("$") and not _is_missing_build_info_value(val):
                    pip_ver = val
        if not source_url and "mooncake" in low:
            for u in _MOONCAKE_URL_RE.findall(cb):
                ul = u.lower()
                if "mooncake" in ul and ("git clone" in low or "kvcache-ai/mooncake" in ul):
                    u = u.rstrip("),;&#")
                    if u.lower().endswith(".git"):
                        u = u[:-4]
                    source_url = u
                    break
        if "mooncake-transfer-engine" in low and "pip install" in low:
            pip_seen = True
        if "git clone" in low and "mooncake" in low:
            source_seen = True
    version = tag or pip_ver
    if not version:
        return {}
    install_method = ""
    if source_url or source_seen:
        install_method = "source"
    elif pip_seen or pip_ver:
        install_method = "pip"
    return {
        "version": _normalize_build_info_version(version),
        "raw_version": version,
        "install_method": install_method,
        "source_url": source_url,
    }


# ---------------- fork 锁定 SHA（clone 层扫描） ----------------
# 背景：0day fork 镜像按分支构建（git clone --branch X），分支会推进，但镜像层内
# 的 .git（depth 1 浅克隆）固化了构建时的 commit——这是"镜像内实际代码"的唯一
# 可靠锚点（GitHub 分支 HEAD 会漂移，buildkit 参数里也只有分支名）。

# 包管理器前缀（出现在 git clone 之前的复合命令层，非 clone 专属层）
_PKG_MGRS = ("apt-get", "yum ", "dnf ")


def _is_dedicated_clone_cmd(cb: str) -> bool:
    """created_by 是否为 git clone 专属命令（clone 前无包管理器安装段）。

    hy4 形态：`RUN |4 ... /bin/bash -c git clone --depth 1 ... # buildkit`
    glm5.2 形态：`RUN |2 ... /bin/bash -c git clone --depth 1 --branch glm52 <url> ...`
    反例（排除）：apt-get 复合层 `... /bin/bash -c apt-get update && ... && git clone ...`
    """
    idx = cb.find("git clone")
    if idx < 0:
        return False
    head = cb[:idx]
    return not any(p in head for p in _PKG_MGRS)


def _locate_clone_layer(history: list, layers: list) -> int:
    """定位 git clone 专属层的索引（history 非空条目与 layers 按序一一对应）。

    找不到返回 -1。OCI 规范：带 empty_layer=True 的 history 条目不占层，
    其余按顺序对应 layers[]（实测 hy4-a3 15/15、glm5.2-a3 16/16 对应）。
    """
    j = -1
    for h in history:
        if h.get("empty_layer"):
            continue
        j += 1
        if _is_dedicated_clone_cmd(h.get("created_by", "")):
            return j
    return -1


def _scan_tar_for_git_sha(fileobj) -> str:
    """流式扫 tar 层，读 .git 的锁定 commit。

    证据优先级：shallow（浅克隆根，最可靠）> packed-refs > refs/heads/* > FETCH_HEAD。
    """
    import tarfile

    sha = refs_sha = packed = fetch_head = ""
    tf = tarfile.open(fileobj=fileobj, mode="r|")
    for m in tf:
        if not m.isfile() or m.size > 65536:
            continue
        low = m.name.lower()
        if low.endswith("/.git/shallow") or low == ".git/shallow":
            data = tf.extractfile(m).read().decode("utf-8", "replace").strip()
            if _SHA_VALID_RE.match(data):
                sha = data.lower()
                break
        elif low.endswith("/.git/packed-refs") or low == ".git/packed-refs":
            packed = tf.extractfile(m).read().decode("utf-8", "replace")
        elif "/.git/refs/heads/" in low and not refs_sha:
            data = tf.extractfile(m).read().decode("utf-8", "replace").strip()
            if _SHA_VALID_RE.match(data):
                refs_sha = data.lower()
        elif low.endswith("/.git/fetch_head") or low == ".git/fetch_head":
            fetch_head = tf.extractfile(m).read().decode("utf-8", "replace")
    if sha:
        return sha
    if packed:
        m = re.search(r"^([0-9a-f]{40})\s+refs/", packed, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).lower()
    if refs_sha:
        return refs_sha
    if fetch_head:
        m = re.match(r"\s*([0-9a-f]{40})\b", fetch_head, re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return ""


def _scan_layer_for_git_sha(session, v2: str, layer_digest: str, token: str,
                            timeout: int = 300, qbase: str = "https://quay.io",
                            insecure: bool = False) -> str:
    """下载 clone 层 blob（~75MB）并扫描 .git，返回锁定 commit（失败 ''）。

    流式下载 + 每 10MB 进度行（75MB 层在业务环境慢链路上要跑数分钟，静默会被
    误判为卡死）。先按 gzip 流解（docker 层标准存储格式），失败再按未压缩
    tar 兜底。401 视为令牌过期（长跑必踩，见 fetch_image_config）→ 换新令牌重下一次。
    """
    import gzip
    import io
    import tarfile

    r = session.get(f"{v2}/blobs/{layer_digest}",
                    headers={"Authorization": "Bearer " + token},
                    timeout=timeout, stream=True)
    if getattr(r, "status_code", 200) == 401:
        token = get_quay_token(insecure=insecure, qbase=qbase)
        print("[matrix]    clone 层令牌已过期(401)，换新令牌重下", flush=True)
        r = session.get(f"{v2}/blobs/{layer_digest}",
                        headers={"Authorization": "Bearer " + token},
                        timeout=timeout, stream=True)
    r.raise_for_status()
    buf = io.BytesIO()
    got = 0
    next_mark = 10 << 20
    for chunk in r.iter_content(1 << 20):
        if not chunk:
            continue
        buf.write(chunk)
        got += len(chunk)
        if got >= next_mark:
            print(f"[matrix]    clone 层下载中 {got >> 20} MB ...", flush=True)
            next_mark += 10 << 20
    data = buf.getvalue()
    for open_ in (lambda: gzip.GzipFile(fileobj=io.BytesIO(data)),
                  lambda: io.BytesIO(data)):
        try:
            sha = _scan_tar_for_git_sha(open_())
        except (OSError, EOFError, tarfile.ReadError):
            sha = ""
        if sha:
            return sha
    return ""


def extract_fork_sha(tag_info: dict, token: str, timeout: int = 60, max_retries: int = 4,
                     insecure: bool = False, qbase: str = "https://quay.io",
                     refresh: bool = False) -> dict:
    """扫描 fork 镜像的 git clone 层，读出镜像内实际代码的锁定 commit。

    返回 {"sha": 40-hex 或 "", "layer": 层 digest, "error": 失败原因}。
    层内的 .git 是构建时 git clone 留下的（depth 1），不随 fork 分支推进漂移。

    层 SHA 缓存（data/cache/fork_sha.json）：层 digest 不可变 → 扫描结果永久
    有效，跨运行复用（首次扫描后，即使矩阵未写盘/删掉，也不重下 75MB 层）。
    """
    from vllm_kb.net import get_session

    out = {"sha": "", "layer": "", "error": ""}
    cfg = fetch_image_config(tag_info, token, timeout=timeout, max_retries=max_retries,
                             insecure=insecure, qbase=qbase)
    layers = cfg.get("layers", [])
    j = _locate_clone_layer(cfg.get("history", []), layers)
    if j < 0 or j >= len(layers):
        out["error"] = "未定位到 git clone 层（非 fork 构建形态）"
        return out
    layer_digest = layers[j]
    out["layer"] = layer_digest
    cache = _cache_load(_FORK_SHA_CACHE)
    if not refresh:
        hit = cache.get(layer_digest) or {}
        if hit.get("sha"):
            out["sha"] = hit["sha"]
            return out
    session = get_session(insecure)
    v2 = _quay_v2(qbase)
    for attempt in range(2):
        try:
            sha = _scan_layer_for_git_sha(session, v2, layer_digest, token, timeout=max(timeout, 300),
                                  qbase=qbase, insecure=insecure)
            if sha:
                out["sha"] = sha
                cache[layer_digest] = {"sha": sha, "scanned_at": time.time()}
                _cache_save(_FORK_SHA_CACHE, cache)
            else:
                out["error"] = "clone 层内未找到 .git commit（浅克隆元数据被清理？）"
            return out
        except Exception as e:
            if attempt == 1:
                out["error"] = str(e)
                return out
            time.sleep(2)


def enrich_fork_sha(rows: list[dict], groups: dict, token: str,
                    insecure: bool = False, qbase: str = "https://quay.io",
                    refresh: bool = False, gbase: str = "https://api.github.com") -> None:
    """就地回填 fork 行的 vllm_sha（镜像 clone 层内的锁定 commit）与 vllm_commit_date。

    image_digest 锚定：tag 未重推（digest 不变）= 层内容不变 = SHA 不变，直接沿用
    已有值（跳过 ~75MB 层下载）；digest 变化（镜像重推）才重新扫描。扫描失败
    保留旧值并告警（不阻塞矩阵写回）。层 SHA 磁盘缓存（extract_fork_sha 内）
    进一步覆盖矩阵未写盘/新环境的场景。

    vllm_commit_date：fork SHA 所属仓的 commit 日期（fork 仓 + 该 SHA），
    与官方行的 vllm_commit_date 同语义——"这份代码是什么时候的"。解析失败留空。
    """
    fork_rows = [r for r in rows if r.get("vllm_repo")]
    if not fork_rows:
        return
    print(f"[matrix] fork 行 {len(fork_rows)} 条：扫描 clone 层固化锁定 commit ...", flush=True)
    for r in fork_rows:
        g = groups.get(r["vllm-ascend"])
        if not g:
            print(f"[matrix]    {r['vllm-ascend']}: quay 无对应 tag 组，跳过", flush=True)
            continue
        rep = pick_representative(g)
        cur = rep["manifest_digest"]
        if r.get("vllm_sha") and r.get("image_digest") == cur:
            print(f"[matrix]    {r['vllm-ascend']}: 镜像未重推（digest 锚命中），"
                  f"SHA 沿用 {r['vllm_sha'][:12]}", flush=True)
        else:
            out = extract_fork_sha(rep, token, insecure=insecure, qbase=qbase, refresh=refresh)
            if out["sha"]:
                r["vllm_sha"] = out["sha"]
                r["image_digest"] = cur
                print(f"[matrix]    {r['vllm-ascend']}: 锁定 commit {out['sha'][:12]}"
                      f"（{r['vllm_repo']}@{r.get('vllm_ref') or '?'}）", flush=True)
            else:
                print(f"[matrix]    [!] {r['vllm-ascend']}: SHA 扫描失败"
                      f"（{out['error'] or '未知原因'}），保留旧值", flush=True)
        # fork 仓 SHA 的 commit 日期（与官方行 vllm_commit_date 同语义）
        sha = (r.get("vllm_sha") or "").strip()
        repo = (r.get("vllm_repo") or "").strip()
        if sha and repo and not r.get("vllm_commit_date"):
            cache = _cache_load(_TAG_COMMIT_CACHE)
            cached = cache.get(f"{repo}@{sha}") or {}
            if isinstance(cached, dict) and cached.get("date"):
                r["vllm_commit_date"] = cached["date"]
            elif _github_token():
                c = fetch_commit_by_sha(repo, sha, insecure=insecure, gbase=gbase, refresh=refresh)
                if c.get("date"):
                    r["vllm_commit_date"] = c["date"]


def extract_from_env(env: list[str]) -> dict[str, str]:
    """从镜像 Env 提取 cann 版本 / python 版本 / vllm tag。

    vllm_tag：镜像 Env 的 VLLM_TAG（如 VLLM_TAG=v0.26.0）——镜像构建时锁定的
    vllm 配套版本，比 GitHub release 说明/版本号启发式更可靠。

    **不采集 SOC 型号**（2026-10 业务维护反馈）：镜像只与**机器型号**（A2/A3/A5）相关，
    SOC 对同一机器型号的各代镜像不构成区分维度；且 SOC_VERSION env 只出现在部分
    镜像——采到的单点值写进矩阵反而误导（看似"该镜像仅支持此 SOC"）。
    """
    out = {"cann": "", "python": "", "vllm_tag": ""}
    for e in env:
        if not out["cann"]:
            m = _CANN_RE.search(e)
            if m:
                out["cann"] = m.group(1)
        if not out["python"]:
            m = _PYTHON_RE.search(e)
            if m and "PATH" in e:
                out["python"] = m.group(1)
        if not out["vllm_tag"]:
            m = _VLLM_TAG_RE.search(e)
            if m:
                out["vllm_tag"] = m.group(1)
    return out


# ---------------- GitHub release 说明 ----------------

def fetch_releases(insecure: bool = False, gbase: str = "https://api.github.com",
                   refresh: bool = False) -> dict[str, str]:
    """拉取 vllm-ascend 全部 release 说明，返回 {tag_name: body}。失败返回 {}。

    - 分页全量拉取（per_page=100，翻页直到取完，vllm-ascend release 已超 100 条）；
    - socket 级默认超时兜底：requests timeout 不覆盖 DNS 解析/代理握手，
      真实业务环境可能挂远超 timeout，先设 socket 超时保证任何阶段都限时；
    - 带重试（5xx/限流/网络抖动）；单页重试耗尽返回已拿到的部分，不阻塞矩阵。

    缓存（data/cache/github_releases.json，key=API 前缀）：历史 release body
    不可变，TTL 7 天兜底新 release/说明更新；**只有完整翻页到底才写缓存**
    （部分数据不落盘，下次重拉）。--refresh-cache 强制刷新。省 ~6 个 API
    请求/次——未认证限流 60 次/小时下的主要用量之一。
    """
    import time as _t

    from vllm_kb.net import get_session

    cache_key = gbase.rstrip("/")
    if not refresh:
        ent = _cache_load(_RELEASES_CACHE).get(cache_key) or {}
        rels = ent.get("releases")
        if isinstance(rels, dict) and rels and \
                time.time() - ent.get("fetched_at", 0) < 7 * 86400:
            print(f"[matrix] release 说明 {len(rels)} 条（缓存命中，TTL 7 天内；"
                  f"--refresh-cache 强制刷新）", flush=True)
            return rels

    print(f"[matrix] 拉取 GitHub release 说明（{gbase}/repos/vllm-project/vllm-ascend/releases）...",
          flush=True)
    # requests timeout 只覆盖连接+读取，DNS/代理握手无超时——socket 层兜底
    socket.setdefaulttimeout(30)
    session = get_session(insecure)
    releases: dict[str, str] = {}
    page = 1
    while True:
        url = f"{gbase.rstrip('/')}/repos/vllm-project/vllm-ascend/releases"
        ok = False
        for attempt in range(3):
            try:
                r = session.get(url, params={"per_page": 100, "page": page},
                                headers={"User-Agent": "vllm-kb"}, timeout=30)
                r.raise_for_status()
                batch = r.json()
                for rel in batch:
                    if rel.get("tag_name"):
                        releases[rel["tag_name"]] = rel.get("body") or ""
                ok = True
                break
            except Exception as e:
                if attempt < 2:
                    wait = 2 ** attempt
                    print(f"[matrix] release 拉取失败（page {page}）: {e}，{wait}s 后重试", flush=True)
                    _t.sleep(wait)
                else:
                    print(f"[matrix] 拉取 GitHub release 说明失败（page {page}）: {e}，"
                          f"已返回部分数据 {len(releases)} 条（不写缓存，下次重拉）", flush=True)
                    return releases
        if not ok:
            return releases
        print(f"[matrix] release 说明 {len(releases)} 条（page {page} 完成）", flush=True)
        if len(batch) < 100:
            # 完整翻页到底：写缓存
            cache = _cache_load(_RELEASES_CACHE)
            cache[cache_key] = {"fetched_at": time.time(), "releases": releases}
            _cache_save(_RELEASES_CACHE, cache)
            return releases
        page += 1


# torch-npu 依赖行（requirements.txt）：torch-npu==2.10.0.post2 / torch_npu==2.6.0.post1
_TORCH_NPU_RE = re.compile(r"^torch[-_]npu\s*==\s*(\d+\.\d+(?:\.\d+)?(?:\.post\d+)?)", re.IGNORECASE)
# torch 依赖行（requirements.txt）：torch==2.10.0（torch 与 torch-npu 基础版本一致）
_TORCH_RE = re.compile(r"^torch\s*==\s*(\d+\.\d+(?:\.\d+)?(?:\.post\d+)?)", re.IGNORECASE)


def default_code_root() -> str:
    """本地快照根（config.json storage.code_root，默认 data/code）。"""
    try:
        cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
        return cfg.get("storage", {}).get("code_root", "data/code")
    except Exception:
        return "data/code"


# ---------------- 跨运行缓存（data/cache/，不可变对象的扫描/拉取结果复用） ----------------
# fork clone 层 SHA：层 digest 不可变 → 扫描结果永久有效；
# GitHub release 说明：历史 release body 不可变（TTL 兜底新 release 更新）；
# requirements 兜底结果：tag 内容不可变（含 404）；
# GitHub tag → commit：git tag 指向的 commit 不可变（TTL 兜底 tag 被移动的异常情况）。
# 网络失败/部分数据一律不写缓存（下次重试），--refresh-cache 强制重拉。

_FORK_SHA_CACHE = "fork_sha.json"
_RELEASES_CACHE = "github_releases.json"
_REQ_CACHE = "github_requirements.json"
_TAG_COMMIT_CACHE = "github_tag_commits.json"
_IMAGE_CONFIG_CACHE = "image_config.json"   # 镜像 config 探测（键=manifest_digest）
_BUILD_INFO_CACHE = "build_info.json"       # 镜像 build-info 快照（键=manifest_digest）


def default_cache_dir() -> Path:
    """矩阵缓存根（默认 data/cache；config.json storage.cache_root 可覆盖）。"""
    try:
        cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
        return Path(cfg.get("storage", {}).get("cache_root", "data/cache"))
    except Exception:
        return Path("data/cache")


def _cache_load(name: str) -> dict:
    try:
        return json.loads((default_cache_dir() / name).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _cache_save(name: str, data: dict) -> None:
    try:
        p = default_cache_dir() / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        print(f"[matrix] 缓存写入失败（{name}）: {e}", flush=True)


def _requirements_from_snapshot(tag: str) -> str:
    """从本地 vllm-ascend 快照 zip（data/code/zips/{tag}.zip）读 requirements.txt。

    返回文本（无 zip / 无文件返回 ""）。零网络：54 个版本逐 tag 走 GitHub API
    contents 端点会撞未认证限流（60 次/小时），快照由 build_code_snapshots
    预先拉取，同源同内容。
    """
    import zipfile

    zpath = Path(default_code_root()) / "zips" / f"{tag}.zip"
    if not zpath.exists():
        return ""
    try:
        with zipfile.ZipFile(zpath) as zf:
            # codeload zip 顶层目录：vllm-ascend-{tag}/requirements.txt
            for name in zf.namelist():
                if name.count("/") == 1 and name.endswith("/requirements.txt"):
                    return zf.read(name).decode("utf-8", "replace")
    except Exception as e:
        print(f"[matrix] {tag} 快照 zip 读取失败: {e}", flush=True)
    return ""


def _requirements_from_github(tag: str, insecure: bool = False,
                              gbase: str = "https://api.github.com") -> "str | None":
    """GitHub API contents 端点兜底（快照未预存的 tag）。带 2 次重试。

    返回语义：文本 = 成功；"" = 404（该 tag 确定无 requirements.txt，结果
    可缓存）；None = 拉取失败（网络/限流，不可缓存，下次重试）。
    """
    import time as _t

    from vllm_kb.net import get_session

    url = (f"{gbase.rstrip('/')}/repos/vllm-project/vllm-ascend/"
           f"contents/requirements.txt?ref={tag}")
    session = get_session(insecure)
    for attempt in range(3):
        try:
            r = session.get(url, headers={"User-Agent": "vllm-kb", "Accept": "application/vnd.github.raw"},
                            timeout=15)
            if r.status_code == 404:
                print(f"[matrix] {tag} 无 requirements.txt（跳过 torch/PTA 提取）", flush=True)
                return ""
            r.raise_for_status()
            return r.text
        except Exception as e:
            if attempt == 2:
                print(f"[matrix] {tag} requirements.txt 拉取失败: {e}", flush=True)
                return None
            wait = 2 ** attempt
            print(f"[matrix] {tag} requirements.txt 拉取失败({e})，{wait}s 后重试", flush=True)
            _t.sleep(wait)
    return None


def extract_torch_pair(text: str) -> tuple[str, str]:
    """从 requirements.txt 文本提取 (torch, torch-npu) 版本。无对应行返回空。"""
    torch_v = pta = ""
    for line in text.splitlines():
        s = line.strip()
        if not torch_v:
            m = _TORCH_RE.match(s)
            if m:
                torch_v = m.group(1)
        if not pta:
            m = _TORCH_NPU_RE.match(s)
            if m:
                pta = m.group(1)
    return torch_v, pta


def fetch_pta_from_requirements(tag: str, insecure: bool = False,
                                gbase: str = "https://api.github.com",
                                refresh: bool = False) -> dict:
    """提取指定 tag 的 torch / pytorch-ascend(torch-npu) 版本，返回 {torch, torch_npu, src}。

    优先级：本地快照 zip（零网络）→ GitHub 结果缓存 → GitHub API 兜底。
    缓存（data/cache/github_requirements.json，key=tag）：tag 内容不可变
    （含 404——0day/未发布 tag 确定无 requirements），永久有效；拉取失败
    （网络/限流）不缓存。缓存后矩阵全命中时 GitHub API 请求为 0，
    未认证限流（60 次/小时）不再是约束。
    """
    text = _requirements_from_snapshot(tag)
    if text:
        torch_v, pta = extract_torch_pair(text)
        return {"torch": torch_v, "torch_npu": pta, "src": "requirements(本地快照)"}
    cache = _cache_load(_REQ_CACHE)
    if not refresh:
        ent = cache.get(tag)
        if isinstance(ent, dict):
            torch_v, pta = ent.get("torch", ""), ent.get("torch_npu", "")
            return {"torch": torch_v, "torch_npu": pta,
                    "src": "requirements(github缓存)" if (torch_v or pta) else ""}
    text = _requirements_from_github(tag, insecure=insecure, gbase=gbase)
    if text is None:
        # 拉取失败（网络/限流）：不缓存，下次重试
        return {"torch": "", "torch_npu": "", "src": ""}
    torch_v, pta = extract_torch_pair(text) if text else ("", "")
    cache[tag] = {"torch": torch_v, "torch_npu": pta}  # 含空结果（404 不可变）
    _cache_save(_REQ_CACHE, cache)
    return {"torch": torch_v, "torch_npu": pta, "src": "requirements(github)" if text else ""}


def extract_vllm_from_release(tag: str, body: str) -> tuple[str, str]:
    """从 release 说明提取配套 vllm 版本，返回 (version, 来源说明)。

    优先显式声明（"upstream vLLM v0.23.0"），无说明时启发式：
    vllm-ascend 版本号跟踪上游 vllm（v0.19.1rc1 -> vllm 0.19.1）。
    """
    m = _UPSTREAM_VLLM_RE.search(body)
    if m:
        return m.group(1), "release说明(upstream)"
    m = _VLLM_ANY_RE.search(body)
    if m:
        return m.group(1), "release说明"
    m = _BASE_VERSION_RE.match(tag)
    if m:
        return m.group(1), "启发式(版本号跟踪上游)"
    return "", ""


# ---------------- 镜像时间戳 + GitHub tag → commit（"这个镜像对应哪个 commit"） ----------------

def _image_created(tag_info: dict) -> str:
    """quay tag 的最后推送时间 → ISO-8601 UTC（如 2026-07-27T15:39:42Z）。

    取 tag 的 `last_modified`（"Mon, 27 Jul 2026 15:39:42 -0000"）；缺失/解析失败
    回退 `start_ts`（epoch 秒）；都不可用返回 ''。平台变体推送时间可能不同，
    调用方按代表 tag 取值（与 image_digest 同源，保证行内自洽）。

    注意 `-0000`：按 RFC 2822 语义是"UTC 但时区未知"，但 `parsedate_to_datetime`
    会把它当**本地时区**——这里显式归一化为 UTC，避免机器时区污染时间戳。
    """
    raw = (tag_info.get("last_modified") or "").strip()
    if raw:
        try:
            from email.utils import parsedate_to_datetime

            dt = parsedate_to_datetime(re.sub(r"\s-0000$", " +0000", raw))
            if dt is not None:
                return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            pass
    ts = tag_info.get("start_ts")
    if ts:
        try:
            return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            pass
    return ""


_SECRETS_LOADED = False


def _load_local_secrets_once() -> None:
    """把 data/secrets.local.json 的密钥注入环境变量（只做一次，未设置时不覆盖）。

    本脚本**刻意不依赖 AppConfig**（只读 config.json 的少数字段，启动更快、无 pydantic
    校验负担），代价是拿不到 AppConfig.load() 里那次 secrets 注入——实测后果：
    审核工作台写进 data/secrets.local.json 的 GITHUB_TOKEN 完全看不到，deploy 里
    配套矩阵就会打印"未配置 GITHUB_TOKEN：跳过 N 个 tag 的 commit 解析"（用户实测踩到）。
    这里显式补上这一步，保持"脚本零 pydantic 依赖"不变。
    """
    global _SECRETS_LOADED
    if _SECRETS_LOADED:
        return
    _SECRETS_LOADED = True
    try:
        from vllm_kb.secrets import load_secrets

        load_secrets()
    except Exception:
        pass  # 缺文件/损坏不影响主流程（退化为未认证限流）


def _github_token() -> str:
    """GitHub token：data/secrets.local.json → config.json 的 github source → 环境变量。

    未配置时返回 ''（未认证限流 60 次/小时，tag→commit 解析靠缓存摊薄）。
    """
    _load_local_secrets_once()
    try:
        cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
        for s in cfg.get("sources", []) or []:
            if s.get("type") == "github":
                tok = (s.get("token") or "").strip()
                if tok:
                    return tok
                env_name = (s.get("token_env") or "GITHUB_TOKEN").strip()
                tok = (os.environ.get(env_name) or "").strip()
                if tok:
                    return tok
    except Exception:
        pass
    return (os.environ.get("GITHUB_TOKEN") or "").strip()


def fetch_tag_commit(repo: str, tag: str, insecure: bool = False,
                     gbase: str = "https://api.github.com",
                     refresh: bool = False) -> dict:
    """GitHub tag → {sha, date, src}；失败返回全空（不缓存，下次重试）。

    - `GET /repos/{repo}/commits/tags/{tag}`：一次拿到 tag 指向的 commit SHA +
      committer 日期（annotated tag 会自动解引用到 commit）；
    - 兜底 `GET /repos/{repo}/git/ref/tags/{tag}` 取 SHA（无日期）；
    - 缓存（data/cache/github_tag_commits.json，key="{repo}@{tag}"）：tag 指向的
      commit 不可变 → 永久有效（`--refresh-cache` 强制重拉，应对 tag 被移动的异常）。
    """
    import time as _t

    from vllm_kb.net import get_session

    key = f"{repo}@{tag}"
    cache = _cache_load(_TAG_COMMIT_CACHE)
    if not refresh:
        ent = cache.get(key)
        if isinstance(ent, dict) and ent.get("sha"):
            return {"sha": ent["sha"], "date": ent.get("date", ""),
                    "src": "github缓存"}

    base = gbase.rstrip("/")
    session = get_session(insecure)
    headers = {"User-Agent": "vllm-kb", "Accept": "application/vnd.github+json"}
    tok = _github_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    sha = date = ""
    for attempt in range(3):
        try:
            r = session.get(f"{base}/repos/{repo}/commits/tags/{tag}",
                            headers=headers, timeout=20)
            if r.status_code == 200:
                body = r.json()
                sha = str(body.get("sha") or "")
                date = str((body.get("commit") or {}).get("committer", {}).get("date") or "")
                break
            if r.status_code in (403, 429):
                raise RuntimeError(f"HTTP {r.status_code}（限流？）")
            if r.status_code == 404:
                break  # tag 不存在：下面的 ref 兜底也没戏
            r.raise_for_status()
        except Exception as e:
            if attempt == 2:
                print(f"[matrix] tag→commit 解析失败 {key}: {e}", flush=True)
                return {"sha": "", "date": "", "src": ""}
            _t.sleep(2 ** attempt)
    if not sha:
        try:
            r = session.get(f"{base}/repos/{repo}/git/ref/tags/{tag}",
                            headers=headers, timeout=20)
            if r.status_code == 200:
                sha = str(((r.json().get("object") or {}).get("sha")) or "")
        except Exception:
            pass
    if not sha:
        return {"sha": "", "date": "", "src": ""}
    cache[key] = {"sha": sha, "date": date, "resolved_at": time.time()}
    _cache_save(_TAG_COMMIT_CACHE, cache)
    return {"sha": sha, "date": date, "src": "github"}


def fetch_commit_by_sha(repo: str, sha: str, insecure: bool = False,
                        gbase: str = "https://api.github.com",
                        refresh: bool = False) -> dict:
    """按 SHA 查 commit 详情（fork 仓 SHA 的日期用）：返回 {sha, date, src}。

    `GET /repos/{repo}/commits/{sha}`；缓存同 tag→commit（key="{repo}@{sha}"，
    commit 不可变 → 永久有效）。失败返回全空。
    """
    import time as _t

    from vllm_kb.net import get_session

    key = f"{repo}@{sha}"
    cache = _cache_load(_TAG_COMMIT_CACHE)
    if not refresh:
        ent = cache.get(key)
        if isinstance(ent, dict) and ent.get("date"):
            return {"sha": sha, "date": ent["date"], "src": "github缓存"}
    base = gbase.rstrip("/")
    session = get_session(insecure)
    headers = {"User-Agent": "vllm-kb", "Accept": "application/vnd.github+json"}
    tok = _github_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(3):
        try:
            r = session.get(f"{base}/repos/{repo}/commits/{sha}",
                            headers=headers, timeout=20)
            if r.status_code == 200:
                body = r.json()
                date = str((body.get("commit") or {}).get("committer", {}).get("date") or "")
                if date:
                    cache[key] = {"sha": sha, "date": date, "resolved_at": time.time()}
                    _cache_save(_TAG_COMMIT_CACHE, cache)
                    return {"sha": sha, "date": date, "src": "github"}
                return {"sha": sha, "date": "", "src": ""}
            if r.status_code in (403, 429):
                raise RuntimeError(f"HTTP {r.status_code}（限流？）")
            r.raise_for_status()
        except Exception as e:
            if attempt == 2:
                print(f"[matrix] commit 日期解析失败 {key}: {e}", flush=True)
                return {"sha": sha, "date": "", "src": ""}
            _t.sleep(2 ** attempt)
    return {"sha": sha, "date": "", "src": ""}


def resolve_tag_commits(pairs: list[tuple[str, str]], insecure: bool = False,
                        gbase: str = "https://api.github.com",
                        refresh: bool = False) -> dict[tuple[str, str], dict]:
    """批量解析 (repo, tag) → commit，去重后逐个查缓存/网络。返回 {(repo, tag): {...}}。

    repo 为空或 tag 为空/非版本号形态（如 fork 分支名 dev_hy4）直接跳过——
    分支不是不可变引用，SHA 只能靠 clone 层扫描（见 enrich_fork_sha）。

    未配置 GitHub token 且缓存未命中时**跳过网络解析**：45+ 个 tag 会瞬间打满
    未认证限流（60 次/小时），宁可留空（矩阵其他字段照常），由人工或带 token 重跑补。
    """
    out: dict[tuple[str, str], dict] = {}
    todo = sorted({(r, t) for r, t in pairs if r and t and _REF_VERSION_RE.match(t)})
    if not todo:
        return out
    cache = _cache_load(_TAG_COMMIT_CACHE)
    uncached = [(r, t) for r, t in todo
                if not (isinstance(cache.get(f"{r}@{t}"), dict)
                        and cache[f"{r}@{t}"].get("sha"))]
    if uncached and not _github_token():
        print(f"[matrix] 未配置 GITHUB_TOKEN：跳过 {len(uncached)} 个 tag 的 commit 解析"
              f"（未认证限流 60 次/小时不够；配置 token 后重跑即可补齐，已缓存的不受影响）",
              flush=True)
        todo = [(r, t) for r, t in todo if (r, t) not in set(uncached)]
        if not todo:
            return out
    print(f"[matrix] 解析 vllm tag→commit 共 {len(todo)} 个（缓存优先）...", flush=True)
    for i, (repo, tag) in enumerate(todo, 1):
        res = fetch_tag_commit(repo, tag, insecure=insecure, gbase=gbase, refresh=refresh)
        out[(repo, tag)] = res
        if res.get("sha"):
            print(f"[matrix]   {i}/{len(todo)} {repo}@{tag} -> {res['sha'][:12]}"
                  f"（{res.get('date', '')[:10]}，{res.get('src')}）", flush=True)
        else:
            print(f"[matrix]   {i}/{len(todo)} {repo}@{tag} -> 未解析到 commit", flush=True)
    return out


# ---------------- 构建与合并 ----------------

def base_version_key(tag: str) -> str:
    """基础版本号（跨 rc/pre 回退用）：v0.13.0rc1 / v0.13.0 / v0.13.0rc3 -> 0.13.0。

    部分早期镜像（如 v0.13.0rc1）的 Env 不含 cann 版本，但同基础版本的其他
    形态（rc2/rc3/正式版）有——按基础版本号回退推断，避免 cann 缺成 '-'
    （cann 是随大版本演进，同 0.13.0 系列的 cann 基本一致）。
    """
    m = re.match(r"^v?(\d+\.\d+(?:\.\d+)?)", tag)
    return m.group(1) if m else ""


def _is_build_info_snapshot(bi) -> bool:
    """是否为可用的 build-info 快照（避免把空 dict/错误 mock 当作有效证据）。"""
    return isinstance(bi, dict) and bool(bi) and any(
        k in bi for k in ("components", "schema_version", "build"))


def _cached_build_info_value(hit):
    """缓存条目 -> 原始 build-info 快照（兼容 {"build_info": {...}} 包装形态）。"""
    if _is_build_info_snapshot(hit):
        return hit
    if isinstance(hit, dict):
        inner = hit.get("build_info")
        if _is_build_info_snapshot(inner):
            return inner
    return None


def _cached_build_info(tag_info: dict):
    """只查 build-info 缓存（不触网）；未命中返回 None。"""
    digest = str((tag_info or {}).get("manifest_digest") or "")
    if not digest:
        return None
    cache = _cache_load(_BUILD_INFO_CACHE)
    hit = cache.get(digest) if isinstance(cache, dict) else None
    return _cached_build_info_value(hit)


def _build_info_legacy(components: dict) -> dict[str, str]:
    """build-info 规范组件 -> 旧固定列（只从 build-info 填；缺失保持空，不回退）。"""
    out: dict[str, str] = {}
    for col, comp in _BUILD_INFO_LEGACY.items():
        entry = components.get(comp) if isinstance(components, dict) else None
        if isinstance(entry, dict):
            out[col] = str(entry.get("version") or "")
        elif isinstance(entry, str):
            out[col] = entry
        else:
            out[col] = ""
    return out


def _build_info_platforms(tags: list[dict], build_infos: dict[str, dict]) -> dict:
    """组内每个 tag 的 build-info 摘要。

    返回 {platform: {"tag", "dockerfile", "image_created", "components"[, "missing"]}}；
    无 build-info 的 tag 也保留条目（components={}、missing=["build-info"]），
    每个 tag 独立，不互相回填。平台键冲突时退化为 "{platform}:{tag}" / tag。
    """
    out: dict[str, dict] = {}
    for t in sorted(tags, key=lambda x: str(x.get("name") or "")):
        tname = str(t.get("name") or "")
        info = build_infos.get(tname)
        platform = (info or {}).get("platform") or platform_from_tag(tname)
        comps = (info or {}).get("components")
        if not isinstance(comps, dict):
            comps = {}
        entry = {
            "tag": tname,
            "dockerfile": (info or {}).get("dockerfile", ""),
            "image_created": _image_created(t),
            "components": comps,
        }
        missing = list((info or {}).get("missing") or []) if info else ["build-info"]
        if missing:
            entry["missing"] = missing
        key = platform or tname
        if key in out:
            key = f"{platform}:{tname}" if platform else tname
        if key in out:
            key = tname
        out[key] = entry
    return out


def _evidence_from_sources(*sources: str) -> list[str]:
    """把 provenance 文案映射到 evidence 类别（build-info/image history/env/release/requirements）。"""
    found: set[str] = set()
    for src in sources:
        s = str(src or "")
        if not s:
            continue
        if "build-info" in s:
            found.add("build-info")
        if any(k in s for k in ("buildkit", "history", "fork基线")):
            found.add("image history")
        if "env" in s or "同系列" in s:
            found.add("env")
        if "release" in s or "启发式" in s:
            found.add("release")
        if "requirements" in s:
            found.add("requirements")
    return [e for e in _EVIDENCE_ORDER if e in found]


def _row_has_build_info(row: dict) -> bool:
    """行是否来自 build-info（用于缺口报告区分旧镜像与 build-info 明确缺失）。"""
    if "build-info" in (row.get("evidence") or []):
        return True
    if "build-info" in str(row.get("source") or ""):
        return True
    comps = row.get("components")
    # 旧镜像回退只会写 components={"mooncake": ...}；其余 components 视为 build-info 行
    return isinstance(comps, dict) and bool(comps) and set(comps) != {"mooncake"}


def _build_info_row(base: str, rep: dict, bi_info: dict, image_created: str,
                    platforms: dict | None) -> dict:
    """有 build-info 的行：legacy 列只从 build-info 填，缺失保持空（不回退）。"""
    components = bi_info.get("components")
    if not isinstance(components, dict):
        components = {}
    legacy = _build_info_legacy(components)
    platform = bi_info.get("platform") or platform_from_tag(str(rep.get("name") or ""))
    row = {
        "vllm-ascend": base,
        "vllm": legacy["vllm"],
        "cann": legacy["cann"],
        "pytorch": legacy["pytorch"],
        "pytorch-ascend": legacy["pytorch-ascend"],
        "npu-driver": legacy["npu-driver"],
        "notes": "",
        "source": "自动(build-info)",
        "platform": platform,
        "tag": str(rep.get("name") or ""),
        "components": components,
        "evidence": ["build-info"],
    }
    if image_created:
        row["image_created"] = image_created
    if platforms is not None:
        row["platforms"] = platforms
    # vllm 代码 commit 来自 build-info（权威）；不再走 env/history 的 tag→commit 回退
    vllm_entry = components.get("vllm")
    vllm_commit = str((vllm_entry or {}).get("commit_sha") or "") \
        if isinstance(vllm_entry, dict) else ""
    if vllm_commit:
        row["vllm_commit"] = vllm_commit
    digest = str(rep.get("manifest_digest") or "")
    if digest:
        row["image_digest"] = digest
    return row


def build_rows(groups: dict, releases: dict[str, str], token: str,
               insecure: bool = False, qbase: str = "https://quay.io",
               gbase: str = "https://api.github.com",
               refresh_cache: bool = False) -> list[dict]:
    # 第一遍：收齐所有组的 env 信息（同基础版本的组共享 cann 用于回退）
    # config 探测缓存（2026-10 业务维护反馈：已探测过的镜像应跳过）：
    # 键 = manifest_digest（内容寻址）——digest 不变 = manifest/config 内容不变 =
    # env/history 提取结果不变，直接复用；tag 重推（digest 变）自动 miss。
    # 网络失败/空 history 不写缓存（下次重试），--refresh-cache 强制重探。
    # 与 fork SHA 层缓存同款思路：无缓存时一次整跑 ~85 分钟几乎全耗在逐镜像
    # config 探测上（每组 1 次 manifest + config blob，串行带重试）。
    infos: dict[str, dict] = {}  # base(group key) -> extract_from_env 结果
    fresh_cfgs: dict[str, dict] = {}  # base -> 本次真实拉到的 config（供 build-info 复用）
    total = len(groups)
    cfg_cache = {} if refresh_cache else _cache_load(_IMAGE_CONFIG_CACHE)
    for i, base in enumerate(sorted(groups), 1):
        rep = pick_representative(groups[base])
        dg = str(rep.get("manifest_digest") or "")
        cached = cfg_cache.get(dg) if _DIGEST_VALID_RE.match(dg) else None
        if isinstance(cached, dict) and cached:
            infos[base] = cached
            got = cached
            fork_mark = f" fork={got['vllm_repo']}@{got['vllm_ref']}" if got.get("is_fork") else ""
            print(f"[matrix] 镜像 config {i}/{total}：{base}（代表 tag {rep['name']}）"
                  f"——digest 锚命中，跳过探测", flush=True)
            print(f"[matrix]    cann={got['cann'] or '(空)'} vllm_tag={got['vllm_tag'] or '(空)'} "
                  f"python={got['python'] or '(空)'}{fork_mark}", flush=True)
            continue
        print(f"[matrix] 镜像 config {i}/{total}：{base}（代表 tag {rep['name']}）...", flush=True)
        cfg = fetch_image_config(rep, token, insecure=insecure, qbase=qbase,
                                 with_layer_sizes=True)
        got = extract_from_image(cfg["env"], cfg["history"])
        # 旧镜像 mooncake 回退需要 history；与 config 缓存一起落盘（旧缓存无这些键则跳过）
        got["_history"] = list(cfg.get("history") or [])
        got["_layers"] = list(cfg.get("layers") or [])
        got["_layer_sizes"] = list(cfg.get("layer_sizes") or [])
        infos[base] = got
        fresh_cfgs[base] = cfg
        if cfg.get("history") and _DIGEST_VALID_RE.match(dg):
            cfg_cache[dg] = dict(got)
            _cache_save(_IMAGE_CONFIG_CACHE, cfg_cache)
        fork_mark = f" fork={got['vllm_repo']}@{got['vllm_ref']}" if got.get("is_fork") else ""
        print(f"[matrix]    cann={got['cann'] or '(空)'} vllm_tag={got['vllm_tag'] or '(空)'} "
              f"python={got['python'] or '(空)'}{fork_mark}", flush=True)

    # 第二遍：每个 tag 尝试 build-info（组内多平台 tag 各自独立，不互相覆盖/回填）
    build_infos: dict[str, dict] = {}  # tag -> extract_build_info 结果
    for base in sorted(groups):
        rep = pick_representative(groups[base])
        fresh = fresh_cfgs.get(base)
        cached_info = infos.get(base) or {}
        for t in sorted(groups[base], key=lambda x: str(x.get("name") or "")):
            tname = str(t.get("name") or "")
            bi = None
            try:
                if tname == rep["name"] and fresh is not None and \
                        _is_build_info_snapshot(fresh.get("build_info")):
                    # 兼容调用方/后续版本把 build-info 直接并入 config 结果
                    bi = fresh["build_info"]
                elif tname == rep["name"] and _is_build_info_snapshot(cached_info.get("build_info")):
                    bi = cached_info["build_info"]
                elif tname == rep["name"] and fresh is not None:
                    bi = fetch_build_info(t, token, cfg=fresh, refresh=refresh_cache,
                                          insecure=insecure, qbase=qbase)
                elif tname == rep["name"]:
                    # config 缓存命中：先查 build-info 缓存；若缓存里带 layers 则只补层下载
                    bi = _cached_build_info(t)
                    if bi is None and cached_info.get("_layers"):
                        bi = fetch_build_info(t, token, cfg={
                            "history": cached_info.get("_history") or [],
                            "layers": cached_info.get("_layers") or [],
                            "layer_sizes": cached_info.get("_layer_sizes") or [],
                        }, refresh=refresh_cache, insecure=insecure, qbase=qbase)
                else:
                    bi = fetch_build_info(t, token, refresh=refresh_cache,
                                          insecure=insecure, qbase=qbase)
            except Exception:   # noqa: BLE001 —— build-info 失败不阻塞矩阵（回退/缺失）
                bi = None
            if _is_build_info_snapshot(bi):
                try:
                    build_infos[tname] = extract_build_info(bi)
                except Exception:   # noqa: BLE001 —— 异常快照按无 build-info 处理
                    pass
    # 基础版本号 -> 该系列任一非空 cann（首个遇到即用，确定性依赖排序）
    cann_by_base: dict[str, str] = {}
    for base in sorted(groups):
        c = infos[base]["cann"]
        if c:
            cann_by_base.setdefault(base_version_key(base), c)

    # 版本型 tag：从 requirements.txt 提取 torch / PTA（本地快照优先，GitHub 兜底）
    # 有 build-info 的组不再需要 requirements 回退（build-info 是唯一证据）。
    req_by_tag: dict[str, dict] = {}
    versioned = [b for b in sorted(groups)
                 if base_version_key(b)
                 and not build_infos.get(pick_representative(groups[b])["name"])]
    for i, base in enumerate(versioned, 1):
        print(f"[matrix] torch/PTA 提取 {i}/{len(versioned)}：{base} ...", flush=True)
        r = fetch_pta_from_requirements(base, insecure=insecure, gbase=gbase,
                                        refresh=refresh_cache)
        if r["torch_npu"] or r["torch"]:
            req_by_tag[base] = r
            print(f"[matrix]    {base} -> torch {r['torch'] or '-'} "
                  f"pytorch-ascend {r['torch_npu'] or '-'}（{r['src']}）", flush=True)
    # 基础版本号 -> torch / PTA（同系列回退用）
    torch_by_base: dict[str, str] = {}
    pta_by_base: dict[str, str] = {}
    for base in sorted(req_by_tag):
        bv = base_version_key(base)
        torch_by_base.setdefault(bv, req_by_tag[base]["torch"])
        pta_by_base.setdefault(bv, req_by_tag[base]["torch_npu"])
    pta_by_tag = {b: r["torch_npu"] for b, r in req_by_tag.items()}

    # 镜像时间戳（代表 tag 的最后推送时间）+ 行级 vllm 版本参考（供 tag→commit 解析）
    img_created: dict[str, str] = {}
    vllm_ref_by_base: dict[str, tuple[str, str]] = {}  # base -> (repo, tag)
    for base in sorted(groups):
        rep = pick_representative(groups[base])
        img_created[base] = _image_created(rep)
        info = infos[base]
        if build_infos.get(rep["name"]):
            # build-info 行：commit 来自 build-info，不走 env/history 的 tag→commit 回退
            continue
        if info.get("is_fork"):
            # fork：基线版本对应的官方 tag（vllm_base 是版本号，不是分支名）
            if info.get("vllm_base"):
                vllm_ref_by_base[base] = (OFFICIAL_VLLM_REPO, f"v{info['vllm_base']}")
        elif info.get("vllm_tag"):
            vllm_ref_by_base[base] = (OFFICIAL_VLLM_REPO, f"v{info['vllm_tag']}")
    commits = (resolve_tag_commits(list(vllm_ref_by_base.values()), insecure=insecure,
                                   gbase=gbase, refresh=refresh_cache)
               if vllm_ref_by_base else {})

    rows = []
    for i, base in enumerate(sorted(groups), 1):
        print(f"[matrix] 生成行 {i}/{total}：{base}", flush=True)
        info = infos[base]
        rep = pick_representative(groups[base])
        tags = groups[base]
        rep_bi = build_infos.get(rep["name"])
        platforms = _build_info_platforms(tags, build_infos) \
            if (len(tags) > 1
                or any(str(t.get("name") or "") in build_infos for t in tags)) else None
        if rep_bi is not None:
            # 有 build-info：只填 build-info 中出现的组件；组内多平台差异进 platforms
            row = _build_info_row(base, rep, rep_bi, img_created.get(base, ""), platforms)
            rows.append(row)
            comps = rep_bi.get("components") or {}
            print(f"[matrix] ({i}/{total}) {base:<28} "
                  f"build-info platform={row['platform'] or '-':<14} "
                  f"components={len(comps)} [{'ok' if comps else 'gap'}]", flush=True)
            continue
        cann = info["cann"]
        cann_src = "镜像env"
        if not cann:
            # Env 无 cann：按基础版本号回退同系列其他形态（rc2/rc3/正式版）
            fb = cann_by_base.get(base_version_key(base), "")
            if fb:
                cann, cann_src = fb, f"同系列回退({base_version_key(base)})"
        rel_body = releases.get(base, "")
        # vllm 配套版本优先级：官方仓 buildkit VLLM_TAG（构建锁定）> Env VLLM_TAG
        #   > release 说明 > 版本号启发式；fork 仓（0day 开发分支）→ 基线版本 vllm_base。
        if info.get("is_fork"):
            vllm_ver = info.get("vllm_base", "")
            vllm_src = f"fork基线({info['vllm_repo']}@{info['vllm_ref']})" if vllm_ver else ""
        else:
            vllm_ver, vllm_src = info["vllm_tag"], info["vllm_tag_src"]
        if not vllm_ver:
            vllm_ver, vllm_src = extract_vllm_from_release(
                base, rel_body) if rel_body else extract_vllm_from_release(base, "")
        # torch / pytorch-ascend（PTA）：
        #   版本型 tag -> 自身 requirements.txt（torch==x / torch-npu==y）；
        #   0day 模型（无基础版本号）-> 参考其 vllm 版本对应 tag 的组合；
        #   requirements 无显式 torch 行时，由 torch-npu 基础版本推导（两者配套发布）。
        pta = torch_v = ""
        pta_src = ""
        bv = base_version_key(base)
        if bv:
            r = req_by_tag.get(base) or {}
            pta = r.get("torch_npu") or pta_by_base.get(bv, "")
            torch_v = r.get("torch") or torch_by_base.get(bv, "")
            pta_src = (r.get("src") or f"requirements({bv})") if (pta or torch_v) else ""
        elif vllm_ver:
            # 0day：vllm 版本 -> 找 vllm-ascend tag（v{vllm_ver} 或 v{vllm_ver}rc*）的组合
            cand = f"v{vllm_ver}"
            pta = pta_by_tag.get(cand) or pta_by_base.get(vllm_ver, "")
            torch_v = torch_by_base.get(vllm_ver, "")
            if pta:
                pta_src = f"0day→v{vllm_ver}的requirements"
            else:
                # 同 minor 系列回退：0.19.0 -> 0.19.x 任一 tag。0day 镜像引用的
                # vllm 版本常无同名 vllm-ascend tag（bailing 的 0.19.0 只有
                # v0.19.1rc1 存在；DeepSeekV4-flash 的 0.25.1 未发布，回退也
                # 无果→留空人工）。torch-npu 随 minor 发布线，与 cann 同系列
                # 回退同理。
                minor = ".".join(vllm_ver.split(".")[:2])
                for tb in sorted(req_by_tag):
                    if base_version_key(tb).startswith(minor + "."):
                        pta = req_by_tag[tb]["torch_npu"]
                        torch_v = req_by_tag[tb]["torch"]
                        pta_src = f"0day→同系列{minor}.x的requirements"
                        break
        if pta and not torch_v:
            # torch-npu==2.10.0.post4 -> torch 2.10.0（配套基础版本）
            torch_v = re.match(r"^(\d+\.\d+(?:\.\d+)?)", pta).group(1) \
                if re.match(r"^(\d+\.\d+(?:\.\d+)?)", pta) else ""
        notes = []
        if info["python"]:
            notes.append(f"python={info['python']}")
        if info.get("is_fork"):
            notes.append(f"fork={info['vllm_repo']}@{info['vllm_ref']}")
        provenance = []
        if cann:
            provenance.append(f"cann={cann_src}")
        if vllm_src:
            provenance.append(f"vllm={vllm_src}")
        if pta:
            provenance.append(f"pytorch-ascend={pta_src}")
        if not cann:
            # Env 无 cann 且同系列也没有：存空人工看护（缺口由 report_gaps 列出）
            provenance.append("cann=缺失(待人工)")
        row = {
            "vllm-ascend": base,
            "vllm": vllm_ver,
            "cann": cann,
            "pytorch": torch_v,    # requirements torch== 行，或由 torch-npu 基础版本推导
            "pytorch-ascend": pta,
            "npu-driver": "",
            "notes": "; ".join(notes),
            "source": "自动(" + "+".join(provenance) + ")" if provenance else "待人工",
            "platform": platform_from_tag(rep["name"]),
            "tag": rep["name"],
        }
        if platforms is not None:
            # 组内其他平台 tag 有 build-info 时，聚合行也带上逐 tag 摘要（旧回退仅聚合行）
            row["platforms"] = platforms
        if img_created.get(base):
            # 镜像最后推送时间（quay tag last_modified）：与 image_digest 同源、行内自洽
            row["image_created"] = img_created[base]
        # vllm 代码 commit（非 fork 行）：镜像锁定的官方 tag 解析出的 commit
        ref = vllm_ref_by_base.get(base)
        if ref and not info.get("is_fork"):
            c = commits.get(ref) or {}
            if c.get("sha"):
                row["vllm_commit"] = c["sha"]
                if c.get("date"):
                    row["vllm_commit_date"] = c["date"]
        if info.get("is_fork"):
            # fork 行（0day 开发分支镜像）：记录 fork 仓/分支/基线 + 镜像 digest
            # （digest 是锁定 SHA 扫描的不可变锚：未重推即可跳过 75MB 层下载）
            row["vllm_repo"] = info["vllm_repo"]
            row["vllm_ref"] = info["vllm_ref"]
            row["vllm_base"] = info["vllm_base"]
            row["image_digest"] = rep["manifest_digest"]
        # 旧镜像回退：mooncake 只从 history 证据提取（无 build-info 时不伪造）
        history = info.get("_history") or []
        mc = extract_mooncake_from_history(history) if history else {}
        evidence = set(_evidence_from_sources(cann_src if cann else "", vllm_src, pta_src))
        if mc:
            row["components"] = {
                "mooncake": {
                    "version": mc["version"],
                    "raw_version": mc["raw_version"],
                    "commit_sha": "",
                }
            }
            if mc.get("install_method"):
                row["install_method"] = mc["install_method"]
            if mc.get("source_url"):
                row["source_url"] = mc["source_url"]
            evidence.add("image history")
        row["evidence"] = [e for e in _EVIDENCE_ORDER if e in evidence]
        rows.append(row)
        flag = "ok" if (cann or vllm_ver or pta) else "gap"
        print(
            f"[matrix] ({i}/{total}) {base:<28} cann={cann or '-':<8} vllm={vllm_ver or '-':<8} "
            f"pta={pta or '-':<14} torch={torch_v or '-':<9} {vllm_src or ''} [{flag}]",
            flush=True,
        )
    return rows


# merge 输出列序：已知字段在前，未知透传字段按字母序追加（新增字段不影响旧文件）
_FIELD_ORDER = [
    "vllm-ascend", "vllm", "cann", "pytorch", "pytorch-ascend", "npu-driver",
    "vllm_repo", "vllm_ref", "vllm_base", "vllm_sha",
    "vllm_commit", "vllm_commit_date", "image_digest", "image_created",
    "vllm_ascend_version", "vllm_ascend_ref", "vllm_ascend_commit",
    "platform", "tag", "platforms", "components",
    "install_method", "source_url", "evidence",
    "notes", "source",
]


def merge_with_manual(auto_rows: list[dict], manual_rows: list[dict]) -> list[dict]:
    """合并：手工行优先（非空字段**替换**自动值），自动只填空字段；quay 列表外的人工行保留。

    字段取两边并集（未知字段透传，不再固定白名单），统一规则"手工非空 > 自动非空 > 空串"——
    旧版把 pytorch/pytorch-ascend/npu-driver 写死 `m.get(...) or ""`，自动提取的
    pytorch-ascend 会被直接丢弃，本版修正。
    """
    manual_by_key = {r.get("vllm-ascend", ""): r for r in manual_rows}
    merged: list[dict] = []
    seen: set[str] = set()

    def _merge_row(a: dict, m: dict) -> dict:
        union = set(a) | set(m)
        ordered = [f for f in _FIELD_ORDER if f in union]
        ordered += sorted(union - set(_FIELD_ORDER))
        out: dict = {}
        for k in ordered:
            mv, av = m.get(k), a.get(k)
            if mv not in (None, "", [], {}):
                out[k] = mv
            elif av not in (None, "", [], {}):
                out[k] = av
            elif mv is not None:
                out[k] = mv
            elif av is not None:
                out[k] = av
            else:
                out[k] = ""
        return out

    for a in auto_rows:
        key = a["vllm-ascend"]
        seen.add(key)
        m = manual_by_key.get(key)
        if m:
            merged.append(_merge_row(a, m))
        else:
            merged.append(a)
    for key, m in manual_by_key.items():
        if key and key not in seen:
            merged.append(m)
    merged.sort(key=lambda r: r["vllm-ascend"])
    return merged


def _overrides_path() -> Path:
    """仓库内跟踪的人工补齐行（不随 data/ 忽略；部署/重跑矩阵时自动合并）。"""
    return Path(__file__).resolve().parent.parent / "config" / "companion_overrides.json"


def apply_companion_overrides(rows: list[dict], overrides: list[dict]) -> list[dict]:
    """把 config/companion_overrides.json 的非空字段叠加到手工行。

    - 已有同 key 行：逐字段覆盖（非空值优先），保留原行其它字段；
    - 无同 key 行：追加。
    这样 DeepSeekV4-flash-0731 这类 0day 分支镜像的版本证据（从镜像源码层/
    dist-info 人工核对）不会在下次重建矩阵时丢失。
    """
    by_key = {str(r.get("vllm-ascend") or ""): r for r in rows}
    out = list(rows)
    for ov in overrides or []:
        if not isinstance(ov, dict):
            continue
        key = str(ov.get("vllm-ascend") or "")
        if not key:
            continue
        base = by_key.get(key)
        if base is None:
            new = dict(ov)
            out.append(new)
            by_key[key] = new
            continue
        for k, v in ov.items():
            if v not in ("", None, {}, []):
                base[k] = v
    return out


def _row_field_value(row: dict, field: str) -> str:
    """行字段值：旧固定列优先；为空时回看 components 对应组件（build-info 行兼容）。"""
    v = row.get(field) or ""
    if v:
        return str(v)
    comps = row.get("components")
    if isinstance(comps, dict):
        entry = comps.get(_BUILD_INFO_LEGACY.get(field, ""))
        if isinstance(entry, dict) and entry.get("version"):
            return str(entry["version"])
        if isinstance(entry, str) and entry:
            return entry
    return ""


def report_gaps(rows: list[dict]) -> int:
    """缺口报告：每行缺失的必需配套组件（npu-driver/HDK 可选，不计缺口）；返回缺口行数。

    区分两类缺口：build-info 明确 not found/缺失（不回填）与旧镜像无 build-info
    回退未取到；统计行同时给出两类行数。
    """
    filled = {f: sum(1 for r in rows if _row_field_value(r, f)) for f in COMPANION_FIELDS}
    n_bi = sum(1 for r in rows if _row_has_build_info(r))
    n_old = len(rows) - n_bi
    print("[matrix] 自动匹配统计: " + ", ".join(f"{k}={v}" for k, v in filled.items())
          + f"; build-info 行 {n_bi}, 旧镜像行 {n_old}")
    gaps: list[tuple[str, list[str], bool]] = []
    for r in rows:
        missing = [f for f in REQUIRED_FIELDS if not _row_field_value(r, f)]
        if missing:
            gaps.append((r["vllm-ascend"], missing, _row_has_build_info(r)))
    if gaps:
        print(f"[matrix] [!] 缺口 {len(gaps)}/{len(rows)} 行，需人工修复（对照 quay build history 或内部版本记录）：")
        for key, missing, is_bi in gaps:
            reason = ("build-info 明确 not found/缺失（不回填）" if is_bi
                      else "旧镜像无 build-info，回退未取到")
            print(f"    {key:<28} 缺: {', '.join(missing)}（{reason}）")
    else:
        print("[matrix] 必需配套完整（npu-driver/HDK 与镜像解耦，缺失属预期）")
    return len(gaps)


# 合法版本号：数字版本 + 后缀（rcN/.postN/CANN 的 .P253 与 -beta.2/Flash 的 .devN 等）。
# build-info 的 CANN `9.3.0.P253`、`9.3.0-beta.2` 是合法值，不能被写回校验误清空；
# 仍拒绝 latest / cann-8.5.1-恶意 这类非版本串。
_VERSION_VALID_RE = re.compile(
    r"^\d+\.\d+(?:\.\d+)?(?:[.\-+][0-9A-Za-z]+)*(?:rc\d+)?$", re.IGNORECASE)
# fork 行附加字段格式（非版本号，单独规则）
_SHA_VALID_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)                 # vllm_sha/vllm_commit：git commit
_DIGEST_VALID_RE = re.compile(r"^sha256:[0-9a-f]{64}$", re.IGNORECASE)       # image_digest：镜像 manifest
_REPO_SLUG_VALID_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")      # vllm_repo：owner/name
# 时间戳：image_created = ISO-8601 UTC；vllm_commit_date = GitHub committer date
_DATETIME_VALID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})$")


def validate_version_fields(rows: list[dict]) -> int:
    """写回前校验所有版本/格式字段合法性：非法值置空 + 告警，避免非法值存入矩阵。

    返回非法字段数。合法格式示例：0.26.0 / 8.5.1 / 2.6.0 / 0.13.0rc1；
    fork 附加字段：vllm_base 同版本规则，vllm_sha/vllm_commit 40 位 hex，
    image_digest 形如 sha256:<64hex>，vllm_repo 形如 owner/name，
    image_created/vllm_commit_date 为 ISO-8601（如 2026-07-27T07:39:42Z）。
    """
    bad = 0

    def _check(r: dict, field: str, valid_re) -> None:
        nonlocal bad
        v = r.get(field) or ""
        if v and not valid_re.match(v):
            print(f"[matrix] [!] {r['vllm-ascend']} 的 {field}={v!r} 非法，置空待人工", flush=True)
            r[field] = ""
            bad += 1

    for r in rows:
        for f in COMPANION_FIELDS:
            _check(r, f, _VERSION_VALID_RE)
        _check(r, "vllm_sha", _SHA_VALID_RE)
        _check(r, "vllm_commit", _SHA_VALID_RE)
        _check(r, "image_created", _DATETIME_VALID_RE)
        _check(r, "vllm_commit_date", _DATETIME_VALID_RE)
        _check(r, "image_digest", _DIGEST_VALID_RE)
        _check(r, "vllm_repo", _REPO_SLUG_VALID_RE)
    return bad


def default_matrix_path() -> str:
    try:
        cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
        return cfg.get("storage", {}).get("companion_file", "data/compatibility/vllm-ascend.json")
    except Exception:
        return "data/compatibility/vllm-ascend.json"


def suggest_from_issues(canonical_path: str | Path, min_issues: int = 1) -> None:
    """从已入库的 vllm-ascend issue 数据统计"某版本上真实部署的配套组合"（众数）。

    仅作人工核对的参考：issue 里的版本是真实部署环境（pip freeze 段），
    不是官方配套声明。镜像 build history 的 buildkit 参数只含 vllm 仓/ref
    （torch/torch_npu 版本不在其中），issue 众数仍是 torch/torch_npu 配套的
    唯一自动获取途径。
    """
    from collections import Counter

    from vllm_kb.github_pull import load_canonical

    docs = load_canonical(canonical_path)
    groups: dict[str, list] = {}
    for d in docs:
        if d.component != "vllm-ascend" or not d.version_span.min:
            continue
        groups.setdefault(d.version_span.min, []).append(d)
    print("[matrix] issue 数据参考（真实部署众数，非官方配套，仅供人工核对）：")
    shown = 0
    for ver in sorted(groups):
        docs_v = groups[ver]
        if len(docs_v) < min_issues:
            continue
        parts = [f"n={len(docs_v)}"]
        for field in ("vllm", "cann", "pytorch", "pytorch-ascend", "npu-driver"):
            vals = [d.component_versions.get(field) for d in docs_v if d.component_versions.get(field)]
            if vals:
                mode, cnt = Counter(vals).most_common(1)[0]
                parts.append(f"{field}={mode}({cnt})")
        print(f"    {ver:<24} " + " | ".join(parts))
        shown += 1
    if not shown:
        print("    (无足够带版本的 vllm-ascend issue 数据)")


def main() -> None:
    from vllm_kb.net import add_insecure_args, github_api_base, insecure_from_env, quay_base

    ap = argparse.ArgumentParser(description="自动生成/更新 vllm-ascend 组件配套矩阵")
    ap.add_argument("--matrix", default=None, help="矩阵文件路径（默认取 config.json 的 storage.companion_file）")
    ap.add_argument("--strict", action="store_true", help="存在缺口时以退出码 1 结束（CI 用）")
    ap.add_argument("--no-write", action="store_true", help="只报告不写回")
    ap.add_argument("--refresh-cache", action="store_true",
                    help="强制刷新跨运行缓存（GitHub release 说明 / requirements 兜底结果 / fork 层 SHA / 镜像 build-info）")
    ap.add_argument("--build-info-only", action="store_true",
                    help="只抓取/打印各 tag 的 build-info 摘要（写入 build_info.json 缓存，不写矩阵）")
    ap.add_argument("--suggest-from-issues", nargs="?", const="data/raw/canonical.jsonl", metavar="CANONICAL",
                    help="从 canonical 的 issue 数据统计配套参考（真实部署众数，不写回矩阵）")
    add_insecure_args(ap)
    args = ap.parse_args()

    insecure = args.insecure or insecure_from_env()
    qbase = quay_base(args.quay_base)
    gbase = github_api_base(args.github_base)
    if insecure:
        print("[matrix] --insecure：跳过 SSL 证书校验（真实业务环境）")
    if qbase != "https://quay.io" or gbase != "https://api.github.com":
        print(f"[matrix] 镜像源 quay={qbase} github={gbase}")

    if args.suggest_from_issues:
        suggest_from_issues(args.suggest_from_issues)
        if args.no_write:
            return

    matrix_path = Path(args.matrix or default_matrix_path())
    start = time.time()

    # 现有手工行（人工填写的优先保留）
    manual_rows: list[dict] = []
    if matrix_path.exists():
        manual_rows = json.loads(matrix_path.read_text(encoding="utf-8")).get("rows", []) or []
    ov_path = _overrides_path()
    if ov_path.exists():
        try:
            ov_rows = json.loads(ov_path.read_text(encoding="utf-8")).get("rows", []) or []
            manual_rows = apply_companion_overrides(manual_rows, ov_rows)
            print(f"[matrix] 合并仓库内人工补齐 {len(ov_rows)} 行（{ov_path.name}）", flush=True)
        except Exception as e:   # noqa: BLE001 —— 补齐文件坏了不影响自动矩阵
            print(f"[matrix] 读取 {ov_path} 失败，忽略：{e}", flush=True)
    print(f"[matrix] 现有手工行 {len(manual_rows)} 条（非空字段将优先保留）", flush=True)

    # 1) quay tag
    tags = fq.fetch_tags(insecure=insecure, base=qbase)
    groups = group_base_versions(tags)
    print(f"[matrix] 看护 tag 分组为 {len(groups)} 个基础版本（含模型专属镜像）", flush=True)

    # 2) 镜像 env + 3) release 说明（跨运行缓存：release TTL 7 天 / requirements 永久）
    token = get_quay_token(insecure=insecure, qbase=qbase)
    if args.build_info_only:
        print("[matrix] --build-info-only：只抓取 build-info 摘要（不写矩阵）", flush=True)
        n_found = n_total = 0
        for base in sorted(groups):
            for t in sorted(groups[base], key=lambda x: str(x.get("name") or "")):
                n_total += 1
                bi = fetch_build_info(t, token, insecure=insecure, qbase=qbase,
                                      refresh=args.refresh_cache)
                if not bi:
                    print(f"[matrix]   {t.get('name')}: 无 build-info", flush=True)
                    continue
                info = extract_build_info(bi)
                n_found += 1
                comps = ", ".join(f"{k}={v.get('version')}"
                                  for k, v in info["components"].items())
                print(f"[matrix]   {t.get('name')}: platform={info['platform'] or '-'} "
                      f"dockerfile={info['dockerfile'] or '-'} "
                      f"missing={','.join(info['missing']) or '-'} | {comps}", flush=True)
        print(f"[matrix] build-info 覆盖 {n_found}/{n_total} 个 tag", flush=True)
        return
    releases = fetch_releases(insecure=insecure, gbase=gbase, refresh=args.refresh_cache)
    print(f"[matrix] 获取 GitHub release 说明 {len(releases)} 条", flush=True)

    auto_rows = build_rows(groups, releases, token, insecure=insecure, qbase=qbase,
                           gbase=gbase, refresh_cache=args.refresh_cache)
    merged = merge_with_manual(auto_rows, manual_rows)
    # fork 行：clone 层扫描固化锁定 commit（digest 锚定 + 层 SHA 磁盘缓存，
    # 首次扫描后跨运行零层下载；--refresh-cache 强制重扫）+ fork SHA 的 commit 日期
    enrich_fork_sha(merged, groups, token, insecure=insecure, qbase=qbase,
                    refresh=args.refresh_cache, gbase=gbase)
    # 写回前版本号合法性校验：非法版本置空（不污染矩阵，缺口报告会列出）
    n_bad = validate_version_fields(merged)
    if n_bad:
        print(f"[matrix] [!] {n_bad} 个非法版本字段已置空（详见上方）", flush=True)
    n_gaps = report_gaps(merged)
    # commit 溯源统计：让"镜像 → commit"覆盖情况一眼可见
    n_img = sum(1 for r in merged if r.get("image_created"))
    n_com = sum(1 for r in merged if r.get("vllm_commit") or r.get("vllm_sha"))
    print(f"[matrix] commit 溯源: image_created {n_img}/{len(merged)} 行，"
          f"commit(vllm_commit 或 fork vllm_sha) {n_com}/{len(merged)} 行", flush=True)

    if not args.no_write:
        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "_comment": "vllm-ascend 组件配套矩阵（自动生成 + 人工修复）。新镜像以 build-info 为主证据"
                        "（components/platform/platforms/evidence）；旧镜像回退 env/buildkit/release/requirements；"
                        "npu-driver 需人工核对后填入。",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "rows": merged,
        }
        matrix_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[matrix] 已写回 {matrix_path}（{len(merged)} 行），总耗时 {time.time() - start:.1f}s", flush=True)

    if args.strict and n_gaps:
        sys.exit(1)


if __name__ == "__main__":
    main()
