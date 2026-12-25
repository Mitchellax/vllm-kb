"""生成版本日历：GitHub Releases API / GitCode Tags API -> data/compatibility/release_calendar.json。

版本日历内容：
    {
      "generated_at": "...",
      "repo": "vllm-project/vllm-ascend",
      "releases": [
        {"tag": "v0.23.0", "date": "2026-08-16T22:18:14Z", "prerelease": false, "kind": "release"},
        {"tag": "v0.23.0rc1", "date": "2026-07-19T13:55:17Z", "prerelease": true, "kind": "rc"}
      ]
    }

用途：
1. **置信度版本上界**（confidence.py version_at_date）：resolved_at -> 该日期前最近发布的版本，
   让 w_ver 从"只有 min 下界"升级为"[min, max] 区间"（修复落地版本上界）；
2. **版本形态判断**（version_kind）：正式 release vs rc/pre——用于故障分析时判断
   "0.18.0 是正式版"（用户部署形态影响修复 backport 判断）；
3. **组件配套**：与 companion 矩阵（vllm-ascend -> vllm/cann 版本）联动。

用法：
    python scripts/build_release_calendar.py                     # 默认 vllm-ascend（config.code.repo）
    python scripts/build_release_calendar.py --repo vllm-project/vllm
    python scripts/build_release_calendar.py --source memcache   # 指定 config 来源（GitCode 走 /tags）
    python scripts/build_release_calendar.py --repo Ascend/memcache  # 自动识别 config 中的 gitcode 源
    python scripts/build_release_calendar.py --all-repos
    python scripts/build_release_calendar.py --insecure          # 真实业务环境：跳过 SSL 证书校验
    python scripts/build_release_calendar.py --github-base http://mirror/api/v3
        # GitHub API 镜像（http/https 均可）；亦可用环境变量 VLLM_KB_GITHUB_BASE / VLLM_KB_INSECURE

GitCode 支持（2026-12 多项目扩展）：GitCode v5 无 Releases 列表接口，日历用
`GET /repos/{repo}/tags` 的 `commit.date`（tag 发布日/commit 日）生成；`--source` 或
按 repo 自动识别 config 中的 gitcode 源；`--all-repos` 覆盖 github + gitcode 源。
失败（网络/限流/非列表响应）保留旧日历不覆盖（CalendarFetchError/CalendarWriteRefused）。
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm_kb.config import AppConfig  # noqa: E402
from vllm_kb.gitcode_pull import (  # noqa: E402
    DEFAULT_GITCODE_API_BASE,
    gitcode_api_base,
)

_UA = {"User-Agent": "vllm-kb"}
DEFAULT_GITCODE_BASE = DEFAULT_GITCODE_API_BASE


class CalendarFetchError(RuntimeError):
    """releases 拉取失败（网络/证书/限流/镜像不可用）。

    **绝不能**用它的结果覆盖已有日历：抓不到 ≠ 没有 release。实测（本地代理掐 TLS）
    一次失败就把带 v0.23.0 的日历写成 `"releases": []`，下游 w_ver 与图里
    MERGED_IN→release 关联整体消失，而且**静默**（只有一行 warn）。
    """

    def __init__(self, repo: str, page: int, cause: Exception, partial: list[dict]):
        super().__init__(f"{repo} releases 拉取失败（page {page}）: {cause}")
        self.repo = repo
        self.page = page
        self.cause = cause
        self.partial = partial


class CalendarWriteRefused(RuntimeError):
    """写盘会丢数据（新结果为空而现有日历非空）→ 拒绝覆盖。"""


def _github_token(cfg: AppConfig) -> str:
    """GitHub token（未认证 60 次/小时/IP，**共享代理出口 IP 极易被限流**；带 token 5000/h）。

    取 github 来源配置的 token_env 指向的环境变量（config 加载时已自动注入）。
    """
    import os

    for sc in cfg.effective_sources():
        if sc.type == "github":
            return os.environ.get(sc.get("token_env", "GITHUB_TOKEN"), "") or ""
    return os.environ.get("GITHUB_TOKEN", "")


def _source_by_id(cfg: AppConfig, source_id: str):
    for sc in cfg.effective_sources():
        if sc.id == source_id:
            return sc
    return None


def _source_for_repo(cfg: AppConfig, repo: str, host: str | None = None):
    """按 repo 找 config 中的来源（github/gitcode；先精确、再大小写不敏感）。"""
    sources = [
        sc for sc in cfg.effective_sources()
        if sc.type in ("github", "gitcode") and sc.get("repo")
        and (host is None or sc.type == host)
    ]
    for sc in sources:
        if sc.get("repo") == repo:
            return sc
    low = str(repo or "").lower()
    for sc in sources:
        if str(sc.get("repo", "")).lower() == low:
            return sc
    return None


def _host_from_code_repos(cfg: AppConfig, repo: str) -> str:
    """repo 在 config.code.repos 中声明的 host（github|gitcode）；无则空串。"""
    low = str(repo or "").lower()
    for cr in getattr(cfg.code, "repos", []) or []:
        if cr.repo and str(cr.repo).lower() == low and cr.host in ("github", "gitcode"):
            return cr.host
    return ""


def _all_repos(cfg: AppConfig) -> list[tuple[str, str, str | None]]:
    """--all-repos：config 中全部 github + gitcode 源（含 code.repos 声明的多仓）。

    无任何 github/gitcode 源时回退旧默认两仓（保持旧 --all-repos 行为）。
    返回 [(repo, host, source_id)]，按配置顺序去重。
    """
    jobs: list[tuple[str, str, str | None]] = []
    seen: set[tuple[str, str]] = set()

    def add(repo, host, sid=None):
        repo = str(repo or "")
        if not repo or host not in ("github", "gitcode"):
            return
        key = (repo, host)
        if key in seen:
            return
        seen.add(key)
        jobs.append((repo, host, sid))

    for sc in cfg.effective_sources():
        if sc.type in ("github", "gitcode"):
            add(sc.get("repo"), sc.type, sc.id)
    for cr in getattr(cfg.code, "repos", []) or []:
        if cr.repo and cr.host in ("github", "gitcode"):
            add(cr.repo, cr.host, None)
    if not jobs:
        add("vllm-project/vllm-ascend", "github")
        add("vllm-project/vllm", "github")
    return jobs


def plan_jobs(cfg: AppConfig, repo: str | None = None, source: str | None = None,
              all_repos: bool = False) -> list[tuple[str, str, str | None]]:
    """计算本次日历任务 [(repo, host, source_id)]。

    - all_repos=True：覆盖 config 中全部 github + gitcode 源；
    - source 指定：按来源 id 取其 type/repo（--repo 可覆盖 repo）；
    - 否则按 repo（缺省 config.code.repo）自动识别 config 来源 / code.repos 的 host，
      识别不到时按 GitHub 处理（保持旧行为）。
    """
    if all_repos:
        return _all_repos(cfg)
    if source:
        sc = _source_by_id(cfg, source)
        if sc is None:
            raise ValueError(f"未找到来源 id={source}")
        if sc.type not in ("github", "gitcode"):
            raise ValueError(f"来源 {source} 类型为 {sc.type}（仅支持 github/gitcode）")
        target = repo or sc.get("repo") or ""
        if not target:
            raise ValueError(f"来源 {source} 未配置 repo")
        return [(target, sc.type, sc.id)]
    target = repo or cfg.code.repo
    sc = _source_for_repo(cfg, target)
    if sc is not None:
        return [(target, sc.type, sc.id)]
    host = _host_from_code_repos(cfg, target)
    if not host:
        # config 未声明时的兜底：Ascend/、cann/ 是 GitCode 组织（design §1.1），
        # 其余按 GitHub 处理（保持旧行为）。
        low = str(target or "").lower()
        host = "gitcode" if low.startswith(("ascend/", "cann/")) else "github"
    return [(target, host, None)]


def _gitcode_token(cfg: AppConfig, repo: str | None = None,
                   source_id: str | None = None) -> str:
    """GitCode PAT：匹配 gitcode 来源的 token / token_env（默认 GITCODE_TOKEN）。

    与 GitHub 不同：GitCode 匿名可读但共享限流极易 429（400/分、4000/时），默认建议
    配 PAT。匹配不到来源时回退环境变量 GITCODE_TOKEN。
    """
    import os

    matched = []
    for sc in cfg.effective_sources():
        if sc.type != "gitcode":
            continue
        if source_id and sc.id == source_id:
            matched.insert(0, sc)
        elif repo and str(sc.get("repo", "")).lower() == str(repo).lower():
            matched.append(sc)
    for sc in matched:
        token_env = sc.get("token_env") or "GITCODE_TOKEN"
        tok = sc.get("token") or os.environ.get(token_env, "")
        if tok:
            return str(tok)
    return os.environ.get("GITCODE_TOKEN", "")


def _gitcode_base_for(cfg: AppConfig, repo: str | None = None,
                      source_id: str | None = None,
                      cli_base: str | None = None) -> str:
    """GitCode API 前缀：--gitcode-base > 来源 api_base > VLLM_KB_GITCODE_BASE > 默认。"""
    if cli_base:
        return cli_base.rstrip("/")
    sc = _source_by_id(cfg, source_id) if source_id else None
    if sc is not None and sc.type != "gitcode":
        sc = None
    if sc is None and repo:
        sc = _source_for_repo(cfg, repo, host="gitcode")
    if sc is not None and sc.get("api_base"):
        return str(sc.get("api_base")).rstrip("/")
    return gitcode_api_base(None)


def fetch_tags(repo: str, insecure: bool = False, base: str = DEFAULT_GITCODE_BASE,
               token: str = "", gbase: str | None = None) -> list[dict]:
    """GitCode Tags API 全量拉取（分页）。返回 [{tag, date, prerelease}...] 按日期降序。

    用 `/repos/{repo}/tags` 的 `commit.date` 作为版本日期（GitCode 无 v5 Releases
    列表）。与 fetch_releases 同一契约：**任何一页失败都抛 CalendarFetchError**
    （不返回残缺列表），旧日历必须保留；非 200/非列表响应（限流错误体/网关页）同样
    算失败，不把错误 dict 当正常批次。
    """
    from vllm_kb.net import get_session, parse_json

    if gbase:  # 与 fetch_releases 的 gbase 参数名对齐（可选别名）
        base = gbase

    headers = dict(_UA)
    headers["Accept"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    s = get_session(insecure)
    releases: list[dict] = []
    page = 1
    while True:
        url = f"{base.rstrip('/')}/repos/{repo}/tags?per_page=100&page={page}"
        try:
            r = s.get(url, timeout=30, headers=headers)
            # GitCode `/tags` 实测返回 201 Created（body 即标签数组），按成功处理。
            if r.status_code not in (200, 201):
                snippet = (r.text or "").strip().replace("\n", " ")[:160]
                raise RuntimeError(f"HTTP {r.status_code}: {snippet or '<空响应体>'}")
            body = parse_json(r, f"{repo} tags page {page}")
            if isinstance(body, dict):
                for key in ("items", "tags", "data"):
                    if isinstance(body.get(key), list):
                        body = body[key]
                        break
            if not isinstance(body, list) or any(not isinstance(x, dict) for x in body):
                raise RuntimeError(f"响应不是 tag 列表（限流/错误体?）：{str(body)[:160]}")
            if not body:
                break
            for tag in body:
                name = tag.get("name") or tag.get("tag_name")
                commit = tag.get("commit") or {}
                date = (commit.get("date") if isinstance(commit, dict) else None) \
                    or tag.get("date") or tag.get("created_at")
                if name and date:
                    name = str(name)
                    releases.append({
                        "tag": name,
                        "date": str(date),
                        # GitCode tags 无 prerelease 标志：按版本形态推断（与 classify 一致）
                        "prerelease": classify_version(name) != "release",
                    })
            if len(body) < 100:
                break
            page += 1
        except Exception as e:
            print(f"[warn] {repo} tags 拉取失败（page {page}）: {e}")
            raise CalendarFetchError(repo, page, e, releases) from e
    releases.sort(key=lambda r: r["date"], reverse=True)
    return releases


# 别名（与 fetch_releases 命名风格对齐；测试/调用方两种叫法均可）
fetch_gitcode_tags = fetch_tags


def fetch_releases(repo: str, insecure: bool = False, gbase: str = "https://api.github.com",
                   token: str = "") -> list[dict]:
    """GitHub Releases API 全量拉取（分页）。返回 [{tag, date, prerelease}...] 按日期降序。

    走 **requests**（get_session：代理掐 TLS 自动直连兜底）——**不用 urllib**：实测
    （2026-10-16 deploy）同一台机器上 urllib/OpenSSL 的 TLS ClientHello 被环境按指纹
    掐断（api.github.com 的 vllm-ascend releases 路径 7/7 `EOF occurred in violation
    of protocol`，代理与直连全灭、加重试也无解；requests 同 URL 稳定 200）。

    **任何非 200 / 非 release 列表形状的响应都算拉取失败**（实测第二坑：共享代理出口
    IP 撞 GitHub 限流，403 + JSON dict 体被当成正常批次，遍历 dict 得到字符串 key、
    `rel.get` 裸 AttributeError 炸穿——状态码/形状必须显式校验）。
    token 仅在走官方 api.github.com 时附加（**不向镜像前缀泄凭证**）。

    任何一页失败都抛 CalendarFetchError（带已抓到的部分），**不返回残缺列表**：
    部分结果若落盘，会让日历比原来更小（旧版本文档的 tag->日期映射丢失），
    且与"真失败"无法区分。宁可保留上一版完整日历，下次再拉。
    """
    from vllm_kb.net import get_session, parse_json

    headers = dict(_UA)
    if token and gbase.rstrip("/") == "https://api.github.com":
        headers["Authorization"] = f"Bearer {token}"
    s = get_session(insecure)
    releases: list[dict] = []
    page = 1
    while True:
        url = f"{gbase.rstrip('/')}/repos/{repo}/releases?per_page=100&page={page}"
        try:
            r = s.get(url, timeout=30, headers=headers)
            if r.status_code != 200:
                snippet = (r.text or "").strip().replace("\n", " ")[:160]
                raise RuntimeError(f"HTTP {r.status_code}: {snippet or '<空响应体>'}")
            batch = parse_json(r, f"{repo} releases page {page}")
            if not isinstance(batch, list) or any(not isinstance(x, dict) for x in batch):
                raise RuntimeError(f"响应不是 release 列表（限流/错误体?）：{str(batch)[:160]}")
            if not batch:
                break
            for rel in batch:
                if rel.get("tag_name") and rel.get("published_at"):
                    releases.append({
                        "tag": rel["tag_name"],
                        "date": rel["published_at"],
                        "prerelease": bool(rel.get("prerelease")),
                    })
            if len(batch) < 100:
                break
            page += 1
        except Exception as e:
            print(f"[warn] {repo} releases 拉取失败（page {page}）: {e}")
            raise CalendarFetchError(repo, page, e, releases) from e
    # 按日期降序
    releases.sort(key=lambda r: r["date"], reverse=True)
    return releases


def classify_version(tag: str) -> str:
    """版本形态分类：release（正式）| rc（预发布）| pre（早期预发布）。

    规则（vllm/vllm-ascend 惯例：vX.Y.Z 正式，vX.Y.ZrcN 预发布）：
    - 含 'rc' -> rc
    - 含 'alpha'/'beta'/'dev'/'post' -> pre
    - 其余纯 semver -> release
    """
    t = tag.lower()
    if "rc" in t:
        return "rc"
    if any(k in t for k in ("alpha", "beta", "dev", "pre", "post")):
        return "pre"
    return "release"


def build_calendar(repo: str, insecure: bool = False, gbase: str = "https://api.github.com",
                   token: str = "", host: str = "github",
                   gitcode_base: str = DEFAULT_GITCODE_BASE,
                   gitcode_token: str = "") -> dict:
    """生成单仓日历。host="gitcode" 时走 /tags（commit.date）；否则 GitHub Releases。"""
    if host == "gitcode":
        releases = fetch_tags(repo, insecure=insecure, base=gitcode_base,
                              token=gitcode_token)
    else:
        releases = fetch_releases(repo, insecure=insecure, gbase=gbase, token=token)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo": repo,
        "releases": [
            {**r, "kind": classify_version(r["tag"])}
            for r in releases
        ],
    }


def build_calendar_gitcode(repo: str, insecure: bool = False,
                           base: str = DEFAULT_GITCODE_BASE, token: str = "",
                           gbase: str | None = None) -> dict:
    """GitCode 单仓日历（/tags 的 commit.date）；等价 build_calendar(..., host="gitcode")。"""
    return build_calendar(repo, insecure=insecure, host="gitcode",
                          gitcode_base=gbase or base, gitcode_token=token)


def calendar_output_path(cfg: AppConfig, calendar: dict, path: Path | None = None) -> Path:
    """日历输出路径：--all-repos 时每仓库独立文件 release_calendar.{repo}.json，
    单仓库默认 data/compatibility/release_calendar.json。"""
    if path is not None:
        return path
    repo_slug = calendar.get("repo", "").replace("/", "-")
    if repo_slug:
        return cfg.resolve(f"data/compatibility/release_calendar.{repo_slug}.json")
    return cfg.resolve("data/compatibility/release_calendar.json")


def would_drop_releases(out: Path, calendar: dict) -> str:
    """写盘前的丢数据检查。返回拒绝原因，空串 = 可以写。

    只拦"新结果为空、现有非空"这一种**确定**的丢数据：抓取失败（见
    CalendarFetchError）与"该仓库真的没有 release"在结果上无从区分，所以
    宁可保留旧日历并告警。现有文件缺失/为空/损坏时不拦（首次生成照常）。
    """
    new_n = len(calendar.get("releases") or [])
    if new_n:
        return ""
    try:
        old = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    old_n = len((old or {}).get("releases") or [])
    if old_n:
        return (f"新结果 0 个 release，而现有 {out.name} 有 {old_n} 个——"
                f"拒绝覆盖（抓取失败 ≠ 没有 release）")
    return ""


def write_calendar(cfg: AppConfig, calendar: dict, path: Path | None = None,
                   force: bool = False) -> Path:
    """写日历。默认受保护：会用空结果清掉现有 release 时抛 CalendarWriteRefused。"""
    out = calendar_output_path(cfg, calendar, path)
    if not force:
        reason = would_drop_releases(out, calendar)
        if reason:
            raise CalendarWriteRefused(reason)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calendar, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main() -> None:
    from vllm_kb.net import add_insecure_args, github_api_base, insecure_from_env

    ap = argparse.ArgumentParser(description="生成版本日历（GitHub Releases / GitCode Tags）")
    ap.add_argument("--repo", default=None,
                    help="仓库（默认 config.code.repo；GitCode 仓库自动按 /tags 生成）")
    ap.add_argument("--source", default=None,
                    help="数据源 id（github/gitcode）；省略时按仓库自动识别 config 来源")
    ap.add_argument("--all-repos", action="store_true",
                    help="config 中全部 github + gitcode 源（无则回退 vllm-ascend + vllm）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--gitcode-base", default=None,
                    help=f"GitCode API 镜像前缀（默认 {DEFAULT_GITCODE_BASE}；"
                         f"亦可用环境变量 VLLM_KB_GITCODE_BASE）")
    add_insecure_args(ap)
    args = ap.parse_args()

    insecure = args.insecure or insecure_from_env()
    gbase = github_api_base(args.github_base)
    if insecure:
        print("[calendar] --insecure：跳过 SSL 证书校验（真实业务环境）")
    if gbase != "https://api.github.com":
        print(f"[calendar] GitHub API 镜像 {gbase}")

    cfg = AppConfig.load(args.config)
    try:
        jobs = plan_jobs(cfg, repo=args.repo, source=args.source,
                         all_repos=args.all_repos)
    except ValueError as e:
        print(f"[calendar] {e}", file=sys.stderr)
        sys.exit(2)

    failed: list[str] = []
    token = _github_token(cfg)
    if any(host == "github" for _, host, _ in jobs) and token:
        print("[calendar] 已附加 GitHub token（限流 5000/h）")
    for repo, host, sid in jobs:
        try:
            if host == "gitcode":
                base = _gitcode_base_for(cfg, repo, sid, args.gitcode_base)
                gtoken = _gitcode_token(cfg, repo, sid)
                print(f"[calendar] 拉取 {repo} tags（GitCode：{base}）...", flush=True)
                if gtoken:
                    print("[calendar] 已附加 GitCode token（限流 400/分、4000/时）")
                else:
                    print("[warn] [calendar] 未配置 GitCode token（GITCODE_TOKEN）；"
                          "匿名共享限流易 429", flush=True)
                cal = build_calendar(repo, insecure=insecure, host="gitcode",
                                     gitcode_base=base, gitcode_token=gtoken)
            else:
                print(f"[calendar] 拉取 {repo} releases ...", flush=True)
                cal = build_calendar(repo, insecure=insecure, gbase=gbase, token=token)
        except CalendarFetchError as e:
            print(f"[warn] {repo}: {e}；**保留上一版日历不覆盖**", flush=True)
            failed.append(repo)
            continue
        try:
            out = write_calendar(cfg, cal)
        except CalendarWriteRefused as e:
            print(f"[warn] {repo}: {e}；**保留上一版日历不覆盖**", flush=True)
            failed.append(repo)
            continue
        kinds = {}
        for r in cal["releases"]:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        n_rel = len(cal["releases"])
        print(f"[calendar] {repo}: {n_rel} 个 release（{kinds}）-> {out}")
        if n_rel:
            print(f"[calendar] 最近 5 个:")
            for r in cal["releases"][:5]:
                print(f"  {r['tag']:14s} {r['date'][:10]}  {r['kind']}")
    if failed:
        print(f"[calendar] 失败 {len(failed)}/{len(jobs)}：{', '.join(failed)}"
              f"（旧日历已保留；检查代理/证书，必要时 --insecure 或 "
              f"VLLM_KB_GITHUB_BASE / VLLM_KB_GITCODE_BASE）")
        sys.exit(1)


if __name__ == "__main__":
    main()
