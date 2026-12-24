"""GitCode（api.gitcode.com v5，AtomGit 同源）数据采集：issues / PRs / 评论 / 关联。

数据源之一（type=gitcode）。与 GitHub 采集（github_pull）同构：拉取阶段只落原始 JSON
+ checkpoint，canonical 由 recanonicalize() 从原始数据可再生；入库仍走统一 pipeline。

原始数据布局（raw_dir 下）：
    issues/{n}.json     issue 列表/详情条目（原样 JSON）
    prs/{n}.json        PR 列表/详情条目（原样 JSON）
    comments/{n}.json   评论列表（issue → /issues/{n}/comments；PR → /pulls/{n}/comments）
    links/{n}.json      关联摘要 {"prs": [...], "issues": [...]}
                        issue 调 /issues/{n}/pull_requests；PR 调 /pulls/{n}/issues；
                        失败/404 忽略并记空（不阻断采集）

checkpoint（默认 data/checkpoints/{source.id}.json）：
    {"watermark": <ISO8601 或 null>,
     "issues": {"<n>": "<updated_at>"},
     "prs": {"<n>": "<updated_at>"}}

拉取语义（与 GitHub 单入口一致：水位线分派）：
- 水位线存在（或显式 since）→ 时间窗增量：`sort=updated&direction=desc&since=窗口起点`，
  从新往旧翻页，遇到 updated_at < 窗口即停；issues 与 PRs 分别走查；评论/关联按 item 拉。
- 水位线缺失且无 since → 全量枚举（issues 全部页 + PRs 全部页，max_issues 上限；0=全量）。
- 已拉条目 updated_at 未变 → 跳过重拉；变化（或 raw 缺失）→ 覆盖 raw/评论/links。
- **干净走完**（未被 max_issues/limit 截断、无异常）才把 watermark 推进到本轮最大
  updated_at；中途异常/截断不推进。增量窗口失败重跑从窗口起点重试（已拉条目幂等跳过）。
- pull_missing：从头枚举、跳过 raw/checkpoint 已有编号、只拉缺失（含评论/links），
  不推进/不依赖窗口。pull_numbers：定向补拉（先试 /pulls/{n}，404 再 /issues/{n}）。

GitCode 无 GitHub 式 timeline / cross-referenced 事件：issue↔PR 关联走
`/issues/{n}/pull_requests` 与 `/pulls/{n}/issues`，写入 extra["fixed_by"] / ["fixes"] /
["crossrefs"]，由 graph 建 FIXES / REFERENCES 边。

接口事实（已实测/官方文档）：
- base `https://api.gitcode.com/api/v5`（可配 api_base；api.atomgit.com 同源）；
- PAT：`Authorization: Bearer <token>`（source.token 或 token_env，默认 GITCODE_TOKEN）；
  匿名可读但共享限流极易 429（默认 400/分、4000/时）；
- 分页 page 从 1 递增，返回空或少于 per_page 结束；列表响应兼容数组或 {"items": [...]}；
- 401/403 等 4xx 永久错误（原样抛 requests.HTTPError）；5xx/429 重试；
  传输异常耗尽抛 GitcodeUnreachable。
"""
from __future__ import annotations

import datetime
import json
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import requests

from .components import default_component_for_repo, extract_component_versions
from .config import PROJECT_ROOT, SourceCfg
from .github_pull import _split_environment
from .models import KbDocument, VersionSpan
from .net import get_session, insecure_from_env, parse_json

if TYPE_CHECKING:
    from .config import AppConfig


DEFAULT_GITCODE_API_BASE = "https://api.gitcode.com/api/v5"


def gitcode_api_base(args_base: Optional[str] = None) -> str:
    """解析 GitCode API 前缀：命令行/显式参数 > 环境变量 VLLM_KB_GITCODE_BASE > 默认。"""
    return (args_base or os.environ.get("VLLM_KB_GITCODE_BASE")
            or DEFAULT_GITCODE_API_BASE).rstrip("/")


# 标签版本抽取（弱信号）：按组件区分版本线，避免 GitHub 时代只认 0.x 的局限。
# - vllm/vllm-ascend：0.x（允许 0.6.x 这类两段式标签）
# - mooncake：0.x（含 .postN）；memcache/memfabric：1.x；pytorch-ascend：2.x
# - cann：8.x / 9.x（含 .P253、.RC2、-beta.2 等后缀）
# 标签里带组件名时用该组件的模式；没有组件名时回退 source.component 的模式。
_LABEL_VERSION_PATTERNS: dict[str, re.Pattern] = {
    "vllm": re.compile(r"(?<![0-9A-Za-z])v?(0\.\d+(?:\.\d+)?)"),
    "vllm-ascend": re.compile(r"(?<![0-9A-Za-z])v?(0\.\d+(?:\.\d+)?)"),
    "mooncake": re.compile(r"(?<![0-9A-Za-z])v?(0\.\d+(?:\.\d+)?(?:\.?post\d+)?)"),
    "memcache": re.compile(r"(?<![0-9A-Za-z])v?(1\.\d+(?:\.\d+)?(?:\.?post\d+)?)"),
    "memfabric": re.compile(r"(?<![0-9A-Za-z])v?(1\.\d+(?:\.\d+)?(?:\.?post\d+)?)"),
    "cann": re.compile(
        r"(?<![0-9A-Za-z])v?([89]\.\d+(?:\.\d+)?(?:\.?[Pp]\d+)?"
        r"(?:\.?[Rr][Cc]\d+)?(?:-(?:alpha|beta)\.?\d+)?)"
    ),
    "pytorch-ascend": re.compile(
        r"(?<![0-9A-Za-z])v?(2\.\d+(?:\.\d+)?(?:\.?post\d+)?(?:\.?rc\d+)?)"),
    "pytorch": re.compile(r"(?<![0-9A-Za-z])v?(2\.\d+(?:\.\d+)?)"),
    "npu-driver": re.compile(r"(?<![0-9A-Za-z])v?(\d+\.\d+(?:\.\d+)?(?:\.?rc\d+)?)"),
}


class GitcodeUnreachable(RuntimeError):
    """GitCode **不可达**（连接/超时/TLS 层重试耗尽）。

    与"服务端明确报错"（4xx/5xx/限流）区分开：这类失败是环境/链路问题，数据源本身
    没坏，调用方（pipeline）可降级继续（本轮不更新该来源），而不是把整个构建判失败。
    """


# ---------------- 小工具 ----------------

def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _parse_ts(value: Any) -> Optional[float]:
    """ISO8601 → epoch 秒；解析失败返回 None（调用方回退字符串比较）。"""
    if not value:
        return None
    txt = str(value).strip()
    if not txt:
        return None
    try:
        dt = datetime.datetime.fromisoformat(txt.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


def _cmp_ts(a: Any, b: Any) -> int:
    """时间先后：>0 表示 a 晚于 b；解析失败时回退字符串比较。"""
    ta, tb = _parse_ts(a), _parse_ts(b)
    if ta is not None and tb is not None:
        return (ta > tb) - (ta < tb)
    sa, sb = str(a or ""), str(b or "")
    return (sa > sb) - (sa < sb)


def _max_ts(cur: Optional[str], cand: Optional[str]) -> Optional[str]:
    if not cand:
        return cur
    if not cur:
        return cand
    return cand if _cmp_ts(cand, cur) > 0 else cur


def _user_login(obj: dict) -> str:
    user = obj.get("user") or obj.get("author") or {}
    if isinstance(user, dict):
        return str(user.get("login") or user.get("name") or user.get("username") or "unknown")
    return str(user or "unknown")


def _label_names(labels: Any) -> list[str]:
    out: list[str] = []
    for label in labels or []:
        if isinstance(label, str):
            name = label
        elif isinstance(label, dict):
            name = label.get("name") or label.get("title") or ""
        else:
            name = ""
        if name:
            out.append(str(name))
    return out


def _as_list(data: Any, what: str) -> list:
    """列表响应兼容：数组或 {"items": [...]}；其他形状（错误体/限流页）显式报错。"""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "data", "list", "values"):
            val = data.get(key)
            if isinstance(val, list):
                return val
    raise RuntimeError(
        f"{what}：响应不是列表（可能为错误体/限流页）：{str(data)[:200]}")


def _link_items(data: Any) -> list[dict]:
    """关联响应兼容：数组 / {"items": [...]} / 单个对象。"""
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("items", "data", "list"):
            val = data.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        if data.get("number") is not None:
            return [data]
    return []


def _repo_from_obj(obj: dict) -> str:
    """从条目里取 repo（owner/name）；取不到返回空串（调用方回退当前 repo）。"""
    if not isinstance(obj, dict):
        return ""
    repo = obj.get("repo") or obj.get("repo_name")
    if isinstance(repo, dict):
        repo = repo.get("full_name") or repo.get("path") or repo.get("name")
    if isinstance(repo, str) and repo:
        return repo
    r = obj.get("repository")
    if isinstance(r, str) and r:
        return r
    if isinstance(r, dict):
        full = r.get("full_name") or r.get("path")
        if isinstance(full, str) and full:
            return full
        name = r.get("name") or r.get("repo")
        owner = r.get("owner")
        if isinstance(owner, dict):
            owner = owner.get("login") or owner.get("name")
        if isinstance(name, str) and name and isinstance(owner, str) and owner:
            return f"{owner}/{name}"
    return ""


def _is_merged(item: dict) -> bool:
    """PR 是否已合并：state=="merged" 或 merged_at 非空（或 merged 为真）。"""
    state = str(item.get("state") or "").lower()
    if state == "merged" or item.get("merged_at"):
        return True
    merged = item.get("merged")
    return merged is True or str(merged).lower() in ("true", "1")


def _normalize_state(obj: dict, is_pr: bool) -> str:
    state = str(obj.get("state") or "").lower()
    if is_pr:
        if state == "merged" or obj.get("merged_at") or obj.get("merged") is True:
            return "merged"
        if state in ("closed", "merged"):
            return "closed"
        return "open"
    return "closed" if state in ("closed", "merged") else "open"


def _looks_like_pr(item: dict) -> bool:
    """item 是否 PR（_to_doc 未显式给 is_pr 时的兜底判断）。"""
    if not isinstance(item, dict):
        return False
    if "pull_request" in item or item.get("merged_at") or _is_merged(item):
        return True
    if str(item.get("state") or "").lower() == "merged":
        return True
    return "head" in item and "base" in item


def _raw_sort_key(p: Path):
    try:
        return (0, int(p.stem))
    except ValueError:
        return (1, p.stem)


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, json.JSONDecodeError) as e:
        print(f"[warn] {path} 解析失败，按空值处理: {e}")
        return default


class GitcodePuller:
    """GitCode 采集器：issues + PRs + 评论 + 关联（见模块 docstring）。"""

    def __init__(self, source: SourceCfg, project_root: Path = PROJECT_ROOT,
                 app_cfg: Optional["AppConfig"] = None):
        self.source = source
        self.id = source.id
        self.repo = source.get("repo") or "Ascend/memcache"
        self.repo_slug = self.repo.replace("/", "-")  # source_id 命名空间
        # 主组件：来源显式指定优先，否则按仓库推断（memcache / mooncake / cann / ...）
        self.component = source.get("component", "") or default_component_for_repo(self.repo)
        # 真实业务环境（SSL 被禁/自签证书）：VLLM_KB_INSECURE=1 或来源配置 insecure: true
        self.insecure = insecure_from_env() or bool(source.get("insecure", False))
        self.api_base = gitcode_api_base(source.get("api_base") or None)
        raw_per_page = source.get("per_page", 100)
        if raw_per_page is None:
            raw_per_page = 100
        self.per_page = max(1, min(100, int(raw_per_page)))
        self.max_issues = int(source.get("max_issues", 0) or 0)  # 0 = 全量
        self.issue_state = str(source.get("issue_state", "all") or "all")
        if self.issue_state not in ("open", "closed", "all"):
            print(f"[gitcode:{self.id}] issue_state={self.issue_state!r} 非法"
                  f"（open|closed|all），按 all 处理")
            self.issue_state = "all"
        self.include_prs = bool(source.get("include_prs", True))
        self.fetch_comments = bool(source.get("fetch_comments", True))
        self.fetch_associations = bool(source.get("fetch_associations", True))
        self.request_timeout_seconds = source.get("request_timeout_seconds", 30)
        self.max_retries = max(0, int(source.get("max_retries", 3) or 0))
        backoff = source.get("retry_backoff_seconds", 5)
        self.retry_backoff_seconds = 5 if backoff is None else backoff
        # 主动限速（2026-12）：官方默认 400/分、4000/时；留余量，默认 180/分、2400/时。
        # 0 = 不启用（不建议：限流靠 429 事后退避会拖慢全量）。
        self.max_requests_per_minute = max(0, int(source.get("max_requests_per_minute", 180) or 0))
        self.max_requests_per_hour = max(0, int(source.get("max_requests_per_hour", 2400) or 0))
        self._min_times: deque[float] = deque()
        self._hour_times: deque[float] = deque()
        # raw/checkpoint 路径：提供 app_cfg 时经 AppConfig.resolve 解析（支持
        # VLLM_KB_DATA_ROOT 数据根重定向）；未提供时保持 project_root 直拼形态。
        self.app_cfg = app_cfg
        raw_dir = source.get("raw_dir") or f"data/raw/{source.id}"
        checkpoint_file = source.get("checkpoint_file") or f"data/checkpoints/{source.id}.json"
        if app_cfg is not None:
            self.raw_dir = app_cfg.resolve(raw_dir)
            self.checkpoint_path = app_cfg.resolve(checkpoint_file)
        else:
            self.raw_dir = project_root / raw_dir
            self.checkpoint_path = project_root / checkpoint_file

        self.session = get_session(self.insecure)
        self.session.headers.update(
            {"Accept": "application/json", "User-Agent": "vllm-kb/0.1"})
        token_env = source.get("token_env") or "GITCODE_TOKEN"
        token = source.get("token", "") or os.environ.get(token_env, "")
        self.has_token = bool(token)
        if token:
            self.session.headers.update({"Authorization": f"Bearer {token}"})
        self.base = self.api_base.rstrip("/")

    # ---------------- HTTP 与限流 ----------------

    def _throttle(self) -> None:
        """主动令牌桶限速（滑动窗口）：分钟/小时两个窗口都留余量，宁慢勿 429。"""
        if not self.max_requests_per_minute and not self.max_requests_per_hour:
            return
        while True:
            now = time.time()
            while self._min_times and self._min_times[0] <= now - 60:
                self._min_times.popleft()
            while self._hour_times and self._hour_times[0] <= now - 3600:
                self._hour_times.popleft()
            waits: list[float] = []
            if self.max_requests_per_minute and len(self._min_times) >= self.max_requests_per_minute:
                waits.append(self._min_times[0] + 60 - now)
            if self.max_requests_per_hour and len(self._hour_times) >= self.max_requests_per_hour:
                waits.append(self._hour_times[0] + 3600 - now)
            if not waits:
                break
            time.sleep(max(0.05, min(max(waits), 30.0)))
        t = time.time()
        self._min_times.append(t)
        self._hour_times.append(t)

    def _sleep_for_rate_limit(self, r, attempt: int = 0) -> None:
        """限流等待：Retry-After > X-RateLimit-Reset > 指数退避（retry_backoff * 2^attempt）。"""
        headers = getattr(r, "headers", None) or {}
        wait: Optional[float] = None
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after:
            try:
                wait = max(0.0, float(retry_after))
            except (TypeError, ValueError):
                wait = None
        if wait is None:
            reset = headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset")
            if reset:
                try:
                    wait = max(0.0, float(reset) - time.time() + 1)
                except (TypeError, ValueError):
                    wait = None
        if wait is None:
            wait = self.retry_backoff_seconds * (2 ** attempt)
        print(f"[gitcode:{self.id}] 限流 HTTP {getattr(r, 'status_code', '?')}，"
              f"等待 {wait:.0f}s ...", flush=True)
        time.sleep(wait)

    def _get(self, url: str, params: dict | None = None) -> requests.Response:
        """GET 统一入口：5xx/429 重试（Retry-After 或指数退避）；传输异常耗尽抛
        GitcodeUnreachable；401/403/404 等 4xx 永久错误原样抛 requests.HTTPError
        （调用方按 status_code 分支：pull_numbers 404 回退、links 404 记空）。
        """
        note = ""
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                r = self.session.request("GET", url, params=params,
                                         timeout=self.request_timeout_seconds)
            except requests.RequestException as e:
                if attempt >= self.max_retries:
                    raise GitcodeUnreachable(
                        f"GET {url} 网络不可达（已重试 {self.max_retries} 次）："
                        f"{type(e).__name__}: {str(e)[:200]}") from e
                wait = self.retry_backoff_seconds * (2 ** attempt)
                print(f"[gitcode:{self.id}] GET 网络异常（{type(e).__name__}），"
                      f"{wait:.0f}s 后重试（{attempt + 1}/{self.max_retries}）："
                      f"{str(e)[:160]}", flush=True)
                try:
                    self.session.close()  # 丢弃可能已损坏的连接池
                except Exception:
                    pass
                time.sleep(wait)
                continue

            status = getattr(r, "status_code", 0)
            if status == 200:
                return r
            if status == 429:
                if attempt >= self.max_retries:
                    note = "HTTP 429（限流）"
                    break
                self._sleep_for_rate_limit(r, attempt)
                note = f"HTTP 429（已等待 {attempt + 1} 次）"
                continue
            if status >= 500:
                if attempt >= self.max_retries:
                    note = f"HTTP {status}"
                    break
                wait = self.retry_backoff_seconds * (2 ** attempt)
                print(f"[gitcode:{self.id}] GET 服务端 {status}，{wait:.0f}s 后重试"
                      f"（{attempt + 1}/{self.max_retries}）：{url}", flush=True)
                time.sleep(wait)
                note = f"HTTP {status}"
                continue
            # 其余 4xx（401/403/404...）：永久错误，不重试
            print(f"[gitcode:{self.id}] GET HTTP {status}（永久错误，不重试）：{url}",
                  flush=True)
            r.raise_for_status()
            # 防御：mock/异常响应未抛错时也保证调用方拿到带 .response 的 HTTPError
            raise requests.HTTPError(f"HTTP {status}: {url}", response=r)
        raise RuntimeError(
            f"GET 重试失败（已尝试 {self.max_retries + 1} 次）：{url} —— "
            f"最后原因 {note or '未知'}")

    # ---------------- 分页 / 端点 ----------------

    def _endpoint(self, kind: str) -> str:
        return f"{self.base}/repos/{self.repo}/{'pulls' if kind == 'prs' else 'issues'}"

    def _list_pages(self, url: str, params: dict | None, what: str):
        """按 page=1.. 翻页，返回空或少于 per_page 结束（不依赖 total）。"""
        page = 1
        while True:
            p = dict(params or {})
            p["page"] = page
            p["per_page"] = self.per_page
            r = self._get(url, p)
            data = parse_json(r, f"{what} 第 {page} 页响应")
            batch = _as_list(data, f"{what} 第 {page} 页")
            if not batch:
                return
            yield page, batch
            if len(batch) < self.per_page:
                return
            page += 1

    # ---------------- checkpoint ----------------

    def _load_checkpoint(self) -> dict:
        data: Any = {}
        if self.checkpoint_path.exists():
            try:
                data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                print(f"[warn] [gitcode:{self.id}] checkpoint 解析失败，按空 checkpoint 处理"
                      f"（下次全量重建水位线）: {e}")
                data = {}
        if not isinstance(data, dict):
            data = {}
        cp: dict[str, Any] = {"watermark": data.get("watermark") or None,
                              "issues": {}, "prs": {}}
        for kind in ("issues", "prs"):
            raw = data.get(kind) or {}
            if isinstance(raw, dict):
                for key, val in raw.items():
                    if isinstance(val, dict):  # 兼容 {n: {"updated_at": ...}} 形态
                        val = val.get("updated_at") or ""
                    cp[kind][str(key)] = val or ""
        return cp

    def _save_checkpoint(self, cp: dict) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"watermark": cp.get("watermark"),
                   "issues": cp.get("issues", {}),
                   "prs": cp.get("prs", {})}
        self.checkpoint_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------------- 拉取：判定 / 落盘 ----------------

    def _raw_path(self, kind: str, number: int) -> Path:
        return self.raw_dir / kind / f"{number}.json"

    def _is_known(self, cp: dict, kind: str, number: int,
                  remote_updated: Optional[str]) -> bool:
        """已拉条目是否可跳过：raw 存在且 checkpoint 记录存在，且远端 updated_at 未变新。

        - 远端 updated_at 与记录相同（或更旧）→ 跳过；
        - 远端 updated_at 更新 → 重拉覆盖 raw/评论/links；
        - raw 缺失（被删/未落盘）→ 重拉；
        - 记录缺失 → 视为新条目。
        """
        sn = str(number)
        if sn not in cp.get(kind, {}):
            return False
        if not self._raw_path(kind, number).exists():
            return False
        recorded = cp[kind].get(sn) or ""
        if not remote_updated:
            return True
        if not recorded:
            return False  # 远端有更新时间而记录为空：重拉补记
        return _cmp_ts(remote_updated, recorded) <= 0

    def _raw_updated_at(self, kind: str, number: int) -> Optional[str]:
        p = self._raw_path(kind, number)
        if not p.exists():
            return None
        data = _load_json(p, None)
        if isinstance(data, dict):
            return data.get("updated_at") or ""
        return None

    def _number_known(self, cp: dict, kind: str, number: int) -> bool:
        """pull_missing 跳过基准：raw 或 checkpoint 已有该编号（同 kind 命名空间）。"""
        return (str(number) in cp.get(kind, {})
                or self._raw_path(kind, number).exists())

    def _number_known_anywhere(self, cp: dict, number: int) -> bool:
        """pull_numbers 跳过基准：issues/prs 任一 raw 或 checkpoint 已有该编号。"""
        sn = str(number)
        return (sn in cp.get("issues", {}) or sn in cp.get("prs", {})
                or self._raw_path("issues", number).exists()
                or self._raw_path("prs", number).exists())

    def _backfill_cp(self, cp: dict, number: int, kind: Optional[str] = None) -> None:
        """raw 已有但 checkpoint 缺记录时，回填 raw 的 updated_at（避免下次重复拉取）。"""
        kinds = (kind,) if kind else ("issues", "prs")
        for k in kinds:
            sn = str(number)
            if sn in cp.get(k, {}):
                continue
            updated = self._raw_updated_at(k, number)
            if updated is not None:
                cp[k][sn] = updated

    def _save_raw(self, kind: str, number: int, data: Any) -> None:
        d = self.raw_dir / kind
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{number}.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _get_comments(self, number: int, is_pr: bool) -> list[dict]:
        """评论（分页）：issue → /issues/{n}/comments；PR → /pulls/{n}/comments。
        404 记空（不阻断）；其他错误照常抛出。"""
        url = (f"{self.base}/repos/{self.repo}/"
               f"{'pulls' if is_pr else 'issues'}/{number}/comments")
        comments: list[dict] = []
        try:
            for _page, batch in self._list_pages(url, {}, f"#{number} 评论"):
                comments.extend(x for x in batch if isinstance(x, dict))
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                print(f"[gitcode:{self.id}] #{number} 评论 404，记空", flush=True)
                return []
            raise
        return comments

    def _link_summary(self, obj: dict, is_pr: bool) -> Optional[dict]:
        """关联条目 → 摘要（crossrefs/fixes/fixed_by 的构造单元）。"""
        if not isinstance(obj, dict):
            return None
        try:
            number = int(obj.get("number") or obj.get("id") or 0)
        except (TypeError, ValueError):
            number = 0
        if not number:
            return None
        return {
            "number": number,
            "title": obj.get("title") or "",
            "state": _normalize_state(obj, is_pr),
            "is_pr": bool(is_pr),
            "repo": _repo_from_obj(obj) or self.repo,
            "html_url": obj.get("html_url") or "",
            "user": _user_login(obj),
            "created_at": obj.get("created_at"),
            "updated_at": obj.get("updated_at"),
        }

    def _get_links(self, number: int, is_pr: bool) -> dict:
        """issue↔PR 关联摘要：{"prs": [...], "issues": [...]}。

        issue → GET /issues/{n}/pull_requests（prs）；PR → GET /pulls/{n}/issues（issues）。
        失败/404 忽略并记空；传输不可达（GitcodeUnreachable）仍上抛——避免把网络故障
        当成"没有关联"静默写空。
        """
        links: dict[str, list] = {"prs": [], "issues": []}
        if not self.fetch_associations:
            return links
        if is_pr:
            url = f"{self.base}/repos/{self.repo}/pulls/{number}/issues"
            key = "issues"
        else:
            url = f"{self.base}/repos/{self.repo}/issues/{number}/pull_requests"
            key = "prs"
        try:
            r = self._get(url)
            data = parse_json(r, f"#{number} 关联响应")
        except GitcodeUnreachable:
            raise
        except (requests.HTTPError, RuntimeError) as e:
            print(f"[gitcode:{self.id}] #{number} 关联拉取失败（记空）：{str(e)[:160]}",
                  flush=True)
            return links
        for obj in _link_items(data):
            summary = self._link_summary(obj, is_pr=(key == "prs"))
            if summary:
                links[key].append(summary)
        return links

    def _fetch_item(self, cp: dict, kind: str, item: dict, is_pr: bool) -> str:
        """落盘单个条目（raw + 评论 + links）并登记 checkpoint。返回 new | refresh。"""
        number = int(item["number"])
        sn = str(number)
        action = "refresh" if sn in cp.get(kind, {}) else "new"
        comments = self._get_comments(number, is_pr) if self.fetch_comments else []
        links = self._get_links(number, is_pr) if self.fetch_associations \
            else {"prs": [], "issues": []}
        self._save_raw(kind, number, item)
        # 评论/links 始终落盘（关闭采集时记空）：覆盖旧文件，保证 raw 与当前配置一致
        self._save_raw("comments", number, comments)
        self._save_raw("links", number, links)
        cp[kind][sn] = item.get("updated_at") or ""
        return action

    # ---------------- 走查：全量 / 增量窗口 / 补缺失 ----------------

    def _walk_full(self, cp: dict, kind: str, budget: Optional[dict]) -> tuple[dict, bool]:
        """全量枚举（created desc，稳定分页）：干净走完返回 complete=True。"""
        is_pr = kind == "prs"
        what = "PR 列表" if is_pr else "issue 列表"
        params = {"state": self.issue_state, "sort": "created", "direction": "desc"}
        new = refresh = skip = 0
        max_updated: Optional[str] = None
        complete = True
        for page, batch in self._list_pages(self._endpoint(kind), params, what):
            for item in batch:
                try:
                    number = int(item["number"])
                except (KeyError, TypeError, ValueError):
                    print(f"[gitcode:{self.id}] {what} 条目缺 number，跳过：{str(item)[:120]}")
                    continue
                updated = item.get("updated_at") or ""
                max_updated = _max_ts(max_updated, updated)
                if self._is_known(cp, kind, number, updated):
                    skip += 1
                    continue
                if budget is not None and budget["remaining"] <= 0:
                    complete = False
                    break
                action = self._fetch_item(cp, kind, item, is_pr)
                new += action == "new"
                refresh += action == "refresh"
                if budget is not None:
                    budget["remaining"] -= 1
            self._save_checkpoint(cp)
            print(f"[gitcode:{self.id}] {kind} 全量第 {page} 页完成 | 本轮 新增 {new} / "
                  f"重拉 {refresh} / 跳过 {skip} | 水位线候选 {max_updated or '-'}",
                  flush=True)
            if not complete:
                break
        return {"new": new, "refresh": refresh, "skip": skip,
                "max_updated": max_updated}, complete

    def _walk_window(self, cp: dict, kind: str, since: str,
                     budget: Optional[dict]) -> tuple[dict, bool]:
        """时间窗增量（updated desc）：遇到 updated_at < since 即停；水位线候选=窗口内最大。"""
        is_pr = kind == "prs"
        what = "PR 增量窗口" if is_pr else "issue 增量窗口"
        params = {"state": self.issue_state, "sort": "updated",
                  "direction": "desc", "since": since}
        new = refresh = skip = 0
        max_updated: Optional[str] = None
        complete = True
        boundary = False
        for page, batch in self._list_pages(self._endpoint(kind), params, what):
            for item in batch:
                try:
                    number = int(item["number"])
                except (KeyError, TypeError, ValueError):
                    print(f"[gitcode:{self.id}] {what} 条目缺 number，跳过：{str(item)[:120]}")
                    continue
                updated = item.get("updated_at") or ""
                if updated and _cmp_ts(updated, since) < 0:
                    boundary = True  # updated desc：更靠后的条目都在窗外
                    break
                max_updated = _max_ts(max_updated, updated)
                if self._is_known(cp, kind, number, updated):
                    skip += 1
                    continue
                if budget is not None and budget["remaining"] <= 0:
                    complete = False
                    break
                action = self._fetch_item(cp, kind, item, is_pr)
                new += action == "new"
                refresh += action == "refresh"
                if budget is not None:
                    budget["remaining"] -= 1
            self._save_checkpoint(cp)
            print(f"[gitcode:{self.id}] {kind} 增量第 {page} 页完成 | 本轮 新增 {new} / "
                  f"重拉 {refresh} / 跳过 {skip} | 水位线候选 {max_updated or '-'}",
                  flush=True)
            if boundary or not complete:
                break
        if boundary:
            print(f"[gitcode:{self.id}] {kind} 已越过窗口下界（updated_at < since={since}），"
                  f"窗口走完", flush=True)
        return {"new": new, "refresh": refresh, "skip": skip,
                "max_updated": max_updated}, complete

    def _walk_missing(self, cp: dict, kind: str,
                      budget: Optional[dict]) -> tuple[int, bool]:
        """从头枚举，只拉 raw/checkpoint 缺失的编号（含评论/links）；不碰水位线。"""
        is_pr = kind == "prs"
        what = "PR 补缺失" if is_pr else "issue 补缺失"
        params = {"state": self.issue_state, "sort": "created", "direction": "desc"}
        pulled = 0
        complete = True
        for page, batch in self._list_pages(self._endpoint(kind), params, what):
            for item in batch:
                try:
                    number = int(item["number"])
                except (KeyError, TypeError, ValueError):
                    print(f"[gitcode:{self.id}] {what} 条目缺 number，跳过：{str(item)[:120]}")
                    continue
                if self._number_known(cp, kind, number):
                    self._backfill_cp(cp, number, kind=kind)
                    continue
                if budget is not None and budget["remaining"] <= 0:
                    complete = False
                    break
                self._fetch_item(cp, kind, item, is_pr)
                if budget is not None:
                    budget["remaining"] -= 1
                pulled += 1
            self._save_checkpoint(cp)
            print(f"[gitcode:{self.id}] {kind} 补缺失第 {page} 页完成 | 本轮补拉 {pulled}",
                  flush=True)
            if not complete:
                break
        return pulled, complete

    # ---------------- 拉取入口 ----------------

    def _effective_limit(self, limit: Optional[int]) -> Optional[int]:
        lim = limit if limit is not None else self.max_issues
        try:
            lim = int(lim or 0)
        except (TypeError, ValueError):
            lim = 0
        return lim if lim > 0 else None

    def pull(self, limit: Optional[int] = None, since: Optional[str] = None,
             missing: bool = False, numbers: Optional[list[int]] = None,
             force_numbers: bool = False) -> int:
        """唯一拉取入口：水位线存在或显式 since → 增量窗口；缺失 → 全量枚举。

        - limit：本次条数上限（0/None = 用 max_issues；max_issues=0 = 不限）。
        - since：显式覆盖窗口起点（水位线修复/历史补采）。
        - missing=True（pull_missing）：从头枚举、只拉缺失、不推进水位线。
        - numbers（pull_numbers）：定向补拉（force_numbers=True 强制重拉）。
        返回本次新增 + 重拉条数。
        """
        if numbers is not None:
            return self._pull_numbers(list(numbers), force=force_numbers,
                                      limit=self._effective_limit(limit))
        if missing:
            return self._pull_missing(limit=self._effective_limit(limit))

        lim = self._effective_limit(limit)
        budget: Optional[dict] = {"remaining": lim} if lim else None
        if not self.has_token:
            token_env = self.source.get("token_env") or "GITCODE_TOKEN"
            print(f"[gitcode:{self.id}] 未配置 token（source.token 或环境变量 {token_env}）；"
                  f"匿名访问共享限流极易 429", flush=True)
        cp = self._load_checkpoint()
        window = since or cp.get("watermark") or None
        kinds = ("issues", "prs") if self.include_prs else ("issues",)
        totals = {"new": 0, "refresh": 0, "skip": 0}
        max_updated: Optional[str] = None
        clean = True
        for kind in kinds:
            if budget is not None and budget["remaining"] <= 0:
                # 预算耗尽且还有未走查类别：不能判定干净走完（不推进水位线）
                clean = False
                break
            if window:
                print(f"[gitcode:{self.id}] {kind} 增量拉取（窗口 since={window}，"
                      f"updated desc，越过下界即停）", flush=True)
                stats, ok = self._walk_window(cp, kind, window, budget)
            else:
                print(f"[gitcode:{self.id}] {kind} 全量枚举（created desc）", flush=True)
                stats, ok = self._walk_full(cp, kind, budget)
            totals["new"] += stats["new"]
            totals["refresh"] += stats["refresh"]
            totals["skip"] += stats["skip"]
            max_updated = _max_ts(max_updated, stats.get("max_updated"))
            clean = clean and ok
            if not ok:
                break
        if clean and max_updated:
            prev = cp.get("watermark")
            if not prev or _cmp_ts(max_updated, prev) > 0:
                cp["watermark"] = max_updated
                print(f"[gitcode:{self.id}] 水位线推进到 {max_updated}", flush=True)
            else:
                print(f"[gitcode:{self.id}] 水位线保持 {prev}"
                      f"（本轮最大 updated_at {max_updated} 未更新）", flush=True)
        else:
            print(f"[gitcode:{self.id}] 本轮未干净走完，水位线不推进"
                  f"（保持 {cp.get('watermark') or '未建立'}）", flush=True)
        self._save_checkpoint(cp)
        print(f"[gitcode:{self.id}] 完成：本轮新增 {totals['new']} / 重拉 {totals['refresh']} / "
              f"跳过 {totals['skip']}，已收集 issues {len(cp['issues'])} / "
              f"prs {len(cp['prs'])}", flush=True)
        return totals["new"] + totals["refresh"]

    def pull_missing(self, limit: Optional[int] = None) -> int:
        """补缺失：从头枚举、跳过 raw/checkpoint 已有编号、只拉缺失（含评论/links）。

        不依赖也不推进水位线（水位线只由常规 pull 干净走完后推进）。
        """
        return self._pull_missing(limit=self._effective_limit(limit))

    def _pull_missing(self, limit: Optional[int] = None) -> int:
        budget: Optional[dict] = {"remaining": limit} if limit else None
        cp = self._load_checkpoint()
        kinds = ("issues", "prs") if self.include_prs else ("issues",)
        total = 0
        complete = True
        for kind in kinds:
            if budget is not None and budget["remaining"] <= 0:
                complete = False
                break
            print(f"[gitcode:{self.id}] {kind} 补缺失（跳过 raw/checkpoint 已有编号）",
                  flush=True)
            pulled, ok = self._walk_missing(cp, kind, budget)
            total += pulled
            complete = complete and ok
            if not ok:
                break
        self._save_checkpoint(cp)
        print(f"[gitcode:{self.id}] pull_missing 完成：补拉 {total} 条"
              f"{'' if complete else '（受 limit 截断）'}；水位线不推进", flush=True)
        return total

    def pull_numbers(self, numbers: list[int], force: bool = False,
                     limit: Optional[int] = None) -> int:
        """定向补拉指定编号：先试 /pulls/{n}，404 再 /issues/{n}。"""
        return self._pull_numbers(list(numbers), force=force,
                                  limit=self._effective_limit(limit))

    def _pull_numbers(self, numbers: list[int], force: bool = False,
                      limit: Optional[int] = None) -> int:
        cp = self._load_checkpoint()
        pulled = 0
        for raw_n in numbers:
            if limit and pulled >= limit:
                break
            try:
                n = int(raw_n)
            except (TypeError, ValueError):
                continue
            if not force and self._number_known_anywhere(cp, n):
                self._backfill_cp(cp, n)
                print(f"[gitcode:{self.id}] #{n} raw/checkpoint 已有，跳过"
                      f"（如需强制重拉请传 force）", flush=True)
                continue
            is_pr = True
            item: Any = None
            try:
                r = self._get(f"{self.base}/repos/{self.repo}/pulls/{n}")
                item = parse_json(r, f"#{n} pulls 响应")
            except requests.HTTPError as e:
                if e.response is None or e.response.status_code != 404:
                    raise
                try:
                    r = self._get(f"{self.base}/repos/{self.repo}/issues/{n}")
                    item = parse_json(r, f"#{n} issues 响应")
                    is_pr = False
                except requests.HTTPError as e2:
                    if e2.response is not None and e2.response.status_code == 404:
                        print(f"[gitcode:{self.id}] #{n} 不存在（pulls/issues 均 404），跳过",
                              flush=True)
                        continue
                    raise
            if not isinstance(item, dict):
                print(f"[gitcode:{self.id}] #{n} 响应不是对象，跳过", flush=True)
                continue
            item = dict(item)
            item.setdefault("number", n)
            if item.get("number") is None:
                item["number"] = n
            self._fetch_item(cp, "prs" if is_pr else "issues", item, is_pr)
            self._save_checkpoint(cp)
            pulled += 1
            print(f"[gitcode:{self.id}] #{n} 补拉完成（{'pr' if is_pr else 'issue'}）"
                  f"{'（强制重拉）' if force else ''}", flush=True)
        self._save_checkpoint(cp)
        return pulled

    # ---------------- 规范化 ----------------

    def _label_versions(self, labels: list[str]) -> dict[str, str]:
        """从标签抽版本：标签带组件名 → 按该组件；无组件名 → 用 source.component 模式。"""
        out: dict[str, str] = {}
        for label in labels:
            comps = extract_component_versions(label)
            if comps:
                for comp, ver in comps.items():
                    if ver:
                        out.setdefault(comp, ver)
                continue
            pat = _LABEL_VERSION_PATTERNS.get(self.component)
            if pat is None:
                continue
            m = pat.search(label)
            if m:
                out.setdefault(self.component, m.group(1))
        return out

    def _version_from_labels(self, labels: list[str]) -> Optional[str]:
        """从标签提取**本组件**版本（弱信号；主组件版本进 version_span.min）。"""
        return self._label_versions(labels).get(self.component)

    def _link_pairs(self, items: Any) -> list[tuple[str, int]]:
        out: set[tuple[str, int]] = set()
        for s in items or []:
            if not isinstance(s, dict):
                continue
            try:
                n = int(s.get("number") or 0)
            except (TypeError, ValueError):
                continue
            repo = s.get("repo") or self.repo
            if repo and n:
                out.add((str(repo), n))
        return sorted(out)

    def _crossrefs_from_links(self, links: dict) -> list[dict]:
        """links → crossrefs（[{repo, number, is_pr, title, state}]，去重保序）。"""
        out: list[dict] = []
        seen: set[tuple[str, int, bool]] = set()
        for key, is_pr in (("prs", True), ("issues", False)):
            for s in (links or {}).get(key) or []:
                if not isinstance(s, dict):
                    continue
                try:
                    n = int(s.get("number") or 0)
                except (TypeError, ValueError):
                    n = 0
                if not n:
                    continue
                repo = s.get("repo") or self.repo
                k = (str(repo), n, bool(is_pr))
                if k in seen:
                    continue
                seen.add(k)
                out.append({"repo": str(repo), "number": n, "is_pr": bool(is_pr),
                            "title": s.get("title") or "",
                            "state": s.get("state") or ""})
        return out

    @staticmethod
    def _kind_from_title(title: str) -> str:
        """按标题前缀判断 issue 类型（与 github_pull 一致：bug/fix 权威，反馈类降权）。"""
        t = (title or "").strip().lower()
        for prefix, kind in (
            ("[bug]", "bug"),
            ("[fix]", "fix"),
            ("[doc]", "doc"),
            ("[feature]", "feature"),
            ("[rfc]", "rfc"),
        ):
            if t.startswith(prefix):
                return kind
        return "other"

    def _to_doc(self, item: dict, comments: list[dict],
                links: Optional[dict] = None, is_pr: Optional[bool] = None) -> KbDocument:
        """原始 item + 评论 + 关联 → 统一 KbDocument（canonical 可再生）。"""
        if is_pr is None:
            is_pr = _looks_like_pr(item)
        comments = [c for c in (comments or []) if isinstance(c, dict)]
        links = links if isinstance(links, dict) else {}
        number = int(item.get("number"))
        title = item.get("title") or ""
        labels = _label_names(item.get("labels"))
        raw_body = item.get("body") or ""
        state = str(item.get("state") or "").lower()

        # 环境转储段剥离（复用 github_pull 的语义正文/环境段切分）
        semantic_body, env_section = _split_environment(raw_body)
        body = semantic_body
        if comments:
            parts = [
                f"### {_user_login(c)} ({c.get('created_at') or ''}):\n"
                f"{c.get('body') or ''}"
                for c in comments
            ]
            body = body + "\n\n---\n\n" + "\n\n".join(parts)

        # 版本：labels 按组件优先；否则正文中本组件版本；其余组件进 component_versions
        label_versions = self._label_versions(labels)
        comp_versions = extract_component_versions(raw_body)
        span_min = label_versions.get(self.component) or comp_versions.get(self.component)
        component_versions = {k: v for k, v in comp_versions.items()
                              if k != self.component}
        for comp, ver in label_versions.items():
            if comp != self.component and ver:
                component_versions[comp] = ver

        kind = self._kind_from_title(title)
        crossrefs = self._crossrefs_from_links(links)
        merged = _is_merged(item) if is_pr else False
        merged_at = item.get("merged_at") if is_pr else None

        extra: dict[str, Any] = {
            "comment_count": len(comments),
            # 保持图/旧代码通用字段名（graph 读 github_number / gitcode_number）
            "github_number": number,
            "gitcode_number": number,
            "repo": self.repo,
            "repo_id": self.id,
            "kind": kind,
            "merged": merged,
            "merged_at": merged_at,
        }

        if is_pr:
            source_type = "gitcode_pr"
            status = "merged" if merged else ("closed" if state == "closed" else "open")
            resolved_at = item.get("merged_at") or item.get("closed_at")
            fixes = self._link_pairs(links.get("issues"))
            if fixes:
                extra["fixes"] = [[repo, n] for repo, n in fixes]
        else:
            source_type = "gitcode_issue"
            status = "closed" if state in ("closed", "merged") else "open"
            resolved_at = item.get("closed_at")
            fixed_by = self._link_pairs(links.get("prs"))
            if fixed_by:
                extra["fixed_by"] = [[repo, n] for repo, n in fixed_by]

        if env_section:
            extra["environment"] = env_section
        if component_versions:
            extra["component_versions"] = component_versions
        if crossrefs:
            extra["crossrefs"] = crossrefs

        doc_kind = "pr" if is_pr else "issue"
        return KbDocument(
            source_type=source_type,
            source_id=f"gitcode:{self.repo_slug}:{doc_kind}:{number}",
            url=item.get("html_url") or (
                f"https://gitcode.com/{self.repo}/"
                f"{'pull' if is_pr else 'issues'}/{number}"),
            title=title,
            body=body,
            created_at=item.get("created_at"),
            updated_at=item.get("updated_at"),
            resolved_at=resolved_at,
            status=status,
            labels=labels,
            version_span=VersionSpan(min=span_min),
            component=self.component,
            component_versions=component_versions,
            extra=extra,
        )


def recanonicalize(source: SourceCfg, project_root: Path = PROJECT_ROOT,
                   app_cfg: Optional["AppConfig"] = None) -> list[KbDocument]:
    """从 raw（issues/ prs/ comments/ links/）再生 canonical；确定性排序（issue 在前、按编号升序）。

    代码升级（版本提取、links 解析等）后无需重新调用 GitCode API：raw 是事实源。
    """
    puller = GitcodePuller(source, project_root, app_cfg=app_cfg)
    raw = puller.raw_dir
    docs: list[KbDocument] = []
    for kind, is_pr in (("issues", False), ("prs", True)):
        d = raw / kind
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json"), key=_raw_sort_key):
            item = _load_json(p, None)
            if not isinstance(item, dict):
                print(f"[warn] [gitcode:{source.id}] raw {p.name} 非对象，跳过")
                continue
            number = item.get("number")
            if number is None:
                try:
                    number = int(p.stem)
                except ValueError:
                    continue
                item["number"] = number
            number = int(number)
            comments = _load_json(raw / "comments" / f"{number}.json", [])
            if not isinstance(comments, list):
                comments = []
            links = _load_json(raw / "links" / f"{number}.json",
                               {"prs": [], "issues": []})
            if not isinstance(links, dict):
                links = {"prs": [], "issues": []}
            docs.append(puller._to_doc(item, comments, links, is_pr=is_pr))
    print(f"[gitcode:{source.id}] recanonicalize 完成：{len(docs)} 条")
    return docs
