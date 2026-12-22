"""GitHub 数据采集（REST + GraphQL）：全量历史数据拉取。数据源之一（type=github）。

设计（三段分离，支持全量/增量/断点续传）：
  拉取阶段只把原始 JSON 落盘（issues/{n}.json、prs/{n}.json、comments/{n}.json）+ checkpoint，
  不产生任何派生数据；canonical 由 recanonicalize() 从原始数据可再生（统一单文件），
  入库由 ingest 按内容哈希增量跳过 —— 换代码/换提取逻辑/补拉评论都不需要重拉 GitHub。

  状态同步：原始 JSON 与 checkpoint 均记录 updatedAt（updated_at）。增量拉取时，
  已拉条目若远端 updatedAt 更新（含 open→closed / 重新打开 / 正文评论变化）会**重拉覆盖**
  raw 与评论，canonical/入库随 meta_hash 刷新（状态变化不重嵌，只刷新元数据）。

- 同时拉 issue 与 PR（issues 接口含 PR，按 pull_request 字段分流）；
- issue_state 支持 open/closed/all（all = 历史全量）；max_issues=0 表示全量；
- source_id 带 repo 命名空间（如 github:vllm-project-vllm:issue:123），多仓库不冲突；
- checkpoint 记录已拉编号 + 评论是否已拉 + 最后页 + 当时的查询参数，
  查询参数（state/sort/direction）变化时自动重置分页起点，避免新旧排序错位漏拉；
- 真实业务环境：VLLM_KB_INSECURE=1（或来源 insecure: true）跳过 SSL 校验，
  api_base / VLLM_KB_GITHUB_BASE 换镜像（REST 与 GraphQL 端点均跟随）。
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import requests

from .components import default_component_for_repo, extract_component_versions
from .config import PROJECT_ROOT, SourceCfg
from .models import KbDocument, VersionSpan
from .net import github_api_base, get_session, insecure_from_env, parse_json

if TYPE_CHECKING:
    from .config import AppConfig


class GithubUnreachable(RuntimeError):
    """GitHub **不可达**（连接/超时/TLS 层耗尽重试）。

    与"服务端明确报错"（4xx/GraphQL errors）区分开：这类失败是**环境/链路**问题，
    数据源本身没坏，调用方（pipeline）可以降级继续（本轮不更新该来源），
    而不是把整个构建判为失败。
    """


_LABEL_VERSION_RE = re.compile(r"v?(0\.\d+(?:\.\d+)?)")  # vLLM/vllm-ascend 均为 0.x.y 系，排除 3.5/26.1.0 等噪音
_BODY_VERSION_RE = re.compile(r"(?i)vllm\s+version[^0-9]*(\d+\.\d+(?:\.\d+)?)")
# 宽松回退要求完整 semver（x.y.z）：避免把 "vllm 0.1"、"vLLM 0.23" 这类残缺/噪音版本当真
_BODY_VERSION_LOOSE_RE = re.compile(r"(?i)\bvllm[\s:=_\-]*v?(\d+\.\d+\.\d+)")

# 环境转储段标记：issue 模板把环境信息放在这里，对语义检索是噪音，剥离到 extra
_ENV_MARKERS = [
    "### your current environment",
    "## your current environment",
    "<summary>environment</summary>",
]


def _split_environment(body: str) -> tuple[str, str]:
    """把 'Your current environment' 环境转储段从正文剥离（pip list/GPU/网卡等噪音），
    放入 extra['environment']（截断）备用。返回 (语义正文, 环境段)。"""
    lowered = body.lower()
    idx = -1
    for marker in _ENV_MARKERS:
        i = lowered.find(marker)
        if i != -1 and (idx == -1 or i < idx):
            idx = i
    if idx == -1:
        return body.strip(), ""
    return body[:idx].strip(), body[idx:].strip()[:4000]


class GithubPuller:
    # endCursor 重复（活跃仓库分页窗口滑动，GitHub GraphQL 已知行为）时的恢复参数：
    # 重试同一游标 STALL_RETRIES 次、间隔 STALL_RETRY_SECONDS；仍重复则跳过该 kind（不中断）。
    STALL_RETRIES = 2
    STALL_RETRY_SECONDS = 1.0

    def __init__(self, source: SourceCfg, project_root: Path = PROJECT_ROOT,
                 app_cfg: Optional["AppConfig"] = None):
        self.source = source
        self.id = source.id
        self.repo = source.get("repo", "vllm-project/vllm")
        self.repo_slug = self.repo.replace("/", "-")  # source_id 命名空间
        # 主组件：来源显式指定优先，否则按仓库推断（vllm / vllm-ascend / ...）
        self.component = source.get("component", "") or default_component_for_repo(self.repo)
        # 真实业务环境（SSL 被禁/自签证书）：VLLM_KB_INSECURE=1 或来源配置 insecure: true。
        # 与 build_companion_matrix / build_release_calendar 等共用 net 统一入口。
        self.insecure = insecure_from_env() or bool(source.get("insecure", False))
        self.api_base = github_api_base(source.get("api_base") or None)
        self.per_page = source.get("per_page", 100)
        self.max_issues = source.get("max_issues", 0)  # 0 = 全量
        self.issue_state = source.get("issue_state", "all")
        self.include_prs = source.get("include_prs", True)
        self.sort = source.get("sort", "created")
        self.direction = source.get("direction", "desc")
        self.fetch_comments = source.get("fetch_comments", True)
        self.fetch_timeline = bool(source.get("fetch_timeline", True))
        self.request_timeout_seconds = source.get("request_timeout_seconds", 30)
        self.max_retries = source.get("max_retries", 3)
        self.retry_backoff_seconds = source.get("retry_backoff_seconds", 5)
        # 传输类错误（连接/超时/TLS 隧道被掐）**独立预算**：与"服务端返回 5xx/限流"不是一回事。
        # 外网/代理环境下 SSLEOFError 这类瞬时故障可能持续几分钟，3 次重试扛不住；
        # 而限流等待本身要花很久，两者混在一个预算里会互相挤占（限流等完就没额度重试传输错误了）。
        self.transport_retries = source.get("transport_retries", 6)
        self.transport_backoff_max_seconds = source.get("transport_backoff_max_seconds", 60)
        # GraphQL 单页大小：100 条 × 每节点 100 条评论 = 单页可达数十 MB，弱网/代理下
        # 每次大传输都是一个"隧道被掐"窗口。调小 → 传输变小、重试代价变低（游标与页大小无关，
        # 中途改这个值不会让 checkpoint 失效）。
        self.page_size = max(1, min(100, int(source.get("graphql_page_size", 100))))
        self.comments_page_size = max(1, min(100, int(source.get("comments_page_size", 100))))
        # 增量窗口传输（rest 默认：issues+PRs 服务端过滤、候选枚举轻量、只有新增/重拉
        # 条目才逐条完整获取；graphql：内联评论大页——大窗口补采可切它减少 REST 配额消耗）：
        self.incremental_transport = str(
            source.get("incremental_transport", "rest") or "rest").lower()
        if self.incremental_transport not in ("rest", "graphql"):
            print(f"[github:{self.id}] incremental_transport={self.incremental_transport!r} "
                  f"非法（rest|graphql），按 rest 处理")
            self.incremental_transport = "rest"
        # raw/checkpoint 路径：提供 app_cfg 时经 AppConfig.resolve 解析（支持
        # VLLM_KB_DATA_ROOT 数据根重定向，与文件型来源的 resolve 语义一致）；
        # 未提供时保持 project_root 直拼的旧形态（tests/直连调用方零改动）。
        self.app_cfg = app_cfg
        if app_cfg is not None:
            self.raw_dir = app_cfg.resolve(source.get("raw_dir", f"data/raw/{source.id}"))
            self.checkpoint_path = app_cfg.resolve(
                source.get("checkpoint_file", f"data/checkpoints/{source.id}.json"))
        else:
            self.raw_dir = project_root / source.get("raw_dir", f"data/raw/{source.id}")
            self.checkpoint_path = project_root / source.get(
                "checkpoint_file", f"data/checkpoints/{source.id}.json"
            )

        self.session = get_session(self.insecure)
        self.session.headers.update(
            {"Accept": "application/vnd.github+json", "User-Agent": "vllm-kb/0.1"}
        )
        token = source.get("token", "") or os.environ.get(
            source.get("token_env", "GITHUB_TOKEN"), ""
        )
        if token:
            self.session.headers.update({"Authorization": f"Bearer {token}"})
        self.base = self.api_base.rstrip("/")
        # GraphQL 端点跟随 api_base（GitHub Enterprise / 业务侧镜像同样走 GraphQL）
        self.graphql_url = f"{self.base}/graphql"

    # ---------------- HTTP 与限流 ----------------

    @staticmethod
    def _root_cause(e: BaseException) -> BaseException:
        """追到最内层根因异常。

        requests/urllib3 的包装方式随版本而异：有时用 `raise ... from`（`__cause__`），
        有时 `SSLError(urllib3_err, request=...)` 把根因塞进 `args[0]`，有时只留 `__context__`。
        三种都试，带环路保护——只打外层 `SSLError` 会把 `SSLEOFError` 这个关键信息丢掉。
        """
        seen: set[int] = set()
        cur: BaseException = e
        while id(cur) not in seen:
            seen.add(id(cur))
            nxt: BaseException | None = None
            for cand in (getattr(cur, "__cause__", None),):
                if isinstance(cand, BaseException):
                    nxt = cand
                    break
            if nxt is None and cur.args and isinstance(cur.args[0], BaseException):
                nxt = cur.args[0]
            if nxt is None:
                ctx = getattr(cur, "__context__", None)
                nxt = ctx if isinstance(ctx, BaseException) else None
            if nxt is None:
                break
            cur = nxt
        return cur

    @classmethod
    def _err_label(cls, e: Exception) -> str:
        """传输类异常的短标签（日志用）：外层类型/根因类型。"""
        root = cls._root_cause(e)
        outer, inner = type(e).__name__, type(root).__name__
        return outer if outer == inner else f"{outer}/{inner}"

    def _transport_wait(self, attempt: int) -> float:
        """传输类错误退避：指数增长 + 抖动，上限 transport_backoff_max_seconds。

        抖动（±25%）避免多个来源/多个进程同时重连打同一跳，把瞬时抖动放大成雪崩。
        """
        base = min(self.transport_backoff_max_seconds,
                   self.retry_backoff_seconds * (2 ** attempt))
        return base * random.uniform(0.75, 1.25)

    def _with_transport_retry(self, tag: str, fn):
        """执行 fn()；对**传输类**错误按独立预算重试，耗尽抛 GithubUnreachable。

        传输类 = 连接被拒/超时/TLS 隧道被掐/读 body 中途断流（`RequestException` 及其子类）。
        与服务端"明确响应"的失败（4xx/5xx/限流）**分开**：后者由调用方的状态码分支处理，
        预算也独立——否则限流等待会把传输重试的额度挤掉，反之亦然。

        每次重试前 `session.close()` **丢弃连接池**：隧道被代理/中间设备掐断后，
        池里那条连接可能已损坏，复用同一个池只会把同一个错误再吃一遍。
        （PoolManager 在 close() 后仍可继续发包，只是重建连接池。）
        """
        last_exc: Exception | None = None
        for attempt in range(self.transport_retries + 1):
            try:
                return fn()
            except requests.RequestException as e:
                last_exc = e
                if attempt >= self.transport_retries:
                    break
                wait = self._transport_wait(attempt)
                print(f"[github:{self.id}] {tag} 网络异常（{self._err_label(e)}），"
                      f"{wait:.0f}s 后换新连接重试（{attempt + 1}/{self.transport_retries}）："
                      f"{str(e)[:160]}", flush=True)
                self.session.close()
                time.sleep(wait)
        raise GithubUnreachable(
            f"{tag} 网络不可达（已重试 {self.transport_retries} 次，每次均换新连接；"
            f"最后错误 {type(last_exc).__name__}: {str(last_exc)[:200]}）"
        ) from last_exc

    def _get(self, url: str, params: dict | None = None) -> requests.Response:
        note = ""
        for attempt in range(self.max_retries + 1):
            r = self._with_transport_retry(
                "REST",
                lambda: self.session.request("GET", url, params=params,
                                             timeout=self.request_timeout_seconds),
            )

            remaining = r.headers.get("X-RateLimit-Remaining")
            if remaining is not None and int(remaining) < 100:
                print(f"[github:{self.id}] 剩余配额 {remaining}，接近上限，注意限流")

            if r.status_code == 200:
                return r
            if r.status_code in (403, 429):
                if r.status_code == 403 and "rate limit" not in r.text.lower():
                    # 非限流的 403（权限/鉴权）：永久错误，重试无用
                    print(f"[github:{self.id}] REST 403 非限流（权限/鉴权），"
                          f"判定永久错误不重试：{url}", flush=True)
                    r.raise_for_status()
                self._sleep_for_rate_limit(r, tag="REST", attempt=attempt)
                note = f"限流 HTTP {r.status_code}（已等待 {attempt + 1} 次）"
                continue
            if r.status_code >= 500:
                note = f"HTTP {r.status_code}"
                if attempt < self.max_retries:
                    wait = self.retry_backoff_seconds * (attempt + 1)
                    print(f"[github:{self.id}] REST 服务端 {r.status_code}，"
                          f"{wait}s 后重试（{attempt + 1}/{self.max_retries}）：{url}", flush=True)
                    time.sleep(wait)
                continue
            # 其余 4xx（404 等）：永久错误，不重试。
            # **必须原样抛 requests.HTTPError**：调用方按 status_code 分支——
            # `_pull_numbers` 就是用 404 回退 `/pulls/{n}` → `/issues/{n}`，
            # 换成别的异常类型会让这条回退静默失效（测试若 mock 掉 _get 就测不出来）。
            print(f"[github:{self.id}] REST HTTP {r.status_code}（永久错误，不重试）：{url}",
                  flush=True)
            r.raise_for_status()
        raise RuntimeError(
            f"GET 重试失败（已尝试 {self.max_retries + 1} 次）：{url} —— "
            f"最后原因 {note or '未知'}")

    # ---------------- checkpoint ----------------

    def _load_checkpoint(self) -> dict:
        if self.checkpoint_path.exists():
            return json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        return {"issues": {}, "last_page": 0}

    def _save_checkpoint(self, cp: dict) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.write_text(json.dumps(cp, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------------- 采集（GraphQL 游标分页，无 10k 上限） ----------------

    # 分页大小走变量（$first / $commentsFirst）：单页 = N 条 × 每条最多 M 条评论，
    # 100×100 时单页可达数十 MB，弱网/代理下每次大传输都是一个"隧道被掐"窗口。
    # 游标（endCursor）与页大小无关，**中途调小不会让 checkpoint 失效**。
    _ISSUES_QUERY = """
    query($owner: String!, $repo: String!, $states: [IssueState!], $after: String,
          $withComments: Boolean!, $filter: IssueFilters, $order: IssueOrder!,
          $first: Int!, $commentsFirst: Int!) {
      repository(owner: $owner, name: $repo) {
        issues(first: $first, after: $after, states: $states, filterBy: $filter, orderBy: $order) {
          totalCount
          pageInfo { hasNextPage endCursor }
          nodes {
            number title body state createdAt updatedAt closedAt url
            author { login }
            labels(first: 20) { nodes { name } }
            comments(first: $commentsFirst) @include(if: $withComments) {
              pageInfo { hasNextPage }
              nodes { author { login } createdAt body }
            }
          }
        }
      }
    }
    """

    _PRS_QUERY = """
    query($owner: String!, $repo: String!, $states: [PullRequestState!], $after: String,
          $withComments: Boolean!, $order: IssueOrder!,
          $first: Int!, $commentsFirst: Int!) {
      repository(owner: $owner, name: $repo) {
        pullRequests(first: $first, after: $after, states: $states, orderBy: $order) {
          totalCount
          pageInfo { hasNextPage endCursor }
          nodes {
            number title body state createdAt updatedAt closedAt url merged mergedAt
            mergeCommit { oid }
            headRefName
            headRepository { nameWithOwner }
            commits(last: 1) { nodes { commit { oid } } }
            author { login }
            labels(first: 20) { nodes { name } }
            comments(first: $commentsFirst) @include(if: $withComments) {
              pageInfo { hasNextPage }
              nodes { author { login } createdAt body }
            }
          }
        }
      }
    }
    """

    def _graphql_request(self, query: str, variables: dict) -> dict:
        """GraphQL 查询（带重试）。返回 repository 对象。

        注意 GraphQL 限流的两个形态：
        - 主限流超限时 HTTP 状态码**仍是 200**，body 报错且 x-ratelimit-remaining=0
          （必须识别并等到 X-RateLimit-Reset，而不是当普通错误抛异常中止）；
        - 次级限流返回 403/429 + Retry-After，按 header 精确等待。

        重试分三类，互不挤占预算：
        - **传输类**（连接/超时/TLS 隧道被掐/读 body 中途断流）→ `_with_transport_retry`
          独立预算，换新连接重试，耗尽抛 `GithubUnreachable`（可降级、稍后重试）；
        - **限流 / 5xx / 200 但非 JSON** → 本循环按 `max_retries` 重试；
        - **4xx 永久错误**（token 失效/权限/查询错误）→ 立即失败，不浪费时间重试。

        **读 body 也在传输重试单元内**：大页响应读到一半隧道被掐会抛
        `ChunkedEncodingError`（`RequestException` 子类），此时整页重发是安全的
        （GraphQL 查询只读、不产生副作用）；若放在单元外，这种断流根本不会被重试。
        """
        note = ""
        for attempt in range(self.max_retries + 1):
            def _send() -> tuple[requests.Response, dict | None]:
                r = self.session.request(
                    "POST", self.graphql_url,
                    json={"query": query, "variables": variables},
                    timeout=self.request_timeout_seconds,
                )
                if r.status_code != 200:
                    return r, None          # 状态码交给外层分类
                return r, parse_json(r, "GraphQL 响应")

            try:
                r, data = self._with_transport_retry("GraphQL", _send)
            except GithubUnreachable:
                raise  # 传输预算耗尽：不要再被下面的 RuntimeError 分支吞掉
            except RuntimeError as e:
                # parse_json：200 但 body 非 JSON（网关/代理限流页/空体）
                note = f"200 响应非 JSON: {e}"
                if attempt < self.max_retries:
                    wait = self.retry_backoff_seconds * (attempt + 1)
                    print(f"[github:{self.id}] GraphQL 200 响应非 JSON（第 {attempt + 1}/"
                          f"{self.max_retries + 1} 次），{wait}s 后重试：{e}", flush=True)
                    time.sleep(wait)
                continue

            if data is not None:
                if data.get("errors"):
                    msgs = [e.get("message", "") for e in data["errors"]]
                    joined = " ".join(msgs).lower()
                    if "rate limit" in joined or "rate_limit" in joined:
                        self._sleep_for_rate_limit(r, tag="GraphQL", attempt=attempt)
                        note = f"GraphQL 限流（已等待 {attempt + 1} 次）"
                        continue
                    raise RuntimeError(f"GraphQL 错误: {data['errors']}")
                return data["data"]["repository"]

            if r.status_code in (403, 429):
                self._sleep_for_rate_limit(r, tag="GraphQL", attempt=attempt)
                note = f"限流 HTTP {r.status_code}（已等待 {attempt + 1} 次）"
                continue
            if r.status_code >= 500:
                note = f"HTTP {r.status_code}"
                if attempt < self.max_retries:
                    wait = self.retry_backoff_seconds * (attempt + 1)
                    print(f"[github:{self.id}] GraphQL 服务端 {r.status_code}，"
                          f"{wait}s 后重试（{attempt + 1}/{self.max_retries}）", flush=True)
                    time.sleep(wait)
                continue
            # 其余 4xx：永久错误（token 失效/权限/查询非法），重试无用
            raise RuntimeError(
                f"GraphQL 请求被拒（HTTP {r.status_code}，非限流，重试无用）：{r.text[:200]}")
        raise GithubUnreachable(
            f"GraphQL 重试失败（已尝试 {self.max_retries + 1} 次）：{note or '未知原因'}")

    def _sleep_for_rate_limit(self, r: requests.Response, tag: str, attempt: int = 0) -> None:
        """按限流响应头精确等待：Retry-After > X-RateLimit-Reset > 指数退避。"""
        retry_after = r.headers.get("Retry-After")
        wait: int | None = None
        if retry_after:
            try:
                wait = int(retry_after)
            except ValueError:
                wait = None
        if wait is None:
            reset = r.headers.get("X-RateLimit-Reset")
            if reset:
                try:
                    wait = max(0, int(reset) - int(time.time()) + 1)
                except ValueError:
                    wait = None
        if wait is None:
            wait = self.retry_backoff_seconds * (attempt + 1)
        if wait > 60:
            when = time.strftime("%H:%M:%S", time.localtime(int(time.time()) + wait))
            print(f"[github:{self.id}] {tag} 限流，等待 {wait}s（预计 {when} 恢复）...")
        else:
            print(f"[github:{self.id}] {tag} 限流，等待 {wait}s ...")
        time.sleep(wait)

    @staticmethod
    def _graphql_states(issue_state: str, is_pr: bool) -> list[str]:
        """把 issue_state(open/closed/all) 映射为 GraphQL 枚举。"""
        if is_pr:
            mapping = {
                "open": ["OPEN"],
                "closed": ["CLOSED", "MERGED"],
                "all": ["OPEN", "CLOSED", "MERGED"],
            }
        else:
            mapping = {"open": ["OPEN"], "closed": ["CLOSED"], "all": ["OPEN", "CLOSED"]}
        return mapping.get(issue_state, mapping["all"])

    @staticmethod
    def _item_from_node(node: dict, is_pr: bool) -> dict:
        """GraphQL 节点 -> REST 形状的 item（复用 _to_doc / 落盘格式）。"""
        labels = [
            {"name": l["name"]}
            for l in (node.get("labels") or {}).get("nodes") or []
            if l.get("name")
        ]
        item = {
            "number": node["number"],
            "title": node["title"] or "",
            "body": node["body"] or "",
            "state": "open" if node["state"] == "OPEN" else "closed",
            "created_at": node["createdAt"],
            "updated_at": node.get("updatedAt"),
            "closed_at": node["closedAt"],
            "html_url": node["url"],
            "labels": labels,
            "user": {"login": (node.get("author") or {}).get("login") or "unknown"},
        }
        if is_pr:
            # head 三元组（PR 来自哪个 fork 仓/分支/锁在哪个 commit）：
            # commits(last:1) 即合并时的 head commit（merged 后分支推进也不漂移；
            # headRefOid 会随分支移动，不用）
            head_commits = (node.get("commits") or {}).get("nodes") or []
            head_sha = (head_commits[0].get("commit") or {}).get("oid") if head_commits else None
            item["pull_request"] = {
                "merged": bool(node.get("merged")),
                "merged_at": node.get("mergedAt"),
                "merge_commit_sha": (node.get("mergeCommit") or {}).get("oid"),
                "head_repo": (node.get("headRepository") or {}).get("nameWithOwner"),
                "head_branch": node.get("headRefName"),
                "head_sha": head_sha,
            }
        return item

    @staticmethod
    def _comments_from_node(node: dict) -> list[dict]:
        """GraphQL 评论节点 -> REST 形状评论（与 _get_comments 的输出一致，_to_doc 复用）。"""
        cnode = node.get("comments") or {}
        return [
            {
                "user": {"login": (c.get("author") or {}).get("login") or "unknown"},
                "created_at": c.get("createdAt"),
                "body": c.get("body") or "",
            }
            for c in (cnode.get("nodes") or [])
            if c
        ]

    @staticmethod
    def _needs_refresh(node: dict, rec: dict, since: str | None) -> bool:
        """增量窗口内已拉条目是否重拉：远端 updatedAt 比上次拉取新。

        状态/正文/评论任一变化都会刷新 GitHub 的 updatedAt（open→closed、重新打开、
        编辑正文、新评论等），重拉覆盖 raw 即可让 canonical/入库随之同步。

        旧 checkpoint（升级前无 updated_at 记录）：since 有界窗口内重拉一次补记时间戳
        （条目能进入窗口即说明最近有更新）；无 since（升级后首轮增量全扫）跳过，
        避免把整库误当"已变化"重拉一遍。
        """
        server_updated = node.get("updatedAt") or ""
        fetched_updated = rec.get("updated_at") or ""
        if not fetched_updated:
            return bool(since)
        return bool(server_updated) and server_updated > fetched_updated

    # ---------------- 拉取：单入口 + 三种走查（2026-12 单入口收敛） ----------------
    #
    # 范围判断只依赖一个状态变量：水位线 {kind}_since（= 上次干净走完记录的
    # max updatedAt）。水位线存在 → 时间窗增量（开销与"离上次同步的更新量"成正比）；
    # 缺失 → 全量枚举建立水位线（首建/检查点重建，CREATED_AT 游标断点续传）。
    # 旧 done 旗标退役——它与水位线重复表达"完成"，曾因错位把增量截断在第 1 页
    # （2026-12 事故）；checkpoint 里的历史 done 键读取时忽略、不再写入。
    #
    # 修复动词不走范围判断：missing = raw∪checkpoint 对账审计（补历史漏采）；
    # numbers = REST 定向补拉。两者保留显式入口。

    def _pull_kind(self, cp: dict, g: dict, kind: str, since: str | None,
                   missing: bool, transport: str | None = None) -> tuple[int, int, int]:
        """单类条目的范围分派：missing 审计 > 增量窗口（水位线或 since 显式给出）>
        全量初始化（建立水位线）。

        transport：本次窗口走查的传输覆盖（rest | graphql），None = 用配置值
        （incremental_transport）。REST 走查一条端点同时覆盖 issues 与 PRs——
        transport=rest 时只在 issues 类执行一次（prs 类返回零计数），避免同类
        条目被第二遍重扫。"""
        if missing:
            return self._walk_full_graphql(cp, g, kind, missing=True)
        wm = since or g.get(f"{kind}_since")
        if wm:
            t = (transport or self.incremental_transport or "rest").lower()
            if t not in ("rest", "graphql"):
                print(f"[github:{self.id}] incremental_transport={t!r} 非法（rest|graphql），按 rest 处理")
                t = "rest"
            if t == "rest":
                if kind == "prs":
                    return 0, 0, 0  # 已由 issues 类的 REST 走查一并覆盖
                return self._walk_window_rest(cp, g, wm)
            return self._walk_window_graphql(cp, g, kind, wm)
        return self._walk_full_graphql(cp, g, kind)

    def _graphql_page(self, query: str, variables: dict, g: dict, kind: str):
        """请求一页 GraphQL。endCursor 与上一页重复（活跃仓库分页窗口滑动，GitHub
        已知行为）时自动重试 STALL_RETRIES 次；仍重复返回 None——调用方保留已拉
        数据、**不推进水位线**（本轮窗口未走完，下次原窗口/游标重试）。"""
        data = self._graphql_request(query, variables)
        collection = data["pullRequests" if kind == "prs" else "issues"]
        pinfo = collection["pageInfo"]
        if pinfo.get("endCursor") and pinfo["endCursor"] == g.get(f"{kind}_last_cursor"):
            recovered = False
            for attempt in range(self.STALL_RETRIES):
                print(f"[github:{self.id}] {kind} 游标未前进（endCursor 重复），"
                      f"第 {attempt + 1}/{self.STALL_RETRIES} 次重试同一游标 ...", flush=True)
                time.sleep(self.STALL_RETRY_SECONDS)
                data = self._graphql_request(query, variables)
                collection = data["pullRequests" if kind == "prs" else "issues"]
                pinfo = collection["pageInfo"]
                if not pinfo.get("endCursor") or pinfo["endCursor"] != g.get(f"{kind}_last_cursor"):
                    recovered = True
                    break
            if not recovered:
                print(f"[github:{self.id}] {kind} 游标持续重复（分页窗口滑动未恢复），"
                      f"保留已拉数据并保存 checkpoint；**水位线不推进**（本轮窗口未走完，"
                      f"下次拉取原窗口重试）。若持续卡住，可删除 checkpoint 全量重拉。",
                      flush=True)
                return None
        return collection, pinfo

    def _process_graphql_node(self, cp: dict, kind: str, node: dict,
                              since: str | None, missing: bool,
                              known: set[str] | None) -> str:
        """处理单个 GraphQL 节点：skip/refresh 判定 → 落 raw/评论/timeline → 登记
        checkpoint。返回 "new" | "refresh" | "skip"。

        missing=True（对账审计）：跳过基准 = known（raw∪checkpoint），旧数据无
        timeline raw 时仅补采 timeline；否则 = checkpoint 记录 + _needs_refresh
        （远端 updatedAt 比上次拉取新 → 重拉覆盖）。"""
        number = node["number"]
        sn = str(number)
        rec = cp["issues"].get(sn)
        comments_done = bool(rec and rec.get("comments"))
        if missing:
            if sn in (known or set()) and (not self.fetch_comments or comments_done):
                # timeline 事后补采：开关打开且旧数据无 timeline raw → 仅补 timeline
                if self.fetch_timeline and not (
                        self.raw_dir / "timeline" / f"{number}.json").exists():
                    events = self._get_timeline(number)
                    if events:
                        self._save_raw("timeline", number, events)
                return "skip"
            freshly_pulled = True
        else:
            if rec and (not self.fetch_comments or comments_done):
                if not self._needs_refresh(node, rec, since):
                    return "skip"
                freshly_pulled = False
                comments_done = False  # 重拉：评论一并重取
            else:
                freshly_pulled = True
        item = self._item_from_node(node, kind == "prs")
        comments = (
            self._comments_from_node(node)
            if self.fetch_comments and not comments_done
            else []
        )
        # 评论超过 GraphQL 单次 first:100 上限：REST 兜底补全（极少见的热门帖）
        if comments and (node.get("comments") or {}).get("pageInfo", {}).get("hasNextPage"):
            comments = self._get_comments(number) or comments
        self._save_raw(kind, number, item)
        if comments:
            self._save_raw("comments", number, comments)
        if self.fetch_timeline and (freshly_pulled or not comments_done):
            events = self._get_timeline(number)
            if events:
                self._save_raw("timeline", number, events)
        cp["issues"][sn] = {
            "fetched_at": _now_iso(),
            "comments": comments_done or self.fetch_comments,
            "timeline": self.fetch_timeline,
            "updated_at": node.get("updatedAt"),
        }
        return "new" if freshly_pulled else "refresh"

    def _walk_full_graphql(self, cp: dict, g: dict, kind: str,
                           missing: bool = False) -> tuple[int, int, int]:
        """全量枚举（CREATED_AT desc，游标断点续传）→ 干净走完建立水位线。

        首建/检查点重建路径：马拉松式长跑，靠每页 checkpoint 续传。missing=True
        （对账审计）从头枚举不续传，跳过基准 = raw∪checkpoint∪known。"""
        is_pr = kind == "prs"
        query = self._PRS_QUERY if is_pr else self._ISSUES_QUERY
        states = self._graphql_states(self.issue_state, is_pr)
        owner, repo = self.repo.split("/", 1)
        cursor = None if missing else g.get(f"{kind}_cursor")
        g.pop(f"{kind}_last_cursor", None)
        raw_kind_dir = self.raw_dir / kind
        collected_kind = len(list(raw_kind_dir.glob("*.json"))) if raw_kind_dir.exists() else 0
        known: set[str] | None = None
        if missing:
            known = {p.stem for p in raw_kind_dir.glob("*.json")} | set(cp["issues"])
        max_updated: str | None = g.get(f"{kind}_since")
        new_count = refresh_count = skip_count = 0
        pages = 0
        window_done = False
        while True:
            if self.max_issues and len(cp["issues"]) >= self.max_issues:
                break
            variables = {"owner": owner, "repo": repo, "states": states, "after": cursor,
                         "withComments": self.fetch_comments,
                         "first": self.page_size, "commentsFirst": self.comments_page_size,
                         "order": {"field": "CREATED_AT", "direction": "DESC"}}
            if not is_pr:
                variables["filter"] = None  # 全量枚举不带窗口过滤（键保持，查询变量形状不变）
            page = self._graphql_page(query, variables, g, kind)
            if page is None:
                self._save_checkpoint(cp)
                break
            collection, pinfo = page
            total = collection.get("totalCount") or 0
            nodes = collection["nodes"] or []
            if not nodes:
                window_done = True
                break
            for node in nodes:
                if self.max_issues and len(cp["issues"]) >= self.max_issues:
                    break
                updated = node.get("updatedAt") or node.get("createdAt") or ""
                if updated and (max_updated is None or updated > max_updated):
                    max_updated = updated
                action = self._process_graphql_node(cp, kind, node, None,
                                                    missing, known)
                if action == "new":
                    new_count += 1
                elif action == "refresh":
                    refresh_count += 1
                else:
                    skip_count += 1
                if action != "skip":
                    collected_kind += 1
            pages += 1
            g[f"{kind}_last_cursor"] = pinfo["endCursor"]
            cursor = pinfo["endCursor"]
            g[f"{kind}_cursor"] = cursor
            if not pinfo.get("hasNextPage"):
                window_done = True
            self._save_checkpoint(cp)
            print(f"[github:{self.id}] {kind} 全量枚举第 {pages} 页完成 | "
                  f"本轮 新增 {new_count} / 重拉 {refresh_count} / 跳过 {skip_count} | "
                  f"{kind} 已收 {collected_kind}/{total or collected_kind} | "
                  f"游标 {pinfo['endCursor'][:12]}...", flush=True)
            if window_done:
                break
        if window_done and max_updated:
            prev = g.get(f"{kind}_since")
            if not prev or max_updated > prev:
                g[f"{kind}_since"] = max_updated
        self._save_checkpoint(cp)
        return new_count, refresh_count, skip_count

    def _walk_window_graphql(self, cp: dict, g: dict, kind: str,
                             since: str) -> tuple[int, int, int]:
        """时间窗增量（GraphQL，UPDATED_AT DESC）：窗口 = updatedAt ≥ since，越过
        窗口下界即停；水位线只在干净走完时推进。断点续传：checkpoint 记
        (窗口起点, 游标)，中断后同窗口从游标续拉——续传期间新插入的顶部条目
        下一轮窗口自然覆盖（updatedAt ≥ 现在 > 窗口起点，已拉条目幂等跳过）。"""
        is_pr = kind == "prs"
        query = self._PRS_QUERY if is_pr else self._ISSUES_QUERY
        states = self._graphql_states(self.issue_state, is_pr)
        owner, repo = self.repo.split("/", 1)
        raw_kind_dir = self.raw_dir / kind
        collected_kind = len(list(raw_kind_dir.glob("*.json"))) if raw_kind_dir.exists() else 0
        win = g.get(f"{kind}_window") or {}
        if win.get("since") == since and win.get("cursor"):
            cursor = win["cursor"]
            print(f"[github:{self.id}] {kind} 增量续传（窗口 since={since}，"
                  f"从上次游标继续）", flush=True)
        else:
            cursor = None
            print(f"[github:{self.id}] {kind} 增量拉取（时间窗口 since={since}，"
                  f"UPDATED_AT DESC，越过窗口下界即停止）", flush=True)
        max_updated: str | None = g.get(f"{kind}_since")
        new_count = refresh_count = skip_count = 0
        pages = 0
        window_done = False
        while True:
            if self.max_issues and len(cp["issues"]) >= self.max_issues:
                break
            variables = {"owner": owner, "repo": repo, "states": states, "after": cursor,
                         "withComments": self.fetch_comments,
                         "first": self.page_size, "commentsFirst": self.comments_page_size,
                         "order": {"field": "UPDATED_AT", "direction": "DESC"}}
            if not is_pr:
                variables["filter"] = {"since": since}
            page = self._graphql_page(query, variables, g, kind)
            if page is None:
                self._save_checkpoint(cp)  # 窗口续传态保留（下次同窗口续拉）
                break
            collection, pinfo = page
            total = collection.get("totalCount") or 0
            nodes = collection["nodes"] or []
            if not nodes:
                window_done = True
                break
            for node in nodes:
                if self.max_issues and len(cp["issues"]) >= self.max_issues:
                    break
                updated = node.get("updatedAt") or node.get("createdAt") or ""
                if updated and (max_updated is None or updated > max_updated):
                    max_updated = updated
                action = self._process_graphql_node(cp, kind, node, since, False, None)
                if action == "new":
                    new_count += 1
                elif action == "refresh":
                    refresh_count += 1
                else:
                    skip_count += 1
                if action != "skip":
                    collected_kind += 1
            pages += 1
            g[f"{kind}_last_cursor"] = pinfo["endCursor"]
            cursor = pinfo["endCursor"]
            g[f"{kind}_window"] = {"since": since, "cursor": cursor}
            self._save_checkpoint(cp)
            # filterBy.since 后 totalCount 是窗口内条目数（非全量历史），分开显示
            pct = f"累计 {collected_kind} / 窗口 {total}" if total else f"累计 {collected_kind}"
            print(f"[github:{self.id}] {kind} 增量第 {pages} 页完成 | "
                  f"本轮 新增 {new_count} / 重拉 {refresh_count} / 跳过 {skip_count} | "
                  f"{kind} 已收 {pct} | 游标 {pinfo['endCursor'][:12]}...", flush=True)
            # 终止判定（任一即干净走完）：
            # - hasNextPage=false：窗口翻完（issues 有服务端过滤时即窗口耗尽）；
            # - 窗口下界：本页最小 updatedAt < since → 已越过窗口（UPDATED_AT DESC
            #   排序保证更靠后的条目都在窗外）。PRs 无服务端过滤，走查依赖下界判定。
            if not pinfo.get("hasNextPage"):
                window_done = True
            page_min_updated = min((n.get("updatedAt") or n.get("createdAt") or "")
                                   for n in nodes)
            if page_min_updated and page_min_updated < since:
                window_done = True
                print(f"[github:{self.id}] {kind} 已越过窗口下界"
                      f"（本页最小 updatedAt {page_min_updated} < since {since}）——窗口走完",
                      flush=True)
            if window_done:
                break
        if window_done:
            g.pop(f"{kind}_window", None)  # 走完清续传态
            if max_updated:
                prev = g.get(f"{kind}_since")
                if not prev or max_updated > prev:
                    g[f"{kind}_since"] = max_updated
        self._save_checkpoint(cp)
        return new_count, refresh_count, skip_count

    def _walk_window_rest(self, cp: dict, g: dict, since: str) -> tuple[int, int, int]:
        """时间窗增量（REST）：GET /repos/{o}/{r}/issues 一条端点**同时返回
        issues 与 PRs** 且 since 为服务端过滤——候选枚举只传头信息（轻量），
        仅新增/重拉条目才逐条完整获取（issue → /issues/{n}，PR → /pulls/{n}，
        评论/timeline 各一调用）。稳态夜间窗口（大窗口、少量新增）的传输量
        远小于 GraphQL 内联评论的大页。

        水位线语义：REST 一条走查覆盖两类条目，干净走完时 issues_since/prs_since
        **同步**推进到本轮 max updatedAt——transport 在 rest/graphql 间切换时
        窗口仍然正确（graphql 走查只写自己那类的水位线，另一类保持 REST 的较新值；
        REST 的起点取两者 max，保守覆盖更陈旧的一类）。"""
        new_count = refresh_count = skip_count = 0
        pages = 0
        max_updated: str | None = None
        window_done = False
        win = g.get("rest_window") or {}
        if win.get("since") == since and win.get("page"):
            page = int(win["page"])
            print(f"[github:{self.id}] 增量续传（REST，窗口 since={since}，"
                  f"第 {page} 页起）", flush=True)
        else:
            page = 1
            print(f"[github:{self.id}] 增量拉取（REST：时间窗口 since={since}，"
                  f"issues+PRs 服务端过滤，越过下界即停）", flush=True)
        while True:
            if self.max_issues and len(cp["issues"]) >= self.max_issues:
                break
            r = self._get(f"{self.base}/repos/{self.repo}/issues",
                          {"state": self.issue_state, "sort": "updated",
                           "direction": "desc", "since": since,
                           "per_page": min(100, self.page_size), "page": page})
            items = parse_json(r, f"增量窗口第 {page} 页响应")
            if not items:
                window_done = True
                break
            boundary = False
            for item in items:
                if self.max_issues and len(cp["issues"]) >= self.max_issues:
                    break
                updated = item.get("updated_at") or ""
                if updated and (max_updated is None or updated > max_updated):
                    max_updated = updated
                if updated and updated < since:
                    boundary = True  # 服务端 since 语义为 ≥，理论上不出现；防御性
                    continue
                number = int(item["number"])
                sn = str(number)
                rec = cp["issues"].get(sn)
                node = {"updatedAt": updated, "createdAt": item.get("created_at") or ""}
                if rec and (not self.fetch_comments or rec.get("comments")):
                    if not self._needs_refresh(node, rec, since):
                        skip_count += 1
                        continue
                # 列表载荷已知类型：issue → /issues/{n}、PR → /pulls/{n}，不做端点探测
                action = self._fetch_and_save_item(cp, number,
                                                   is_pr="pull_request" in item)
                if action == "new":
                    new_count += 1
                elif action == "refresh":
                    refresh_count += 1
                else:
                    skip_count += 1
            pages += 1
            g["rest_window"] = {"since": since, "page": page + 1}
            self._save_checkpoint(cp)
            print(f"[github:{self.id}] 增量(REST) 第 {pages} 页完成 | "
                  f"本轮 新增 {new_count} / 重拉 {refresh_count} / 跳过 {skip_count}",
                  flush=True)
            if boundary or "next" not in r.links:
                window_done = True
            if window_done:
                break
            page += 1
        if window_done:
            g.pop("rest_window", None)  # 走完清续传态
            if max_updated:
                # REST 一条走查覆盖两类条目：两类水位线同步推进（单调），
                # transport 切回 graphql 时窗口仍正确
                for key in ("issues_since", "prs_since"):
                    prev = g.get(key)
                    if not prev or max_updated > prev:
                        g[key] = max_updated
        self._save_checkpoint(cp)
        return new_count, refresh_count, skip_count

    def _fetch_and_save_item(self, cp: dict, number: int,
                             is_pr: Optional[bool] = None) -> str:
        """单条完整获取并落盘（REST）：PR → /pulls/{n}（merged/head 只在 pulls
        端点），issue → /issues/{n}，+ 评论 + timeline + checkpoint 登记。
        返回 "new"（checkpoint 无记录）| "refresh"（有记录，按更新重拉）| "skip"（404）。

        is_pr：候选类型提示。REST 窗口走查从列表载荷已知类型（直接选对端点，
        不探测——issue 试 /pulls 必然 404，纯噪音）；None（类型未知，如 --numbers
        定向补拉）→ 先试 /pulls/{n}（404 退 /issues/{n}）。"""
        import requests

        sn = str(number)
        action = "refresh" if sn in cp["issues"] else "new"
        if is_pr is None:
            # 类型未知：探测式补拉（--numbers 场景）——先试 /pulls/{n}，404 退 /issues/{n}
            try:
                data = parse_json(self._get(f"{self.base}/repos/{self.repo}/pulls/{number}"),
                                  f"#{number} pulls 响应")
                is_pr = True
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code != 404:
                    raise
                is_pr = False
        endpoint = f"{self.base}/repos/{self.repo}/{'pulls' if is_pr else 'issues'}/{number}"
        what = f"#{number} {'pulls' if is_pr else 'issues'} 响应"
        try:
            data = parse_json(self._get(endpoint), what)
            item = self._item_from_rest(data, is_pr=is_pr)
            kind = "prs" if is_pr else "issues"
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code != 404:
                raise
            print(f"[github:{self.id}] #{number} 不存在（404），跳过")
            return "skip"
        comments = self._get_comments(number) if self.fetch_comments else []
        self._save_raw(kind, number, item)
        if comments:
            self._save_raw("comments", number, comments)
        if self.fetch_timeline:
            events = self._get_timeline(number)
            if events:
                self._save_raw("timeline", number, events)
        cp["issues"][sn] = {"fetched_at": _now_iso(), "comments": self.fetch_comments,
                            "timeline": self.fetch_timeline,
                            "updated_at": item.get("updated_at")}
        return action

    def pull(self, limit: Optional[int] = None, since: Optional[str] = None,
             missing: bool = False, numbers: Optional[list[int]] = None,
             force_numbers: bool = False, incremental: bool = False,
             transport: Optional[str] = None) -> int:
        """唯一拉取口子（2026-12 单入口收敛）：把库追到最新，范围判断内部完成。

        incremental：兼容别名（旧调用方透传），接受但忽略——水位线存在即增量、
        缺失自动全量初始化，无需显式声明。
        transport：本次窗口走查的传输覆盖（rest | graphql），仅增量窗口生效——
        `--quick` 场景用（大窗口补采切 graphql 大页，不改 incremental_transport
        配置）；None = 用配置值。全量枚举/补差/单条补拉不受影响。

        - **常规路径**（不给 numbers/missing）：逐类按水位线分派——
            水位线（{kind}_since）存在或 since 显式给出 → 时间窗增量
            （UPDATED_AT DESC，越过窗口下界即停；transport 由来源配置
            `incremental_transport` 选择：rest 默认 | graphql）；
            水位线缺失 → 全量枚举建立水位线（CREATED_AT 游标断点续传，首建马拉松）。
          水位线只在干净走完时推进；中途失败（游标卡死/断网）不推进，下次原窗口
          重试（增量窗口断点续传：checkpoint 记窗口起点与游标）。
        - **since**：显式覆盖窗口起点（`--since`，水位线修复/历史补采）——正常拉取
          不要传，避免重复翻大窗口。
        - **missing=True（--pull-missing）**：对账审计动词——从头枚举全历史，
          跳过 raw∪checkpoint 已有编号，只拉缺失（补历史漏采；不走范围判断）。
        - **numbers（--numbers）**：REST 定向补拉动词（force_numbers 强制重拉）。
        - **limit**：本次条数上限（窗口走查/全量枚举共用）。
        - **全量重拉**：删除 data/raw/{source_id}/ 与 checkpoint 后重跑。
        """
        if numbers is not None:
            return self._pull_numbers(list(numbers), force=force_numbers)
        if not self.session.headers.get("Authorization"):
            raise RuntimeError(
                "拉取需要 GitHub token：config.github.token 或 GITHUB_TOKEN"
            )
        cp = self._load_checkpoint()
        g = cp.setdefault("graphql", {})
        # 查询参数变化（closed->all、direction 等）时重置游标与窗口续传态
        # （已拉编号保留；水位线与查询参数无关，保留）
        if (
            cp.get("state") != self.issue_state
            or cp.get("sort") != self.sort
            or cp.get("direction") != self.direction
        ):
            print(f"[github:{self.id}] 查询参数变化，重置 GraphQL 游标（已拉编号保留）")
            keep = {k: g[k] for k in ("issues_since", "prs_since") if g.get(k)}
            g.clear()
            g.update(keep)
        new_count = 0
        refresh_count = 0
        skip_count = 0
        for kind in (("issues", "prs") if self.include_prs else ("issues",)):
            n, r, s = self._pull_kind(cp, g, kind, since=since, missing=missing,
                                      transport=transport)
            new_count += n
            refresh_count += r
            skip_count += s
        cp["state"] = self.issue_state
        cp["sort"] = self.sort
        cp["direction"] = self.direction
        self._save_checkpoint(cp)
        print(
            f"[github:{self.id}] 完成：本轮新增 {new_count} / 重拉 {refresh_count} / "
            f"跳过 {skip_count}，已收集 {len(cp['issues'])} 条"
        )
        return new_count + refresh_count

    def _get_comments(self, number: int) -> list[dict]:
        url = f"{self.base}/repos/{self.repo}/issues/{number}/comments"
        params = {"per_page": 100}
        all_comments: list[dict] = []
        while True:
            r = self._get(url, params)
            batch = parse_json(r, f"评论列表 #{number} 响应")
            if not batch:
                break
            all_comments.extend(batch)
            if "next" not in r.links:
                break
            url = r.links["next"]["url"]
            params = None
        return all_comments

    def _get_timeline(self, number: int) -> list[dict]:
        """issue timeline（REST，分页 per_page=100）——cross-referenced 事件权威来源。

        GitHub 页面 issue 底部的 "Mentioned in" 区即由此驱动；默认页只回 30 条，
        必须显式 per_page=100 并翻页（实测 #8938 的 cross-ref 排在第一页之后）。
        """
        url = f"{self.base}/repos/{self.repo}/issues/{number}/timeline"
        params = {"per_page": 100}
        all_events: list[dict] = []
        for _ in range(10):  # 100/页 × 10 = 1000 事件上限（防御性；正常 issue 远小于此）
            r = self._get(url, params)
            batch = parse_json(r, f"#{number} timeline 响应")
            if not batch:
                break
            all_events.extend(batch)
            if "next" not in r.links:
                break
            url = r.links["next"]["url"]
            params = None
        return all_events

    # ---------------- 规范化 ----------------

    def _to_doc(self, item: dict, comments: list[dict],
                crossrefs: Optional[list[dict]] = None) -> KbDocument:
        number = item["number"]
        labels = [l.get("name", "") for l in item.get("labels", []) if l.get("name")]
        raw_body = item.get("body") or ""
        is_pr = "pull_request" in item
        pr_info = item.get("pull_request") or {}
        kind = self._kind_from_title(item.get("title") or "")

        # 环境转储段剥离：语义正文（用于分块/嵌入/检索）+ 环境段（extra 备用）
        semantic_body, env_section = _split_environment(raw_body)
        body = semantic_body
        if comments:
            parts = [
                f"### {c.get('user', {}).get('login', 'unknown')} ({c.get('created_at', '')}):\n{(c.get('body') or '')}"
                for c in comments
            ]
            body = body + "\n\n---\n\n" + "\n\n".join(parts)

        if is_pr:
            merged = bool(pr_info.get("merged"))
            source_type = "github_pr"
            status = "merged" if merged else ("closed" if item.get("state") == "closed" else "open")
            resolved_at = pr_info.get("merged_at") or item.get("closed_at")
            extra: dict[str, Any] = {
                "comment_count": len(comments),
                "github_number": number,
                "repo": self.repo,
                "repo_id": self.id,
                "kind": kind,
                "merged": merged,
                "merged_at": pr_info.get("merged_at"),
                "merge_commit_sha": pr_info.get("merge_commit_sha"),
            }
            # PR head 三元组：来自哪个 fork 仓/分支/锁在哪个 commit（fork 快照交叉定位）
            if pr_info.get("head_repo") or pr_info.get("head_branch") or pr_info.get("head_sha"):
                extra["head_repo"] = pr_info.get("head_repo")
                extra["head_branch"] = pr_info.get("head_branch")
                extra["head_sha"] = pr_info.get("head_sha")
            # PR 正文提到版本不可靠（常见于兼容性/变更说明），版本信号只信标签
            span_min = self._version_from_labels(labels)
            component_versions: dict[str, str] = {}
        else:
            source_type = "github_issue"
            status = "closed" if item.get("state") == "closed" else "open"
            resolved_at = item.get("closed_at")
            extra = {
                "comment_count": len(comments),
                "github_number": number,
                "repo": self.repo,
                "repo_id": self.id,
                "kind": kind,
            }
            # 正文/环境段提取所有组件版本：主组件进 version_span，其余进 component_versions
            comp_versions = extract_component_versions(raw_body)
            span_min = self._version_from_labels(labels) or comp_versions.get(self.component)
            component_versions = {k: v for k, v in comp_versions.items() if k != self.component}
            if component_versions:
                extra["component_versions"] = component_versions
        if env_section:
            extra["environment"] = env_section
        # 交叉引用（GitHub "Mentioned in" 区）：graph REFERENCES 边的数据源。
        # 空列表不落 extra——canonical 内容指纹稳定，重拉无新引用时不产生 diff。
        if crossrefs:
            extra["crossrefs"] = crossrefs

        # source_id 带 repo 命名空间：不同仓库的 issue/PR 编号不冲突
        kind = "pr" if is_pr else "issue"
        return KbDocument(
            source_type=source_type,
            source_id=f"github:{self.repo_slug}:{kind}:{number}",
            url=item.get("html_url") or f"https://github.com/{self.repo}/issues/{number}",
            title=item.get("title") or "",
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

    @staticmethod
    def _version_from_labels(labels: list[str]) -> str | None:
        """从标签（如 'bug: v0.6.x'）提取版本（弱信号）。"""
        for label in labels:
            m = _LABEL_VERSION_RE.search(label)
            if m:
                return m.group(1)
        return None

    @staticmethod
    def _kind_from_title(title: str) -> str:
        """按标题前缀判断 issue 类型（故障知识库中 bug/fix 权威，doc/feature/rfc 反馈类降权）。"""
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

    @staticmethod
    def _version_from_body(body: str) -> str | None:
        """从 issue 模板提取版本，两种格式：
        - '**vLLM version**: 0.26.0'（bug 模板强制字段，优先）
        - '- vLLM: v0.24.0' / 'vllm-0.26.0' / 'pip install vllm==0.5.4'（宽松回退）
        刻意不匹配 'vllm/vllm-openai:v0.26.0' 这类镜像 tag（vllm 后跟 '/' 不在允许分隔符内）。
        """
        m = _BODY_VERSION_RE.search(body)
        if m:
            return m.group(1)
        m = _BODY_VERSION_LOOSE_RE.search(body)
        return m.group(1) if m else None

    # ---------------- 落盘 ----------------

    def _save_raw(self, kind: str, number: int, data: Any) -> None:
        d = self.raw_dir / kind
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{number}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    # ---------------- REST 单条补拉（--numbers） ----------------

    @staticmethod
    def _item_from_rest(data: dict, is_pr: bool) -> dict:
        """REST 响应（/pulls/{n} 或 /issues/{n}）→ 与 _item_from_node 输出一致的 item 格式。"""
        item = {
            "number": data["number"],
            "title": data.get("title") or "",
            "body": data.get("body") or "",
            "state": "open" if data.get("state") == "open" else "closed",
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
            "closed_at": data.get("closed_at"),
            "html_url": data.get("html_url"),
            "labels": [{"name": l["name"]} for l in data.get("labels") or [] if l.get("name")],
            "user": {"login": (data.get("user") or {}).get("login") or "unknown"},
        }
        if is_pr:
            head = data.get("head") or {}
            item["pull_request"] = {
                "merged": bool(data.get("merged")),
                "merged_at": data.get("merged_at"),
                "merge_commit_sha": data.get("merge_commit_sha"),
                # REST /pulls/{n} 原生 head：{ref, sha, repo.full_name}
                "head_repo": ((head.get("repo") or {}).get("full_name")),
                "head_branch": head.get("ref"),
                "head_sha": head.get("sha"),
            }
        return item

    def _pull_numbers(self, numbers: list[int], force: bool = False) -> int:
        """REST 单条补拉（--numbers，隐含 missing 语义）：对每个编号先试 `/pulls/{n}`
        （404 则 `/issues/{n}`）+ 评论落 raw，登记 checkpoint。默认跳过 raw/checkpoint
        已有的编号；force=True（--force-numbers）时无视已有记录**强制重拉覆盖**——
        用于外部已知该编号状态/内容已变化（如 open→closed）需立即同步的场景。
        不要求 GraphQL token（未认证限流 60 次/小时够单条场景）。"""
        import requests

        cp = self._load_checkpoint()
        new = 0
        for n in numbers:
            n = int(n)
            sn = str(n)
            if not force:
                if (self.raw_dir / "prs" / f"{n}.json").exists() or \
                   (self.raw_dir / "issues" / f"{n}.json").exists():
                    print(f"[github:{self.id}] #{n} raw 已有，跳过"
                          f"（如需强制重拉请加 --force-numbers）")
                    continue
                if sn in cp["issues"]:
                    print(f"[github:{self.id}] #{n} checkpoint 已有，跳过"
                          f"（如需强制重拉请加 --force-numbers）")
                    continue
            # 先试 pulls（含 merged/merged_at/merge_commit_sha），404 再试 issues
            item: dict = {}
            kind = ""
            try:
                data = parse_json(self._get(f"{self.base}/repos/{self.repo}/pulls/{n}"),
                                   f"#{n} pulls 响应")
                item = self._item_from_rest(data, is_pr=True)
                kind = "prs"
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code != 404:
                    raise
                try:
                    data = parse_json(self._get(f"{self.base}/repos/{self.repo}/issues/{n}"),
                                       f"#{n} issues 响应")
                except requests.HTTPError as e2:
                    if e2.response is not None and e2.response.status_code == 404:
                        print(f"[github:{self.id}] #{n} 不存在（pulls/issues 均 404），跳过")
                        continue
                    raise
                # issues 端点对 PR 也会返回（带 pull_request 字段）——补拉 pulls 拿 merged 信息
                if data.get("pull_request"):
                    try:
                        data = parse_json(self._get(f"{self.base}/repos/{self.repo}/pulls/{n}"),
                                           f"#{n} pulls（补拉 merged）响应")
                        item = self._item_from_rest(data, is_pr=True)
                        kind = "prs"
                    except requests.HTTPError:
                        item = self._item_from_rest(data, is_pr=True)  # merged 信息缺失，降级
                        kind = "prs"
                else:
                    item = self._item_from_rest(data, is_pr=False)
                    kind = "issues"
            comments = self._get_comments(n) if self.fetch_comments else []
            self._save_raw(kind, n, item)
            if comments:
                self._save_raw("comments", n, comments)
            if self.fetch_timeline:
                events = self._get_timeline(n)
                if events:
                    self._save_raw("timeline", n, events)
            cp["issues"][sn] = {"fetched_at": _now_iso(), "comments": self.fetch_comments,
                                "timeline": self.fetch_timeline,
                                "updated_at": item.get("updated_at")}
            new += 1
            tag = "（强制重拉）" if force else ""
            print(f"[github:{self.id}] #{n} 补拉完成（{kind}）{tag}")
        self._save_checkpoint(cp)
        return new


def _now_iso() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _crossrefs_from_timeline(events: list[dict]) -> list[dict]:
    """timeline 事件 → crossrefs（cross-referenced 的引用方 issue/PR 摘要）。

    只收 `cross-referenced`（GitHub 追踪的交叉引用——PR 正文提到 issue 但没写
    fixes 关键字、其他 issue/上游仓引用本 issue，即页面 "Mentioned in" 区）。
    connected（手动关联）/ referenced（commit 引用）v1 不收。
    事件形状（实测）：{"source": {"issue": {number, title, state, pull_request?,
    repository: {full_name}}}, "event": "cross-referenced"}。同引用方去重。
    """
    out: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for e in events or []:
        if (e.get("event") or "") != "cross-referenced":
            continue
        src = (e.get("source") or {}).get("issue") or {}
        n = src.get("number")
        repo = ((src.get("repository") or {}).get("full_name") or "")
        if not n or not repo:
            continue
        k = (repo, int(n))
        if k in seen:
            continue
        seen.add(k)
        out.append({
            "repo": repo,
            "number": int(n),
            "is_pr": bool(src.get("pull_request")),
            "title": src.get("title") or "",
            "state": src.get("state") or "",
        })
    return out


def load_canonical(path: str | Path) -> list[KbDocument]:
    """读取统一 canonical 单文件（--rebuild 用）。单条损坏时告警跳过，不阻塞整体。"""
    p = Path(path)
    if not p.exists():
        return []
    docs = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            docs.append(KbDocument.model_validate_json(line))
        except Exception as e:
            print(f"[warn] canonical 第 {lineno} 行解析失败，跳过: {e}")
    return docs


def recanonicalize(source: SourceCfg, project_root: Path = PROJECT_ROOT,
                   app_cfg: Optional["AppConfig"] = None) -> list[KbDocument]:
    """从该来源的原始 JSON（issues/、prs/、comments/）再生 canonical 文档。

    代码升级（版本提取逻辑、PR 映射等）后无需重新调用 GitHub API：
    原始快照是事实源，canonical 是可再生的派生物。
    """
    puller = GithubPuller(source, project_root, app_cfg=app_cfg)
    raw = puller.raw_dir
    docs: list[KbDocument] = []
    for kind in ("issues", "prs"):
        d = raw / kind
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json"), key=lambda p: int(p.stem)):
            item = json.loads(p.read_text(encoding="utf-8"))
            comments: list[dict] = []
            cp = raw / "comments" / f"{item['number']}.json"
            if cp.exists():
                comments = json.loads(cp.read_text(encoding="utf-8"))
            crossrefs: list[dict] = []
            tp = raw / "timeline" / f"{item['number']}.json"
            if tp.exists():
                try:
                    crossrefs = _crossrefs_from_timeline(
                        json.loads(tp.read_text(encoding="utf-8")))
                except (json.JSONDecodeError, OSError) as e:
                    print(f"[warn] timeline #{item['number']} 解析失败，忽略引用: {e}")
            docs.append(puller._to_doc(item, comments, crossrefs=crossrefs))
    print(f"[github:{source.id}] recanonicalize 完成：{len(docs)} 条")
    return docs
