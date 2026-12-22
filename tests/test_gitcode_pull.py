"""GitCode 采集适配器测试（全离线，mock _get / session）：拉取、增量、关联、建图、日历。

覆盖：
- 全量 issues + PRs（分页、评论、links、raw/checkpoint、max_issues 截断不建水位线）
- 增量窗口（since/水位线、越过下界即停、未变跳过、变化重拉、幂等）
- 失败不推进水位线 + 增量断点续传
- pull_missing / pull_numbers（pulls→issues 回退、force、limit）
- _to_doc：source_id/extra/版本（按组件标签）/comments/links→fixes/fixed_by/crossrefs
- recanonicalize 从 raw 再生 + 确定性排序
- GitcodeSource 委托 / 注册 / CONFIG_KEYS
- graph：gitcode_issue/gitcode_pr 节点、FIXES/REFERENCES/MERGED_IN、host 解析
- components 映射、confidence 可靠度、release calendar GitCode tags
- HTTP 层：429/5xx 重试、传输异常 → GitcodeUnreachable、4xx 永久错误
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from vllm_kb.components import (
    COMPONENTS,
    default_component_for_repo,
    extract_component_versions,
)
from vllm_kb.confidence import reliability_score
from vllm_kb.config import AppConfig, PROJECT_ROOT, SourceCfg
from vllm_kb.gitcode_pull import (
    GitcodePuller,
    GitcodeUnreachable,
    recanonicalize,
)
from vllm_kb.graph import GraphBuilder, _doc_id
from vllm_kb.graph_rels import ReleaseInfo, extract_doc_relations
from vllm_kb.sources import GitcodeSource, create_source

REPO = "Ascend/memcache"
BASE = "https://api.gitcode.com/api/v5"


def make_source(**overrides) -> SourceCfg:
    base = {
        "id": "memcache",
        "type": "gitcode",
        "repo": REPO,
        "component": "memcache",
        "token": "fake-token",
        "token_env": "GITCODE_TOKEN",
    }
    base.update(overrides)
    return SourceCfg.model_validate(base)


def issue(number, updated="2026-01-01T00:00:00Z", **over) -> dict:
    item = {
        "number": number,
        "title": f"[Bug]: issue {number}",
        "body": f"body {number}",
        "state": "open",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": updated,
        "closed_at": None,
        "html_url": f"https://gitcode.com/{REPO}/issues/{number}",
        "labels": [{"name": "bug"}],
        "user": {"login": "alice"},
        "repository": {"full_name": REPO},
    }
    item.update(over)
    return item


def pr(number, updated="2026-01-01T00:00:00Z", merged=True, **over) -> dict:
    item = {
        "number": number,
        "title": f"[Fix]: pr {number}",
        "body": f"fixes #{number - 1}",
        "state": "merged" if merged else "closed",
        "merged_at": "2026-01-02T00:00:00Z" if merged else None,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": updated,
        "closed_at": "2026-01-02T00:00:00Z",
        "html_url": f"https://gitcode.com/{REPO}/pull/{number}",
        "labels": [{"name": "bug"}],
        "user": {"login": "bob"},
        "head": {"ref": "fix", "sha": "a" * 40},
        "base": {"ref": "master"},
        "repository": {"full_name": REPO},
    }
    item.update(over)
    return item


class FakeResp:
    """最小响应对象：满足 parse_json / raise_for_status / headers 访问。"""

    def __init__(self, data, status=200, headers=None):
        self._data = data
        self.status_code = status
        self.headers = headers or {}
        self.text = data if isinstance(data, str) else json.dumps(
            data, ensure_ascii=False)

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"{self.status_code} Error", response=self)


def http_error(status=404, msg="Not Found") -> requests.HTTPError:
    return requests.HTTPError(
        f"{status} Error", response=FakeResp({"message": msg}, status))


class FakeApi:
    """按 URL path + page 分派的假 GitCode API；记录所有调用。"""

    def __init__(self, repo=REPO, issues=None, prs=None):
        self.repo = repo
        self.base = BASE
        self.issue_pages = [list(issues or [])]
        self.pr_pages = [list(prs or [])]
        self.comments = {}   # (kind, n) -> list
        self.links = {}      # (kind, n) -> {"prs": [...], "issues": [...]}
        self.details = {}    # (kind, n) -> item
        self.fail = {}       # key -> exception（(kind, page) 或 path 字符串）
        self.calls: list[tuple[str, dict]] = []

    def _fail_if(self, key):
        if key in self.fail:
            raise self.fail[key]

    def get(self, url, params=None):
        params = dict(params or {})
        self.calls.append((url, params))
        path = url[len(self.base):] if url.startswith(self.base) else url
        for kind, seg, pages in (("issues", "issues", self.issue_pages),
                                 ("prs", "pulls", self.pr_pages)):
            if path == f"/repos/{self.repo}/{seg}":
                page = int(params.get("page", 1))
                self._fail_if((kind, page))
                if page <= len(pages):
                    return FakeResp(pages[page - 1])
                return FakeResp([])
        for kind, seg in (("issues", "issues"), ("prs", "pulls")):
            prefix = f"/repos/{self.repo}/{seg}/"
            if not path.startswith(prefix):
                continue
            rest = path[len(prefix):]
            if rest.endswith("/comments"):
                n = int(rest[:-len("/comments")])
                self._fail_if(path)
                data = self.comments.get((kind, n), [])
                page = int(params.get("page", 1))
                per = int(params.get("per_page", 100))
                return FakeResp(data[(page - 1) * per: page * per])
            if rest.endswith("/pull_requests"):
                n = int(rest[:-len("/pull_requests")])
                self._fail_if(path)
                return FakeResp(self.links.get(("issues", n), {}).get("prs", []))
            if rest.endswith("/issues"):
                n = int(rest[:-len("/issues")])
                self._fail_if(path)
                return FakeResp(self.links.get(("prs", n), {}).get("issues", []))
            n = int(rest)
            self._fail_if(path)
            key = (kind, n)
            if key in self.details:
                return FakeResp(self.details[key])
            raise http_error(404)
        raise AssertionError(f"unexpected URL: {url}")

    # 便捷查询
    def item_calls(self, kind: str | None = None) -> list[tuple[str, dict]]:
        """评论/关联/详情类调用（排除列表分页）。"""
        out = []
        for url, params in self.calls:
            path = url[len(self.base):]
            if path.endswith("/comments") or path.endswith("/pull_requests") \
                    or (path.endswith("/issues") and "/pulls/" in path) \
                    or (path.count("/") == 5 and path.startswith(f"/repos/{self.repo}/")):
                out.append((url, params))
        return out

    def list_calls(self, kind: str | None = None) -> list[tuple[str, dict]]:
        seg = "pulls" if kind == "prs" else "issues"
        return [(u, p) for u, p in self.calls
                if u == f"{self.base}/repos/{self.repo}/{seg}"]


def make_puller(td: str, **overrides) -> GitcodePuller:
    overrides.setdefault("raw_dir", str(Path(td) / "raw"))
    overrides.setdefault("checkpoint_file", str(Path(td) / "cp.json"))
    return GitcodePuller(make_source(**overrides), PROJECT_ROOT)


def write_raw(td: str, kind: str, number: int, data) -> Path:
    d = Path(td) / "raw" / kind
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{number}.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


def write_cp(td: str, cp: dict) -> Path:
    p = Path(td) / "cp.json"
    p.write_text(json.dumps(cp, ensure_ascii=False), encoding="utf-8")
    return p


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


# ============================================================================
# 1. 配置 / HTTP 层
# ============================================================================

class TestGitcodeConfigAndHttp(unittest.TestCase):
    def test_defaults_and_base(self):
        p = GitcodePuller(make_source(), PROJECT_ROOT)
        self.assertEqual(p.repo, REPO)
        self.assertEqual(p.repo_slug, "Ascend-memcache")
        self.assertEqual(p.base, BASE)
        self.assertEqual(p.component, "memcache")
        self.assertEqual(p.per_page, 100)
        self.assertTrue(p.include_prs)
        self.assertTrue(p.fetch_comments)
        self.assertTrue(p.fetch_associations)
        # 配置 api_base 优先
        p2 = GitcodePuller(make_source(api_base="https://api.atomgit.com/api/v5/"),
                           PROJECT_ROOT)
        self.assertEqual(p2.base, "https://api.atomgit.com/api/v5")
        # 环境变量回退
        with mock.patch.dict(os.environ, {"VLLM_KB_GITCODE_BASE": "http://gc-mirror/api/v5"},
                             clear=False):
            p3 = GitcodePuller(make_source(), PROJECT_ROOT)
            self.assertEqual(p3.base, "http://gc-mirror/api/v5")

    def test_per_page_clamped(self):
        self.assertEqual(GitcodePuller(make_source(per_page=500), PROJECT_ROOT).per_page, 100)
        self.assertEqual(GitcodePuller(make_source(per_page=0), PROJECT_ROOT).per_page, 1)

    def test_token_from_config_or_env(self):
        p = GitcodePuller(make_source(), PROJECT_ROOT)
        self.assertEqual(p.session.headers.get("Authorization"), "Bearer fake-token")
        self.assertTrue(p.has_token)
        # 无 token 字段 → 读 token_env
        with mock.patch.dict(os.environ, {"MY_GC_TOKEN": "env-token"}, clear=False):
            p2 = GitcodePuller(make_source(token="", token_env="MY_GC_TOKEN"), PROJECT_ROOT)
            self.assertEqual(p2.session.headers.get("Authorization"), "Bearer env-token")
        # 都没有 → 匿名（不抛错）
        with mock.patch.dict(os.environ, {"GITCODE_TOKEN": ""}, clear=False):
            p3 = GitcodePuller(make_source(token=""), PROJECT_ROOT)
            self.assertFalse(p3.has_token)
            self.assertNotIn("Authorization", p3.session.headers)

    def test_insecure_from_config_and_env(self):
        p = GitcodePuller(make_source(insecure=True), PROJECT_ROOT)
        self.assertTrue(p.insecure)
        self.assertFalse(p.session.verify)
        with mock.patch.dict(os.environ, {"VLLM_KB_INSECURE": "1"}, clear=False):
            p2 = GitcodePuller(make_source(), PROJECT_ROOT)
            self.assertTrue(p2.insecure)

    def test_get_429_retry_after(self):
        p = GitcodePuller(make_source(retry_backoff_seconds=1, max_retries=2), PROJECT_ROOT)
        seq = [FakeResp({"message": "rate limit"}, 429, {"Retry-After": "3"}),
               FakeResp([], 200)]
        sleeps = []
        with mock.patch.object(p.session, "request", side_effect=lambda *a, **k: seq.pop(0)):
            with mock.patch("time.sleep", side_effect=lambda s: sleeps.append(s)):
                r = p._get(f"{BASE}/repos/{REPO}/issues")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(sleeps, [3.0])

    def test_get_5xx_exponential_backoff(self):
        p = GitcodePuller(make_source(retry_backoff_seconds=0.5, max_retries=2), PROJECT_ROOT)
        seq = [FakeResp({}, 500), FakeResp({}, 502), FakeResp([], 200)]
        sleeps = []
        with mock.patch.object(p.session, "request", side_effect=lambda *a, **k: seq.pop(0)):
            with mock.patch("time.sleep", side_effect=lambda s: sleeps.append(s)):
                r = p._get(f"{BASE}/repos/{REPO}/issues")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(sleeps, [0.5, 1.0])

    def test_get_transport_exhausted_raises_unreachable(self):
        p = GitcodePuller(make_source(retry_backoff_seconds=0, max_retries=2), PROJECT_ROOT)
        calls = []

        def boom(*a, **k):
            calls.append(1)
            raise requests.exceptions.ConnectionError("connection refused")

        with mock.patch.object(p.session, "request", side_effect=boom):
            with mock.patch("time.sleep"):
                with self.assertRaises(GitcodeUnreachable) as ctx:
                    p._get(f"{BASE}/repos/{REPO}/issues")
        self.assertEqual(len(calls), 3)  # max_retries + 1
        self.assertIn("已重试 2 次", str(ctx.exception))

    def test_get_4xx_permanent_not_retried(self):
        for status in (401, 403, 404):
            p = GitcodePuller(make_source(max_retries=3), PROJECT_ROOT)
            calls = []
            resp = FakeResp({"message": "nope"}, status)
            with mock.patch.object(p.session, "request",
                                   side_effect=lambda *a, **k: calls.append(1) or resp):
                with self.assertRaises(requests.HTTPError) as ctx:
                    p._get(f"{BASE}/repos/{REPO}/issues")
            self.assertEqual(len(calls), 1, f"{status} 不应重试")
            self.assertEqual(ctx.exception.response.status_code, status)

    def test_get_429_exhausted_runtime_error(self):
        p = GitcodePuller(make_source(max_retries=1, retry_backoff_seconds=0), PROJECT_ROOT)
        with mock.patch.object(p.session, "request",
                               return_value=FakeResp({}, 429, {})):
            with mock.patch("time.sleep"):
                with self.assertRaises(RuntimeError) as ctx:
                    p._get(f"{BASE}/repos/{REPO}/issues")
        self.assertIn("429", str(ctx.exception))

    def test_get_uses_session(self):
        p = GitcodePuller(make_source(), PROJECT_ROOT)
        resp = FakeResp([], 200)
        with mock.patch.object(p.session, "request", return_value=resp) as req:
            p._get(f"{BASE}/repos/{REPO}/issues", {"page": 1})
        req.assert_called_once()
        args, kwargs = req.call_args
        self.assertEqual(args[0], "GET")
        self.assertEqual(args[1], f"{BASE}/repos/{REPO}/issues")
        self.assertEqual(kwargs["params"], {"page": 1})


# ============================================================================
# 2. _to_doc：映射 / 版本 / 评论 / links
# ============================================================================

class TestGitcodeToDoc(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.puller = make_puller(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def test_issue_mapping_source_id_and_extra(self):
        item = issue(7, state="closed", closed_at="2026-01-05T00:00:00Z",
                     labels=[{"name": "bug"}, {"name": "v1.3.1"}])
        doc = self.puller._to_doc(item, [])
        self.assertEqual(doc.source_type, "gitcode_issue")
        self.assertEqual(doc.source_id, "gitcode:Ascend-memcache:issue:7")
        self.assertEqual(doc.url, f"https://gitcode.com/{REPO}/issues/7")
        self.assertEqual(doc.status, "closed")
        self.assertEqual(doc.resolved_at, "2026-01-05T00:00:00Z")
        self.assertEqual(doc.labels, ["bug", "v1.3.1"])
        self.assertEqual(doc.component, "memcache")
        self.assertEqual(doc.version_span.min, "1.3.1")
        self.assertEqual(doc.extra["comment_count"], 0)
        self.assertEqual(doc.extra["github_number"], 7)   # 图/旧代码通用字段名
        self.assertEqual(doc.extra["gitcode_number"], 7)
        self.assertEqual(doc.extra["repo"], REPO)
        self.assertEqual(doc.extra["repo_id"], "memcache")
        self.assertEqual(doc.extra["kind"], "bug")
        self.assertFalse(doc.extra["merged"])
        self.assertIsNone(doc.extra["merged_at"])
        self.assertNotIn("crossrefs", doc.extra)
        self.assertNotIn("fixes", doc.extra)

    def test_url_fallback_when_html_url_missing(self):
        d1 = self.puller._to_doc(issue(3, html_url=None), [])
        self.assertEqual(d1.url, f"https://gitcode.com/{REPO}/issues/3")
        p = pr(4, html_url=None)
        d2 = self.puller._to_doc(p, [], {}, is_pr=True)
        self.assertEqual(d2.url, f"https://gitcode.com/{REPO}/pull/4")

    def test_issue_body_versions_and_component_versions(self):
        body = ("memcache 1.3.1 crashed; mooncake 0.3.14.post1 involved; "
                "vllm 0.18.0; CANN 9.3.0.P253")
        doc = self.puller._to_doc(issue(8, body=body, labels=[]), [])
        self.assertEqual(doc.version_span.min, "1.3.1")  # 本组件（memcache）进 span
        self.assertEqual(doc.component_versions.get("mooncake"), "0.3.14.post1")
        self.assertEqual(doc.component_versions.get("vllm"), "0.18.0")
        self.assertEqual(doc.component_versions.get("cann"), "9.3.0.P253")
        self.assertNotIn("memcache", doc.component_versions)
        self.assertEqual(doc.extra.get("component_versions"),
                         doc.component_versions)

    def test_label_version_preferred_over_body(self):
        body = "memcache 1.2.0 broken"
        doc = self.puller._to_doc(issue(9, body=body, labels=[{"name": "v1.3.1"}]), [])
        self.assertEqual(doc.version_span.min, "1.3.1")

    def test_label_version_by_component(self):
        # CANN 标签落在 vllm-ascend 仓库：按组件进 component_versions，不污染主组件版本
        p = make_puller(self.td.name, repo="vllm-project/vllm-ascend", id="vllm-ascend",
                        component="vllm-ascend")
        doc = p._to_doc(issue(1, body="no version", labels=[{"name": "CANN 8.1.RC2"}]), [])
        self.assertIsNone(doc.version_span.min)
        self.assertEqual(doc.component_versions.get("cann"), "8.1.RC2")
        # 主组件标签：vllm-ascend 0.18.0 / 无组件名 v0.6.x 均进 span
        d2 = p._to_doc(issue(2, labels=[{"name": "vllm-ascend 0.18.0"}]), [])
        self.assertEqual(d2.version_span.min, "0.18.0")
        d3 = p._to_doc(issue(3, labels=[{"name": "bug: v0.6.x"}]), [])
        self.assertEqual(d3.version_span.min, "0.6")
        d4 = p._to_doc(issue(4, body="vllm-ascend version: 0.18.0\nvllm 0.12.1"), [])
        self.assertEqual(d4.version_span.min, "0.18.0")
        self.assertEqual(d4.component_versions.get("vllm"), "0.12.1")

    def test_mooncake_and_pytorch_ascend_label_versions(self):
        p = make_puller(self.td.name, repo="kvcache-ai/Mooncake", id="mooncake",
                        component="mooncake")
        d = p._to_doc(issue(1, labels=[{"name": "v0.3.14.post1"}]), [])
        self.assertEqual(d.component, "mooncake")
        self.assertEqual(d.version_span.min, "0.3.14.post1")
        d2 = p._to_doc(issue(2, body="Mooncake 0.3.9 release"), [])
        self.assertEqual(d2.version_span.min, "0.3.9")
        p2 = make_puller(self.td.name, repo="Ascend/pytorch", id="torch_npu",
                         component="pytorch-ascend")
        d3 = p2._to_doc(issue(3, labels=[{"name": "v2.6.0"}]), [])
        self.assertEqual(d3.component, "pytorch-ascend")
        self.assertEqual(d3.version_span.min, "2.6.0")
        d4 = p2._to_doc(issue(4, body="torch_npu 2.6.0.post1, torch 2.6.0"), [])
        self.assertEqual(d4.version_span.min, "2.6.0.post1")
        self.assertEqual(d4.component_versions.get("pytorch"), "2.6.0")

    def test_pr_mapping_merged_and_unmerged(self):
        d = self.puller._to_doc(pr(20, merged=True), [], {}, is_pr=True)
        self.assertEqual(d.source_type, "gitcode_pr")
        self.assertEqual(d.source_id, "gitcode:Ascend-memcache:pr:20")
        self.assertEqual(d.status, "merged")
        self.assertEqual(d.resolved_at, "2026-01-02T00:00:00Z")
        self.assertTrue(d.extra["merged"])
        self.assertEqual(d.extra["merged_at"], "2026-01-02T00:00:00Z")
        self.assertEqual(d.extra["kind"], "fix")
        # closed 未合并
        d2 = self.puller._to_doc(pr(21, merged=False, state="closed"), [], {}, is_pr=True)
        self.assertEqual(d2.status, "closed")
        self.assertFalse(d2.extra["merged"])
        # 兼容：state=closed 但 merged_at 非空 → merged
        d3 = self.puller._to_doc(
            pr(22, merged=False, state="closed", merged_at="2026-01-03T00:00:00Z"),
            [], {}, is_pr=True)
        self.assertEqual(d3.status, "merged")
        self.assertEqual(d3.resolved_at, "2026-01-03T00:00:00Z")
        # open
        d4 = self.puller._to_doc(pr(23, merged=False, state="open", merged_at=None,
                                    closed_at=None), [], {}, is_pr=True)
        self.assertEqual(d4.status, "open")
        self.assertIsNone(d4.resolved_at)

    def test_pr_labels_version_and_body_fallback(self):
        d = self.puller._to_doc(pr(30, labels=[{"name": "v1.3.1"}], body="x"),
                                [], {}, is_pr=True)
        self.assertEqual(d.version_span.min, "1.3.1")
        # 无标签时按正文本组件版本（lead 规格：labels 优先，否则 extract_component_versions）
        d2 = self.puller._to_doc(pr(31, labels=[], body="memcache 1.2.0 fix"), [], {},
                                 is_pr=True)
        self.assertEqual(d2.version_span.min, "1.2.0")

    def test_comments_appended_as_thread(self):
        comments = [
            {"user": {"login": "alice"}, "created_at": "2026-01-02T00:00:00Z",
             "body": "try X"},
            {"user": {"login": "bob"}, "created_at": "2026-01-03T00:00:00Z",
             "body": "fixed by Y"},
        ]
        doc = self.puller._to_doc(issue(5, body="orig"), comments)
        self.assertIn("orig", doc.body)
        self.assertIn("### alice (2026-01-02T00:00:00Z):\ntry X", doc.body)
        self.assertIn("### bob (2026-01-03T00:00:00Z):\nfixed by Y", doc.body)
        self.assertIn("\n\n---\n\n", doc.body)
        self.assertEqual(doc.extra["comment_count"], 2)

    def test_environment_section_stripped(self):
        body = ("### Bug Description\ncrash with memcache 1.3.1\n\n"
                "### Your current environment\n- memcache 1.2.0\n- mooncake 0.3.14.post1\n")
        doc = self.puller._to_doc(issue(6, body=body, labels=[]), [])
        self.assertNotIn("Your current environment", doc.body)
        self.assertIn("crash with memcache", doc.body)
        self.assertIn("mooncake 0.3.14.post1", doc.extra["environment"])
        # 版本提取仍在原始正文上（环境段里的 memcache 版本先命中 → 1.3.1 在正文前）
        self.assertEqual(doc.version_span.min, "1.3.1")
        self.assertEqual(doc.component_versions.get("mooncake"), "0.3.14.post1")

    def test_links_to_fixes_and_crossrefs_on_pr(self):
        links = {"prs": [], "issues": [
            {"number": 10, "repo": REPO, "title": "issue 10", "state": "closed",
             "is_pr": False},
            {"number": 11, "repo": REPO, "title": "issue 11", "state": "open",
             "is_pr": False},
        ]}
        doc = self.puller._to_doc(pr(20), [], links, is_pr=True)
        self.assertEqual(doc.extra["fixes"], [[REPO, 10], [REPO, 11]])
        self.assertNotIn("fixed_by", doc.extra)
        self.assertEqual(doc.extra["crossrefs"], [
            {"repo": REPO, "number": 10, "is_pr": False, "title": "issue 10",
             "state": "closed"},
            {"repo": REPO, "number": 11, "is_pr": False, "title": "issue 11",
             "state": "open"},
        ])

    def test_links_to_fixed_by_and_crossrefs_on_issue(self):
        links = {"prs": [
            {"number": 20, "repo": REPO, "title": "pr 20", "state": "merged",
             "is_pr": True},
        ], "issues": []}
        doc = self.puller._to_doc(issue(10), [], links)
        self.assertEqual(doc.extra["fixed_by"], [[REPO, 20]])
        self.assertNotIn("fixes", doc.extra)
        self.assertEqual(doc.extra["crossrefs"], [
            {"repo": REPO, "number": 20, "is_pr": True, "title": "pr 20",
             "state": "merged"},
        ])

    def test_is_pr_inferred_when_not_given(self):
        d = self.puller._to_doc(pr(40), [])
        self.assertEqual(d.source_type, "gitcode_pr")
        d2 = self.puller._to_doc(issue(41), [])
        self.assertEqual(d2.source_type, "gitcode_issue")

    def test_custom_component_override(self):
        p = make_puller(self.td.name, repo="cann/hccl", id="cann/hccl",
                        component="cann")
        d = p._to_doc(issue(1, body="CANN 8.5.1 hccl timeout"), [])
        self.assertEqual(d.component, "cann")
        self.assertEqual(d.version_span.min, "8.5.1")


# ============================================================================
# 3. 拉取：全量 / 增量 / 失败续传 / 补缺失 / 定向补拉
# ============================================================================

class TestGitcodePullFull(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.api = FakeApi()
        self.puller = make_puller(self.td.name, per_page=2)
        self.puller._get = self.api.get

    def tearDown(self):
        self.td.cleanup()

    def test_full_pull_issues_prs_comments_links(self):
        self.api.issue_pages = [
            [issue(1, updated="2026-01-03T00:00:00Z"),
             issue(2, updated="2026-01-02T00:00:00Z")],
            [issue(3, updated="2026-01-01T00:00:00Z")],
        ]
        self.api.pr_pages = [[pr(10, updated="2026-01-04T00:00:00Z")]]
        self.api.comments[("issues", 1)] = [
            {"user": {"login": "carol"}, "created_at": "2026-01-03T01:00:00Z",
             "body": "me too"},
        ]
        self.api.links[("issues", 1)] = {"prs": [
            {"number": 10, "title": "fix", "state": "merged", "repository": {"full_name": REPO}},
        ], "issues": []}
        self.api.links[("prs", 10)] = {"prs": [], "issues": [
            {"number": 1, "title": "[Bug]: issue 1", "state": "open",
             "repository": {"full_name": REPO}},
        ]}

        n = self.puller.pull()
        self.assertEqual(n, 4)

        raw = Path(self.td.name) / "raw"
        self.assertEqual(read_json(raw / "issues" / "1.json")["number"], 1)
        self.assertEqual(read_json(raw / "issues" / "3.json")["number"], 3)
        self.assertEqual(read_json(raw / "prs" / "10.json")["number"], 10)
        self.assertEqual(read_json(raw / "comments" / "1.json")[0]["body"], "me too")
        self.assertEqual(read_json(raw / "comments" / "2.json"), [])  # 无评论也落空
        self.assertEqual(read_json(raw / "links" / "1.json")["prs"][0]["number"], 10)
        self.assertEqual(read_json(raw / "links" / "10.json")["issues"][0]["number"], 1)
        self.assertEqual(read_json(raw / "links" / "2.json"), {"prs": [], "issues": []})

        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertEqual(cp["watermark"], "2026-01-04T00:00:00Z")
        self.assertEqual(sorted(cp["issues"]), ["1", "2", "3"])
        self.assertEqual(sorted(cp["prs"]), ["10"])
        self.assertEqual(cp["issues"]["1"], "2026-01-03T00:00:00Z")

        # 列表参数：state/sort/direction/per_page/page
        first = self.api.list_calls("issues")[0][1]
        self.assertEqual(first["state"], "all")
        self.assertEqual(first["sort"], "created")
        self.assertEqual(first["direction"], "desc")
        self.assertEqual(first["per_page"], 2)
        self.assertEqual(first["page"], 1)
        self.assertNotIn("since", first)
        # 4 个条目各拉一次评论 + 一次关联（含无评论/无关联的）
        comments_calls = [u for u, _ in self.api.calls if u.endswith("/comments")]
        links_calls = [u for u, _ in self.api.calls
                       if u.endswith("/pull_requests") or (u.endswith("/issues") and "/pulls/" in u)]
        self.assertEqual(len(comments_calls), 4)
        self.assertEqual(len(links_calls), 4)
        # PR 评论走 /pulls/{n}/comments
        self.assertIn(f"{BASE}/repos/{REPO}/pulls/10/comments", comments_calls)
        self.assertNotIn(f"{BASE}/repos/{REPO}/issues/10/comments", comments_calls)

    def test_full_pull_max_issues_truncates_without_watermark(self):
        self.api.issue_pages = [[issue(1), issue(2), issue(3)]]
        self.api.pr_pages = [[pr(10)]]
        puller = make_puller(self.td.name, max_issues=2)
        puller._get = self.api.get
        n = puller.pull()
        self.assertEqual(n, 2)
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertIsNone(cp["watermark"])  # 截断 = 未干净走完
        self.assertEqual(sorted(cp["issues"]), ["1", "2"])
        self.assertEqual(cp["prs"], {})
        self.assertEqual(self.api.list_calls("prs"), [])  # 预算耗尽，PR 未走查
        self.assertFalse((Path(self.td.name) / "raw" / "prs" / "10.json").exists())

    def test_full_pull_limit_argument(self):
        self.api.issue_pages = [[issue(1), issue(2)]]
        puller = make_puller(self.td.name)
        puller._get = self.api.get
        self.assertEqual(puller.pull(limit=1), 1)
        self.assertEqual(sorted(read_json(Path(self.td.name) / "cp.json")["issues"]),
                         ["1"])

    def test_full_pull_include_prs_false(self):
        self.api.issue_pages = [[issue(1)]]
        self.api.pr_pages = [[pr(10)]]
        puller = make_puller(self.td.name, include_prs=False)
        puller._get = self.api.get
        self.assertEqual(puller.pull(), 1)
        self.assertEqual(self.api.list_calls("prs"), [])
        self.assertFalse((Path(self.td.name) / "raw" / "prs" / "10.json").exists())

    def test_fetch_comments_and_associations_disabled(self):
        self.api.issue_pages = [[issue(1)]]
        puller = make_puller(self.td.name, fetch_comments=False,
                             fetch_associations=False, include_prs=False)
        puller._get = self.api.get
        self.assertEqual(puller.pull(), 1)
        self.assertEqual(self.api.item_calls(), [])
        raw = Path(self.td.name) / "raw"
        self.assertEqual(read_json(raw / "comments" / "1.json"), [])
        self.assertEqual(read_json(raw / "links" / "1.json"),
                         {"prs": [], "issues": []})

    def test_links_404_and_failure_record_empty(self):
        self.api.issue_pages = [[issue(1), issue(2)]]
        self.api.fail[f"/repos/{REPO}/issues/1/pull_requests"] = http_error(404)
        self.api.fail[f"/repos/{REPO}/issues/2/pull_requests"] = RuntimeError("boom")
        puller = make_puller(self.td.name, include_prs=False)
        puller._get = self.api.get
        self.assertEqual(puller.pull(), 2)
        raw = Path(self.td.name) / "raw"
        self.assertEqual(read_json(raw / "links" / "1.json"), {"prs": [], "issues": []})
        self.assertEqual(read_json(raw / "links" / "2.json"), {"prs": [], "issues": []})

    def test_comments_404_record_empty(self):
        self.api.issue_pages = [[issue(1)]]
        self.api.fail[f"/repos/{REPO}/issues/1/comments"] = http_error(404)
        puller = make_puller(self.td.name, include_prs=False)
        puller._get = self.api.get
        self.assertEqual(puller.pull(), 1)
        self.assertEqual(read_json(Path(self.td.name) / "raw" / "comments" / "1.json"), [])

    def test_list_response_items_wrapper(self):
        """列表响应为 {"items": [...]} 时同样兼容。"""
        self.api.issue_pages = [{"items": [issue(1)]}]
        puller = make_puller(self.td.name, include_prs=False)
        puller._get = self.api.get
        self.assertEqual(puller.pull(), 1)

    def test_non_list_response_raises(self):
        self.api.issue_pages = [{"message": "gateway error"}]
        puller = make_puller(self.td.name, include_prs=False)
        puller._get = self.api.get
        with self.assertRaises(RuntimeError):
            puller.pull()
        cp_path = Path(self.td.name) / "cp.json"
        if cp_path.exists():  # 失败发生在首页：checkpoint 可能尚未创建
            self.assertIsNone(read_json(cp_path)["watermark"])


class TestGitcodePullIncremental(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.api = FakeApi()
        self.puller = make_puller(self.td.name)
        self.puller._get = self.api.get
        # 既有状态：水位线 2026-02-01，issue 1 已拉
        write_raw(self.td.name, "issues", 1, issue(1, updated="2026-02-01T00:00:00Z"))
        write_cp(self.td.name, {
            "watermark": "2026-02-01T00:00:00Z",
            "issues": {"1": "2026-02-01T00:00:00Z"},
            "prs": {},
        })

    def tearDown(self):
        self.td.cleanup()

    def test_window_pull_params_and_boundary(self):
        self.api.issue_pages = [[
            issue(2, updated="2026-03-01T00:00:00Z"),
            issue(1, updated="2026-02-01T00:00:00Z"),   # 未变 → 跳过
            issue(0, updated="2026-01-15T00:00:00Z"),   # 越过窗口下界 → 停
        ]]
        self.api.pr_pages = [[pr(10, updated="2026-02-15T00:00:00Z")]]
        n = self.puller.pull()
        self.assertEqual(n, 2)  # issue 2 + PR 10
        # 列表参数：sort=updated&direction=desc&since=窗口
        ic = self.api.list_calls("issues")[0][1]
        self.assertEqual((ic["sort"], ic["direction"], ic["since"]),
                         ("updated", "desc", "2026-02-01T00:00:00Z"))
        pc = self.api.list_calls("prs")[0][1]
        self.assertEqual((pc["sort"], pc["direction"], pc["since"]),
                         ("updated", "desc", "2026-02-01T00:00:00Z"))
        raw = Path(self.td.name) / "raw"
        self.assertTrue((raw / "issues" / "2.json").exists())
        self.assertTrue((raw / "prs" / "10.json").exists())
        self.assertFalse((raw / "issues" / "0.json").exists())  # 窗外不拉
        # issue 1 未变：不重拉（不调评论/关联）
        self.assertNotIn(f"{BASE}/repos/{REPO}/issues/1/comments",
                         [u for u, _ in self.api.calls])
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertEqual(cp["watermark"], "2026-03-01T00:00:00Z")
        self.assertEqual(cp["issues"]["2"], "2026-03-01T00:00:00Z")
        self.assertEqual(cp["prs"]["10"], "2026-02-15T00:00:00Z")

    def test_explicit_since_overrides_watermark(self):
        self.api.issue_pages = [[issue(2, updated="2026-02-25T00:00:00Z")]]
        self.puller.pull(since="2026-02-20T00:00:00Z")
        ic = self.api.list_calls("issues")[0][1]
        self.assertEqual(ic["since"], "2026-02-20T00:00:00Z")
        self.assertEqual(read_json(Path(self.td.name) / "cp.json")["watermark"],
                         "2026-02-25T00:00:00Z")

    def test_second_pull_is_idempotent(self):
        self.api.issue_pages = [[issue(2, updated="2026-03-01T00:00:00Z")]]
        self.api.pr_pages = []
        self.assertEqual(self.puller.pull(), 1)
        calls_after_first = len(self.api.calls)
        cp_after_first = read_json(Path(self.td.name) / "cp.json")
        # 第二轮：远端 updated_at 未变 → 全部跳过，不拉评论/关联
        self.assertEqual(self.puller.pull(), 0)
        new_calls = self.api.calls[calls_after_first:]
        self.assertTrue(all(
            u.endswith("/issues") or u.endswith("/pulls") for u, _ in new_calls),
            f"未变条目不应重拉：{new_calls}")
        self.assertEqual(read_json(Path(self.td.name) / "cp.json"), cp_after_first)

    def test_changed_item_refetched(self):
        self.api.issue_pages = [[issue(2, updated="2026-03-01T00:00:00Z")]]
        self.puller.pull()
        raw2 = Path(self.td.name) / "raw" / "issues" / "2.json"
        self.assertEqual(read_json(raw2)["body"], "body 2")
        # 远端变化（状态/正文/updated_at 更新）
        self.api.issue_pages = [[
            issue(2, updated="2026-03-05T00:00:00Z", body="changed body",
                  state="closed", closed_at="2026-03-05T00:00:00Z"),
            issue(1, updated="2026-02-01T00:00:00Z"),
        ]]
        self.api.comments[("issues", 2)] = [
            {"user": {"login": "dave"}, "created_at": "2026-03-04T00:00:00Z",
             "body": "new comment"}]
        self.assertEqual(self.puller.pull(), 1)  # 仅 issue 2 重拉
        self.assertEqual(read_json(raw2)["body"], "changed body")
        self.assertEqual(read_json(Path(self.td.name) / "raw" / "comments" / "2.json")[0]
                         ["body"], "new comment")
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertEqual(cp["issues"]["2"], "2026-03-05T00:00:00Z")
        self.assertEqual(cp["watermark"], "2026-03-05T00:00:00Z")

    def test_failure_does_not_advance_watermark_and_resumes(self):
        # 窗口：page1 issue 2（成功），page2 抛传输异常
        self.api.issue_pages = [
            [issue(2, updated="2026-03-01T00:00:00Z")],
            [issue(3, updated="2026-03-02T00:00:00Z")],
        ]
        puller = make_puller(self.td.name, per_page=1, include_prs=False)
        puller._get = self.api.get
        self.api.fail[("issues", 2)] = GitcodeUnreachable("boom")
        with self.assertRaises(GitcodeUnreachable):
            puller.pull()
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertEqual(cp["watermark"], "2026-02-01T00:00:00Z")  # 不推进
        self.assertEqual(cp["issues"]["2"], "2026-03-01T00:00:00Z")  # 已拉条目保留
        self.assertFalse((Path(self.td.name) / "raw" / "issues" / "3.json").exists())

        # 重跑：从窗口起点重试；issue 2 幂等跳过，只拉 issue 3
        self.api.fail.pop(("issues", 2))
        self.api.issue_pages = [
            [issue(2, updated="2026-03-01T00:00:00Z")],
            [issue(3, updated="2026-03-02T00:00:00Z")],
        ]
        before = len(self.api.calls)
        n = puller.pull()
        self.assertEqual(n, 1)
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertEqual(cp["watermark"], "2026-03-02T00:00:00Z")
        new_calls = self.api.calls[before:]
        self.assertNotIn(f"{BASE}/repos/{REPO}/issues/2/comments",
                         [u for u, _ in new_calls])
        self.assertIn(f"{BASE}/repos/{REPO}/issues/3/comments",
                      [u for u, _ in new_calls])

    def test_full_enumeration_failure_no_watermark(self):
        """无水位线时全量枚举中途失败：不建立水位线；重跑跳过已拉条目。"""
        td = tempfile.TemporaryDirectory()
        try:
            api = FakeApi()
            api.issue_pages = [[issue(1)], [issue(2)]]
            puller = make_puller(td.name, per_page=1, include_prs=False)
            puller._get = api.get
            api.fail[("issues", 2)] = GitcodeUnreachable("boom")
            with self.assertRaises(GitcodeUnreachable):
                puller.pull()
            cp = read_json(Path(td.name) / "cp.json")
            self.assertIsNone(cp["watermark"])
            self.assertEqual(cp["issues"], {"1": "2026-01-01T00:00:00Z"})
            api.fail.pop(("issues", 2))
            before = len(api.calls)
            self.assertEqual(puller.pull(), 1)
            cp = read_json(Path(td.name) / "cp.json")
            self.assertEqual(cp["watermark"], "2026-01-01T00:00:00Z")
            self.assertEqual(sorted(cp["issues"]), ["1", "2"])
            new_calls = api.calls[before:]
            self.assertNotIn(f"{BASE}/repos/{REPO}/issues/1/comments",
                             [u for u, _ in new_calls])
        finally:
            td.cleanup()

    def test_watermark_never_regresses(self):
        # 窗口里只有比现有水位线更旧的条目 → 水位线保持
        self.api.issue_pages = [[issue(1, updated="2026-02-01T00:00:00Z")]]
        self.puller.pull()
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertEqual(cp["watermark"], "2026-02-01T00:00:00Z")


class TestGitcodePullMissingAndNumbers(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.api = FakeApi()
        self.puller = make_puller(self.td.name)
        self.puller._get = self.api.get

    def tearDown(self):
        self.td.cleanup()

    def test_pull_missing_skips_existing(self):
        write_raw(self.td.name, "issues", 1, issue(1))
        write_cp(self.td.name, {"watermark": "2026-01-01T00:00:00Z",
                                "issues": {"1": "2026-01-01T00:00:00Z"}, "prs": {}})
        self.api.issue_pages = [[issue(1), issue(2)]]
        self.api.pr_pages = [[pr(10)]]
        self.api.links[("issues", 2)] = {"prs": [
            {"number": 10, "title": "fix", "state": "merged"}]}
        n = self.puller.pull_missing()
        self.assertEqual(n, 2)  # issue 2 + PR 10
        raw = Path(self.td.name) / "raw"
        self.assertTrue((raw / "issues" / "2.json").exists())
        self.assertTrue((raw / "prs" / "10.json").exists())
        self.assertTrue((raw / "links" / "2.json").exists())
        self.assertTrue((raw / "comments" / "2.json").exists())
        # 已有 issue 1 不重拉
        self.assertNotIn(f"{BASE}/repos/{REPO}/issues/1/comments",
                         [u for u, _ in self.api.calls])
        # 不依赖/不推进水位线
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertEqual(cp["watermark"], "2026-01-01T00:00:00Z")
        self.assertEqual(sorted(cp["issues"]), ["1", "2"])
        self.assertEqual(sorted(cp["prs"]), ["10"])
        # 列表请求不带 since
        for _, params in self.api.list_calls("issues"):
            self.assertNotIn("since", params)

    def test_pull_missing_does_not_create_watermark(self):
        self.api.issue_pages = [[issue(1)]]
        self.api.pr_pages = []
        n = self.puller.pull_missing()
        self.assertEqual(n, 1)
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertIsNone(cp["watermark"])
        self.assertEqual(cp["issues"], {"1": "2026-01-01T00:00:00Z"})

    def test_pull_missing_limit(self):
        self.api.issue_pages = [[issue(1), issue(2), issue(3)]]
        self.api.pr_pages = []
        self.assertEqual(self.puller.pull_missing(limit=2), 2)
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertEqual(sorted(cp["issues"]), ["1", "2"])

    def test_pull_numbers_pulls_then_issues_fallback(self):
        self.api.details[("prs", 20)] = pr(20, merged=True)
        self.api.details[("issues", 5)] = issue(5)
        self.api.links[("prs", 20)] = {"prs": [], "issues": [
            {"number": 5, "title": "issue 5", "state": "open"}]}
        self.api.comments[("issues", 5)] = [
            {"user": {"login": "eve"}, "created_at": "2026-01-06T00:00:00Z",
             "body": "comment"}]
        n = self.puller.pull_numbers([20, 5, 99])
        self.assertEqual(n, 2)  # 99 不存在（pulls/issues 均 404）
        raw = Path(self.td.name) / "raw"
        self.assertTrue((raw / "prs" / "20.json").exists())
        self.assertTrue((raw / "issues" / "5.json").exists())
        self.assertFalse((raw / "issues" / "99.json").exists())
        self.assertEqual(read_json(raw / "links" / "20.json")["issues"][0]["number"], 5)
        self.assertEqual(read_json(raw / "comments" / "5.json")[0]["body"], "comment")
        cp = read_json(Path(self.td.name) / "cp.json")
        self.assertIsNone(cp["watermark"])  # 定向补拉不推进水位线
        self.assertEqual(cp["prs"], {"20": "2026-01-01T00:00:00Z"})
        self.assertEqual(cp["issues"], {"5": "2026-01-01T00:00:00Z"})
        # 先试 /pulls/5 再回退 /issues/5
        urls = [u for u, _ in self.api.calls]
        self.assertIn(f"{BASE}/repos/{REPO}/pulls/5", urls)
        self.assertIn(f"{BASE}/repos/{REPO}/issues/5", urls)

    def test_pull_numbers_force_and_skip_existing(self):
        self.api.details[("issues", 5)] = issue(5)
        self.assertEqual(self.puller.pull_numbers([5]), 1)
        self.api.details[("issues", 5)] = issue(5, body="updated body")
        # 非 force：已有 → 跳过
        self.assertEqual(self.puller.pull_numbers([5]), 0)
        self.assertEqual(read_json(Path(self.td.name) / "raw" / "issues" / "5.json")
                         ["body"], "body 5")
        # force：强制覆盖
        self.assertEqual(self.puller.pull_numbers([5], force=True), 1)
        self.assertEqual(read_json(Path(self.td.name) / "raw" / "issues" / "5.json")
                         ["body"], "updated body")

    def test_pull_numbers_limit(self):
        self.api.details[("issues", 5)] = issue(5)
        self.api.details[("issues", 6)] = issue(6)
        self.assertEqual(self.puller.pull_numbers([5, 6], limit=1), 1)
        self.assertFalse((Path(self.td.name) / "raw" / "issues" / "6.json").exists())


# ============================================================================
# 4. recanonicalize / GitcodeSource
# ============================================================================

class TestRecanonicalizeAndSource(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.src = make_source(raw_dir=str(self.root / "raw"))

    def tearDown(self):
        self.td.cleanup()

    def _seed_raw(self):
        raw = self.root / "raw"
        for kind in ("issues", "prs", "comments", "links"):
            (raw / kind).mkdir(parents=True, exist_ok=True)
        (raw / "issues" / "7.json").write_text(json.dumps(issue(
            7, body="memcache 1.3.1\n### Your current environment\n- memcache 1.2.0",
            labels=[{"name": "v1.3.1"}])), encoding="utf-8")
        (raw / "prs" / "8.json").write_text(json.dumps(pr(8, body="fixes #7")),
                                            encoding="utf-8")
        (raw / "comments" / "7.json").write_text(json.dumps([
            {"user": {"login": "a"}, "created_at": "2026-01-02T00:00:00Z",
             "body": "me too"}]), encoding="utf-8")
        (raw / "links" / "7.json").write_text(json.dumps({"prs": [
            {"number": 8, "title": "fix", "state": "merged", "is_pr": True,
             "repo": REPO}], "issues": []}), encoding="utf-8")
        (raw / "links" / "8.json").write_text(json.dumps({"prs": [], "issues": [
            {"number": 7, "title": "issue 7", "state": "open", "is_pr": False,
             "repo": REPO}]}), encoding="utf-8")

    def test_recanonicalize_from_raw_deterministic(self):
        self._seed_raw()
        docs = recanonicalize(self.src, project_root=self.root)
        self.assertEqual(len(docs), 2)
        self.assertEqual([d.source_id for d in docs],
                         ["gitcode:Ascend-memcache:issue:7",
                          "gitcode:Ascend-memcache:pr:8"])
        issue_doc, pr_doc = docs
        self.assertEqual(issue_doc.version_span.min, "1.3.1")
        self.assertIn("me too", issue_doc.body)
        self.assertNotIn("Your current environment", issue_doc.body)
        self.assertEqual(issue_doc.extra["fixed_by"], [[REPO, 8]])
        self.assertEqual(issue_doc.extra["crossrefs"][0]["number"], 8)
        self.assertEqual(pr_doc.status, "merged")
        self.assertEqual(pr_doc.extra["fixes"], [[REPO, 7]])
        # 确定性：再跑一次 JSON 完全一致
        docs2 = recanonicalize(self.src, project_root=self.root)
        self.assertEqual([d.model_dump() for d in docs], [d.model_dump() for d in docs2])

    def test_recanonicalize_missing_comments_links(self):
        raw = self.root / "raw"
        (raw / "issues").mkdir(parents=True)
        (raw / "issues" / "1.json").write_text(json.dumps(issue(1)), encoding="utf-8")
        docs = recanonicalize(self.src, project_root=self.root)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].extra["comment_count"], 0)
        self.assertNotIn("crossrefs", docs[0].extra)

    def test_gitcode_source_registered_and_delegates(self):
        src = create_source(SourceCfg(id="memcache", type="gitcode", repo=REPO,
                                      token="fake-token"), self.root)
        self.assertIsInstance(src, GitcodeSource)
        self.assertEqual(src.type, "gitcode")
        # CONFIG_KEYS 列全 lead 要求的配置键
        required = {"repo", "api_base", "token", "token_env", "component", "per_page",
                    "max_issues", "issue_state", "include_prs", "fetch_comments",
                    "fetch_associations", "request_timeout_seconds", "max_retries",
                    "retry_backoff_seconds", "raw_dir", "checkpoint_file", "insecure"}
        self.assertTrue(required <= set(GitcodeSource.CONFIG_KEYS))
        seen = []
        with mock.patch.object(
                src.puller, "pull",
                side_effect=lambda **kw: seen.append(
                    {**kw, "max_issues": src.puller.max_issues}) or 1):
            src.pull(limit=10)
            src.pull_incremental(limit=20, since="2026-08-20T00:00:00Z")
            src.pull_missing(limit=30)
            src.pull_numbers([20115], force=True, limit=40)
        self.assertEqual(seen[0], {"since": None, "max_issues": 10})
        self.assertEqual(seen[1], {"since": "2026-08-20T00:00:00Z", "max_issues": 20})
        self.assertEqual(seen[2], {"missing": True, "max_issues": 30})
        self.assertEqual(seen[3], {"numbers": [20115], "force_numbers": True,
                                   "max_issues": 40})

    def test_gitcode_source_canonicalize_delegates(self):
        self._seed_raw()
        src = create_source(self.src, self.root)
        docs = src.canonicalize()
        self.assertEqual([d.source_id for d in docs],
                         ["gitcode:Ascend-memcache:issue:7",
                          "gitcode:Ascend-memcache:pr:8"])

    def test_gitcode_source_defaults(self):
        src = create_source(SourceCfg(id="gc", type="gitcode"), self.root)
        self.assertEqual(src.puller.repo, "Ascend/memcache")
        self.assertEqual(src.puller.component, "memcache")
        self.assertEqual(src.raw_dir.name, "gc")

    def test_paths_honor_data_root_and_defaults(self):
        """app_cfg 透传：VLLM_KB_DATA_ROOT 对 gitcode 源同样生效；默认按 source.id 分目录。"""
        data_root = self.root / "data_root"
        old = os.environ.get("VLLM_KB_DATA_ROOT")
        os.environ["VLLM_KB_DATA_ROOT"] = str(data_root)
        try:
            src = make_source(id="memcache", raw_dir="data/raw/gc",
                              checkpoint_file="data/checkpoints/gc.json")
            cfg = AppConfig.model_validate({"sources": [dict(src)]})
            puller = GitcodePuller(src, PROJECT_ROOT, app_cfg=cfg)
            self.assertEqual(puller.raw_dir, data_root / "raw" / "gc")
            self.assertEqual(puller.checkpoint_path,
                             data_root / "checkpoints" / "gc.json")
            # 默认路径：data/raw/{id}、data/checkpoints/{id}.json
            default_src = make_source(id="gc2", raw_dir=None,
                                      checkpoint_file=None)
            p2 = GitcodePuller(default_src, PROJECT_ROOT, app_cfg=cfg)
            self.assertEqual(p2.raw_dir, data_root / "raw" / "gc2")
            self.assertEqual(p2.checkpoint_path,
                             data_root / "checkpoints" / "gc2.json")
            # GitcodeSource 同样透传 app_cfg
            src_obj = create_source(make_source(id="gc3"), self.root, app_cfg=cfg)
            self.assertEqual(src_obj.raw_dir, data_root / "raw" / "gc3")
        finally:
            if old is None:
                os.environ.pop("VLLM_KB_DATA_ROOT", None)
            else:
                os.environ["VLLM_KB_DATA_ROOT"] = old


# ============================================================================
# 5. components / confidence
# ============================================================================

class TestComponentsMultiProject(unittest.TestCase):
    def test_components_list_contains_new(self):
        for name in ("mooncake", "memcache", "memfabric"):
            self.assertIn(name, COMPONENTS)

    def test_default_component_for_repo_new_and_old(self):
        self.assertEqual(default_component_for_repo("kvcache-ai/Mooncake"), "mooncake")
        self.assertEqual(default_component_for_repo("Ascend/memcache"), "memcache")
        self.assertEqual(default_component_for_repo("Ascend/memfabric_hybrid"), "memfabric")
        self.assertEqual(default_component_for_repo("Ascend/pytorch"), "pytorch-ascend")
        self.assertEqual(default_component_for_repo("Ascend/op-plugin"), "pytorch-ascend")
        self.assertEqual(default_component_for_repo("cann/hccl"), "cann")
        self.assertEqual(default_component_for_repo("cann/ops-nn"), "cann")
        # 旧映射保持不变
        self.assertEqual(default_component_for_repo("vllm-project/vllm"), "vllm")
        self.assertEqual(default_component_for_repo("vllm-project/vllm-ascend"), "vllm-ascend")
        self.assertEqual(default_component_for_repo("pytorch/pytorch"), "pytorch")
        self.assertEqual(default_component_for_repo("Ascend/pytorch-ascend"), "pytorch-ascend")
        self.assertEqual(default_component_for_repo("some/cann-extra"), "cann")

    def test_extract_component_versions_new(self):
        out = extract_component_versions(
            "mooncake 0.3.14.post1, memcache 1.3.1, memfabric 1.3.1, "
            "CANN 9.3.0.P253, torch_npu 2.6.0.post1")
        self.assertEqual(out.get("mooncake"), "0.3.14.post1")
        self.assertEqual(out.get("memcache"), "1.3.1")
        self.assertEqual(out.get("memfabric"), "1.3.1")
        self.assertEqual(out.get("cann"), "9.3.0.P253")
        self.assertEqual(out.get("pytorch-ascend"), "2.6.0.post1")
        # pip 包名 / 别名
        out2 = extract_component_versions(
            "mooncake-transfer-engine-npu===0.3.14.post1; memcache_hybrid 1.3.1")
        self.assertEqual(out2.get("mooncake"), "0.3.14.post1")
        self.assertEqual(out2.get("memcache"), "1.3.1")
        # 旧行为保持
        self.assertEqual(extract_component_versions("CANN 8.1.RC2").get("cann"), "8.1.RC2")
        self.assertEqual(extract_component_versions("vllm-ascend version: 0.18.0").get("vllm-ascend"),
                         "0.18.0")


class TestGitcodeConfidence(unittest.TestCase):
    def test_same_rules_as_github(self):
        self.assertEqual(reliability_score("gitcode_issue", "open", None), 0.4)
        self.assertEqual(
            reliability_score("gitcode_issue", "closed", "2026-01-01T00:00:00Z"), 0.6)
        self.assertEqual(reliability_score("gitcode_pr", "merged", None), 0.9)
        # 反馈类降权同 GitHub
        base = reliability_score("gitcode_issue", "open", None)
        self.assertEqual(reliability_score("gitcode_issue", "open", None, kind="bug"), base)
        self.assertLess(reliability_score("gitcode_issue", "open", None, kind="doc"), base)
        # 与 github 同类完全一致
        for st in ("github_issue", "gitcode_issue"):
            self.assertEqual(reliability_score(st, "open", None), 0.4)
            self.assertEqual(reliability_score(st, "closed", "2026-01-01T00:00:00Z"), 0.6)
        for st in ("github_pr", "gitcode_pr"):
            self.assertEqual(reliability_score(st, "merged", None), 0.9)


# ============================================================================
# 6. graph：gitcode 节点 / 边 / host
# ============================================================================

GITCODE_CANONICAL = [
    {
        "source_type": "gitcode_issue",
        "source_id": "gitcode:Ascend-memcache:issue:10",
        "url": "https://gitcode.com/Ascend/memcache/issues/10",
        "title": "[Bug]: memcache OOM",
        "body": "memcache 1.3.1 OOM; fixed by #20",
        "status": "closed",
        "created_at": "2026-01-01T00:00:00Z",
        "resolved_at": "2026-01-16T00:00:00Z",
        "extra": {
            "repo": "Ascend/memcache", "github_number": 10, "gitcode_number": 10,
            "repo_id": "memcache", "merged": False, "merged_at": None,
            "fixed_by": [["Ascend/memcache", 20]],
            "crossrefs": [
                {"repo": "Ascend/memcache", "number": 21, "is_pr": True,
                 "title": "related pr", "state": "closed"},
                {"repo": "Ascend/memfabric_hybrid", "number": 30, "is_pr": False,
                 "title": "cross-repo issue", "state": "open"},
                # 跨平台引用：带 host=github
                {"repo": "vllm-project/vllm", "number": 1, "is_pr": False,
                 "title": "upstream issue", "state": "open", "host": "github"},
            ],
        },
        "version_span": {"min": "1.3.1"},
    },
    {
        "source_type": "gitcode_pr",
        "source_id": "gitcode:Ascend-memcache:pr:20",
        "url": "https://gitcode.com/Ascend/memcache/pull/20",
        "title": "[Fix]: memcache OOM",
        "body": "Fixes #10",
        "status": "merged",
        "created_at": "2026-01-10T00:00:00Z",
        "resolved_at": "2026-01-15T00:00:00Z",
        "extra": {
            "repo": "Ascend/memcache", "github_number": 20, "gitcode_number": 20,
            "repo_id": "memcache", "merged": True, "merged_at": "2026-01-15T00:00:00Z",
            "fixes": [["Ascend/memcache", 10]],
        },
        "version_span": {"min": "1.3.1"},
    },
    {
        "source_type": "gitcode_pr",
        "source_id": "gitcode:Ascend-memcache:pr:21",
        "url": "https://gitcode.com/Ascend/memcache/pull/21",
        "title": "[Fix]: related",
        "body": "tracked by #10",
        "status": "closed",
        "extra": {
            "repo": "Ascend/memcache", "github_number": 21, "gitcode_number": 21,
            "repo_id": "memcache", "merged": False, "merged_at": None,
        },
    },
    {
        "source_type": "gitcode_issue",
        "source_id": "gitcode:Ascend-memfabric_hybrid:issue:30",
        "url": "https://gitcode.com/Ascend/memfabric_hybrid/issues/30",
        "title": "[Bug]: memfabric issue",
        "body": "memfabric 1.3.1",
        "status": "open",
        "extra": {
            "repo": "Ascend/memfabric_hybrid", "github_number": 30,
            "gitcode_number": 30, "repo_id": "memfabric",
            "merged": False, "merged_at": None,
        },
        "version_span": {"min": "1.3.1"},
    },
    {
        "source_type": "github_issue",
        "source_id": "github:vllm-project-vllm:issue:1",
        "url": "https://github.com/vllm-project/vllm/issues/1",
        "title": "upstream issue",
        "body": "upstream body",
        "status": "open",
        "extra": {"repo": "vllm-project/vllm", "github_number": 1,
                  "merged": False, "merged_at": None},
    },
]


class TestGitcodeGraph(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.canonical = Path(self.td.name) / "canonical.jsonl"
        with self.canonical.open("w", encoding="utf-8") as f:
            for doc in GITCODE_CANONICAL:
                f.write(json.dumps(doc, ensure_ascii=True) + "\n")
        self.builder = GraphBuilder(Path(self.td.name) / "graph")
        self.builder.create_schema()
        self.cal = {"Ascend/memcache": [
            ReleaseInfo(tag="v1.3.0", date="2026-01-05T00:00:00Z", kind="release"),
            ReleaseInfo(tag="v1.3.1", date="2026-02-01T00:00:00Z", kind="release"),
        ]}
        self.builder.build_from_canonical(self.canonical, calendars=self.cal)

    def tearDown(self):
        self.builder.close()
        self.td.cleanup()

    def test_doc_id_host(self):
        self.assertEqual(_doc_id("Ascend/memcache", "issue", 10),
                         "github:Ascend-memcache:issue:10")
        self.assertEqual(_doc_id("Ascend/memcache", "issue", 10, host="gitcode"),
                         "gitcode:Ascend-memcache:issue:10")
        self.assertEqual(_doc_id("vllm-project/vllm", "pr", 2, host="github"),
                         "github:vllm-project-vllm:pr:2")

    def test_gitcode_nodes(self):
        s = self.builder.stats()
        self.assertEqual(s.nodes["Issue"], 3)  # 2 gitcode + 1 github
        self.assertEqual(s.nodes["PR"], 2)
        rows = self.builder.query(
            "MATCH (i:Issue {id:'gitcode:Ascend-memcache:issue:10'}) "
            "RETURN i.repo, i.number, i.status, i.resolved_at")
        self.assertEqual(rows, [["Ascend/memcache", 10, "closed",
                                 "2026-01-16T00:00:00Z"]])
        rows = self.builder.query(
            "MATCH (p:PR {id:'gitcode:Ascend-memcache:pr:20'}) "
            "RETURN p.repo, p.number, p.status, p.merged_at")
        self.assertEqual(rows, [["Ascend/memcache", 20, "merged",
                                 "2026-01-15T00:00:00Z"]])
        # gitcode 文档不进通用 Doc 表
        self.assertEqual(s.nodes.get("Doc", 0), 0)

    def test_gitcode_fixes_edges(self):
        rows = self.builder.query(
            "MATCH (p:PR)-[:FIXES]->(i:Issue) RETURN p.id, i.id")
        self.assertEqual(rows, [[
            "gitcode:Ascend-memcache:pr:20",
            "gitcode:Ascend-memcache:issue:10"]])
        self.assertEqual(self.builder.stats().rels["FIXES"], 1)

    def test_gitcode_references_edges_and_host(self):
        rows = self.builder.query(
            "MATCH (a)-[:REFERENCES]->(b) RETURN a.id, b.id")
        self.assertEqual(set(map(tuple, rows)), {
            ("gitcode:Ascend-memcache:pr:21", "gitcode:Ascend-memcache:issue:10"),
            ("gitcode:Ascend-memfabric_hybrid:issue:30",
             "gitcode:Ascend-memcache:issue:10"),
            ("github:vllm-project-vllm:issue:1", "gitcode:Ascend-memcache:issue:10"),
        })
        self.assertEqual(self.builder.stats().rels["REFERENCES"], 3)

    def test_gitcode_merged_in(self):
        rows = self.builder.query(
            "MATCH (p:PR)-[:MERGED_IN]->(r:Release) RETURN p.id, r.id, r.tag, r.repo")
        self.assertEqual(rows, [[
            "gitcode:Ascend-memcache:pr:20", "Ascend/memcache:v1.3.1",
            "v1.3.1", "Ascend/memcache"]])

    def test_chain_issue_and_fixes_pr(self):
        r = self.builder.chain_issue("gitcode:Ascend-memcache:issue:10")
        self.assertTrue(r["found"])
        self.assertEqual(r["repo"], "Ascend/memcache")
        self.assertEqual(len(r["fixes"]), 1)
        self.assertEqual(r["fixes"][0]["pr_id"], "gitcode:Ascend-memcache:pr:20")
        self.assertEqual(r["fixes"][0]["release_tag"], "v1.3.1")
        self.assertTrue(r["released"])
        rel = {x["doc_id"] for x in r["related"]}
        self.assertEqual(rel, {"gitcode:Ascend-memcache:pr:21",
                               "gitcode:Ascend-memfabric_hybrid:issue:30",
                               "github:vllm-project-vllm:issue:1"})
        pr = self.builder.fixes_pr("gitcode:Ascend-memcache:pr:20")
        self.assertTrue(pr["found"])
        self.assertEqual(pr["fixes"][0]["issue_id"], "gitcode:Ascend-memcache:issue:10")
        self.assertEqual([x["tag"] for x in pr["releases"]], ["v1.3.1"])

    def test_extract_doc_relations_merges_extra_fixes(self):
        ex = extract_doc_relations(
            "gitcode:Ascend-memcache:pr:20", "Ascend/memcache", 20, "gitcode_pr",
            "Fixes #10", extra={"fixes": [["Ascend/memcache", 10], ["Ascend/memcache", 11]]})
        self.assertEqual(ex.fixes, [("Ascend/memcache", 10), ("Ascend/memcache", 11)])
        ex2 = extract_doc_relations(
            "gitcode:Ascend-memcache:issue:10", "Ascend/memcache", 10, "gitcode_issue",
            "no refs here", extra={"fixed_by": [["Ascend/memcache", 20]]})
        self.assertEqual(ex2.fixed_by, [("Ascend/memcache", 20)])
        # 无 extra 时旧行为不变
        ex3 = extract_doc_relations(
            "github:vllm-project-vllm-ascend:issue:1", "vllm-project/vllm-ascend",
            1, "github_issue", "fixed by #2")
        self.assertEqual(ex3.fixed_by, [("vllm-project/vllm-ascend", 2)])


# ============================================================================
# 7. release calendar：GitCode /tags
# ============================================================================

class TestGitcodeReleaseCalendar(unittest.TestCase):
    def setUp(self):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import build_release_calendar as brc

        self.brc = brc
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    @staticmethod
    def _resp(data, status=200):
        r = mock.MagicMock()
        r.status_code = status
        r.text = json.dumps(data, ensure_ascii=False)
        r.json.return_value = data
        return r

    def test_fetch_tags_parses_commit_date(self):
        session = mock.MagicMock()
        session.get.return_value = self._resp([
            {"name": "v1.3.1", "commit": {"sha": "b" * 40,
                                          "date": "2026-02-01T10:00:00Z"}},
            {"name": "v1.3.0", "commit": {"sha": "a" * 40,
                                          "date": "2026-01-05T10:00:00Z"}},
            {"name": "v1.3.1rc1", "commit": {"sha": "c" * 40,
                                             "date": "2026-01-20T10:00:00Z"}},
        ])
        with mock.patch("vllm_kb.net.get_session", return_value=session):
            tags = self.brc.fetch_tags("Ascend/memcache", token="tok-1")
        self.assertEqual([t["tag"] for t in tags], ["v1.3.1", "v1.3.1rc1", "v1.3.0"])
        self.assertEqual(tags[0]["date"], "2026-02-01T10:00:00Z")
        self.assertFalse(tags[0]["prerelease"])
        self.assertTrue(tags[1]["prerelease"])
        url = session.get.call_args.args[0]
        self.assertEqual(url, f"{BASE}/repos/Ascend/memcache/tags?per_page=100&page=1")
        self.assertEqual(session.get.call_args.kwargs["headers"]["Authorization"],
                         "Bearer tok-1")

    def test_fetch_tags_paginates(self):
        page1 = [{"name": f"v1.0.{i}", "commit": {"date": "2026-01-01T00:00:00Z"}}
                 for i in range(100)]
        page2 = [{"name": "v1.3.1", "commit": {"date": "2026-02-01T00:00:00Z"}}]
        session = mock.MagicMock()
        session.get.side_effect = [self._resp(page1), self._resp(page2)]
        with mock.patch("vllm_kb.net.get_session", return_value=session):
            tags = self.brc.fetch_tags("Ascend/memcache")
        self.assertEqual(len(tags), 101)
        self.assertEqual(session.get.call_count, 2)
        self.assertIn("page=2", session.get.call_args.args[0])

    def test_fetch_tags_failure_raises_calendar_error(self):
        session = mock.MagicMock()
        session.get.return_value = self._resp({"message": "rate limit"}, status=429)
        with mock.patch("vllm_kb.net.get_session", return_value=session):
            with self.assertRaises(self.brc.CalendarFetchError) as cm:
                self.brc.fetch_tags("Ascend/memcache")
        self.assertEqual(cm.exception.page, 1)
        self.assertIn("429", str(cm.exception))

    def test_fetch_tags_non_list_body_raises(self):
        session = mock.MagicMock()
        session.get.return_value = self._resp({"message": "unexpected gateway body"})
        with mock.patch("vllm_kb.net.get_session", return_value=session):
            with self.assertRaises(self.brc.CalendarFetchError) as cm:
                self.brc.fetch_tags("Ascend/memcache")
        self.assertIn("不是 tag 列表", str(cm.exception))

    def test_build_calendar_gitcode(self):
        with mock.patch.object(self.brc, "fetch_tags", return_value=[
            {"tag": "v1.3.1", "date": "2026-02-01T00:00:00Z", "prerelease": False},
            {"tag": "v1.3.1rc1", "date": "2026-01-20T00:00:00Z", "prerelease": True},
            {"tag": "v0.3.14.post1", "date": "2026-01-10T00:00:00Z", "prerelease": True},
        ]) as ft:
            cal = self.brc.build_calendar("Ascend/memcache", host="gitcode",
                                          gitcode_token="tok")
        self.assertEqual(cal["repo"], "Ascend/memcache")
        self.assertEqual([r["kind"] for r in cal["releases"]],
                         ["release", "rc", "pre"])
        self.assertEqual(ft.call_args.kwargs["token"], "tok")
        self.assertEqual(ft.call_args.args[0], "Ascend/memcache")

    def test_plan_jobs_source_and_auto_detect(self):
        cfg = AppConfig.model_validate({
            "sources": [
                {"id": "vllm-ascend", "type": "github",
                 "repo": "vllm-project/vllm-ascend"},
                {"id": "memcache", "type": "gitcode", "repo": "Ascend/memcache"},
                {"id": "cann/hccl", "type": "gitcode", "repo": "cann/hccl"},
                {"id": "md", "type": "markdown", "path": "x"},
            ],
            "code": {"repos": [
                {"id": "mooncake", "host": "github", "repo": "kvcache-ai/Mooncake"},
                {"id": "memfabric", "host": "gitcode",
                 "repo": "Ascend/memfabric_hybrid"},
            ]},
            "embedding": {"provider": "echo"},
        })
        # --source 指定 gitcode 来源
        jobs = self.brc.plan_jobs(cfg, source="memcache")
        self.assertEqual(jobs, [("Ascend/memcache", "gitcode", "memcache")])
        # --repo 自动识别 config 中 gitcode 源
        jobs = self.brc.plan_jobs(cfg, repo="Ascend/memcache")
        self.assertEqual(jobs, [("Ascend/memcache", "gitcode", "memcache")])
        # code.repos 声明 host=gitcode（无 source）
        jobs = self.brc.plan_jobs(cfg, repo="Ascend/memfabric_hybrid")
        self.assertEqual(jobs, [("Ascend/memfabric_hybrid", "gitcode", None)])
        # 默认 repo（cfg.code.repo 默认 vllm-ascend，未配 source → github 兜底）
        jobs = self.brc.plan_jobs(cfg)
        self.assertEqual(jobs, [("vllm-project/vllm-ascend", "github", "vllm-ascend")])
        # --all-repos 覆盖 github + gitcode 源 + code.repos
        jobs = self.brc.plan_jobs(cfg, all_repos=True)
        self.assertEqual(jobs, [
            ("vllm-project/vllm-ascend", "github", "vllm-ascend"),
            ("Ascend/memcache", "gitcode", "memcache"),
            ("cann/hccl", "gitcode", "cann/hccl"),
            ("kvcache-ai/Mooncake", "github", None),
            ("Ascend/memfabric_hybrid", "gitcode", None),
        ])
        # 未知 source / 非 github|gitcode 来源
        with self.assertRaises(ValueError):
            self.brc.plan_jobs(cfg, source="nope")
        with self.assertRaises(ValueError):
            self.brc.plan_jobs(cfg, source="md")

    def test_plan_jobs_all_repos_fallback_legacy(self):
        cfg = AppConfig.model_validate({"embedding": {"provider": "echo"}})
        self.assertEqual(self.brc.plan_jobs(cfg, all_repos=True), [
            ("vllm-project/vllm-ascend", "github", None),
            ("vllm-project/vllm", "github", None),
        ])
        # config 未声明时的组织兜底：Ascend/、cann/ 按 GitCode，其余按 GitHub
        self.assertEqual(self.brc.plan_jobs(cfg, repo="Ascend/memcache"),
                         [("Ascend/memcache", "gitcode", None)])
        self.assertEqual(self.brc.plan_jobs(cfg, repo="cann/hccl"),
                         [("cann/hccl", "gitcode", None)])
        self.assertEqual(self.brc.plan_jobs(cfg, repo="vllm-project/vllm"),
                         [("vllm-project/vllm", "github", None)])

    def test_gitcode_token_resolution(self):
        cfg = AppConfig.model_validate({
            "sources": [
                {"id": "memcache", "type": "gitcode", "repo": "Ascend/memcache",
                 "token": "tok-src", "token_env": "GC_T"},
            ],
            "embedding": {"provider": "echo"},
        })
        with mock.patch.dict(os.environ, {"GC_T": "tok-env", "GITCODE_TOKEN": "tok-global"},
                             clear=False):
            self.assertEqual(self.brc._gitcode_token(cfg, "Ascend/memcache"), "tok-src")
            self.assertEqual(self.brc._gitcode_token(cfg, "unknown/repo"), "tok-global")
        cfg2 = AppConfig.model_validate({
            "sources": [{"id": "m", "type": "gitcode", "repo": "Ascend/memcache",
                         "token": "", "token_env": "GC_T"}],
            "embedding": {"provider": "echo"},
        })
        with mock.patch.dict(os.environ, {"GC_T": "tok-env"}, clear=False):
            self.assertEqual(self.brc._gitcode_token(cfg2, "Ascend/memcache"), "tok-env")

    def test_main_failure_preserves_existing_calendar(self):
        """GitCode tags 拉取失败 → 保留旧日历、退出码 1。"""
        data_root = self.root / "data"
        cal_dir = data_root / "compatibility"
        cal_dir.mkdir(parents=True)
        old_path = cal_dir / "release_calendar.Ascend-memcache.json"
        old = {"generated_at": "x", "repo": "Ascend/memcache",
               "releases": [{"tag": "v1.2.0", "date": "2025-12-01T00:00:00Z",
                             "prerelease": False, "kind": "release"}]}
        old_path.write_text(json.dumps(old), encoding="utf-8")
        cfg_path = self.root / "config.json"
        cfg_path.write_text(json.dumps({
            "sources": [{"id": "memcache", "type": "gitcode",
                         "repo": "Ascend/memcache"}],
            "embedding": {"provider": "echo"},
        }), encoding="utf-8")
        err = self.brc.CalendarFetchError(
            "Ascend/memcache", 1, RuntimeError("HTTP 500"), [])
        with mock.patch.dict(os.environ, {"VLLM_KB_DATA_ROOT": str(data_root)}, clear=False):
            with mock.patch.object(self.brc, "fetch_tags", side_effect=err):
                with mock.patch("sys.argv", ["build_release_calendar.py",
                                             "--config", str(cfg_path),
                                             "--source", "memcache"]):
                    with self.assertRaises(SystemExit) as cm:
                        self.brc.main()
        self.assertEqual(cm.exception.code, 1)
        self.assertEqual(read_json(old_path), old)

    def test_main_gitcode_success_writes_calendar(self):
        data_root = self.root / "data2"
        cfg_path = self.root / "config2.json"
        cfg_path.write_text(json.dumps({
            "sources": [{"id": "memcache", "type": "gitcode",
                         "repo": "Ascend/memcache"}],
            "embedding": {"provider": "echo"},
        }), encoding="utf-8")
        tags = [{"tag": "v1.3.1", "date": "2026-02-01T00:00:00Z", "prerelease": False}]
        with mock.patch.dict(os.environ, {"VLLM_KB_DATA_ROOT": str(data_root)}, clear=False):
            with mock.patch.object(self.brc, "fetch_tags", return_value=tags):
                with mock.patch("sys.argv", ["build_release_calendar.py",
                                             "--config", str(cfg_path),
                                             "--source", "memcache"]):
                    self.brc.main()
        out = data_root / "compatibility" / "release_calendar.Ascend-memcache.json"
        cal = read_json(out)
        self.assertEqual(cal["repo"], "Ascend/memcache")
        self.assertEqual(cal["releases"][0]["tag"], "v1.3.1")
        self.assertEqual(cal["releases"][0]["kind"], "release")


if __name__ == "__main__":
    unittest.main()
