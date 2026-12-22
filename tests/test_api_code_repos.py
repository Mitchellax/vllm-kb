"""多仓 API 测试（不触网）：动态白名单 / /code/versions 日期+branches / search·file·diff 带
version+commit+date / _split_repo_version 支持 cann/hccl: / repo=all 动态覆盖配置仓。

不依赖真实 config.json/data：用临时 code_root 构造 profile 快照 + meta（复用
scripts/build_repo_snapshots.write_version_meta，与构建脚本写出的结构一致）。
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_repo_snapshots as brs  # noqa: E402

from vllm_kb.code_index import VersionedCode  # noqa: E402
from vllm_kb.config import AppConfig  # noqa: E402

REPOS = [
    {
        "id": "mooncake", "host": "github", "repo": "kvcache-ai/Mooncake",
        "component": "mooncake", "min_version": "v0.3.8.post1",
        "index_dirs": ["mooncake"], "exclude_dirs": ["tests"],
        "extensions": [".py", ".cpp", ".h"],
    },
    {
        "id": "cann/hccl", "host": "gitcode", "repo": "cann/hccl",
        "component": "hccl", "min_version": "v1.0.0",
        "index_dirs": ["src"], "exclude_dirs": ["tests"],
        "extensions": [".cpp", ".h"],
    },
]


def make_cfg(tmp: Path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "project": {"name": "test", "data_root": "data"},
            "embedding": {"provider": "echo", "dimensions": 64},
            "storage": {
                "vector_backend": "python",
                "lancedb_path": str(tmp / "vec.json"),
                "sqlite_path": str(tmp / "kb.sqlite3"),
                "canonical_file": str(tmp / "canonical.jsonl"),
                "code_root": str(tmp / "code"),
            },
            "code": {"repo": "vllm-project/vllm-ascend", "versions": [], "repos": REPOS},
        }
    )


def write_meta(code: VersionedCode, profile, version: str, **fields) -> None:
    meta = {
        "version": version,
        "repo": profile.id,
        "repo_slug": profile.repo,
        "host": profile.host,
    }
    meta.update(fields)
    brs.write_version_meta(code, profile, version, meta)


def write_mooncake_snapshot(code: VersionedCode, version: str, wrapper: str,
                            marker: str) -> None:
    snap = code.snapshots_dir / version / wrapper
    (snap / "mooncake").mkdir(parents=True, exist_ok=True)
    (snap / "mooncake" / "foo.py").write_text(
        "def mooncake_fn():\n"
        f"    return '{marker}'\n", encoding="utf-8")
    (snap / "mooncake" / "bar.h").write_text(
        "#define MOONCAKE_H_MAGIC 1\n"
        "int mooncake_helper() { return 1; }\n", encoding="utf-8")
    (snap / "tests").mkdir(parents=True, exist_ok=True)
    (snap / "tests" / "test_x.py").write_text(
        "def test_should_not_index():\n    pass\n", encoding="utf-8")


def write_hccl_snapshot(code: VersionedCode, version: str, wrapper: str,
                        marker: str) -> None:
    snap = code.snapshots_dir / version / wrapper
    (snap / "src").mkdir(parents=True, exist_ok=True)
    (snap / "src" / "foo.cpp").write_text(
        f"void hccl_tag() {{ /* {marker} */ }}\n", encoding="utf-8")
    (snap / "src" / "bar.h").write_text(
        "#define HCCL_H_MAGIC 1\n"
        "int hccl_helper() { return 1; }\n", encoding="utf-8")
    (snap / "tests").mkdir(parents=True, exist_ok=True)
    (snap / "tests" / "test_x.cpp").write_text(
        "void test_should_not_index() { /* HCCL_OLD_MAGIC */ }\n", encoding="utf-8")


@unittest.skipUnless(
    __import__("importlib").util.find_spec("fastapi"),
    "fastapi 未安装（pip install fastapi uvicorn）",
)
class TestApiCodeRepos(unittest.TestCase):
    def setUp(self):
        import os

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from vllm_kb import api_code

        self._old_key = os.environ.get("EMBEDDING_API_KEY")
        self._old_gh = os.environ.get("GITHUB_TOKEN")
        os.environ["EMBEDDING_API_KEY"] = "dummy-for-test"
        os.environ["GITHUB_TOKEN"] = "dummy-for-test"

        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.profiles = {p.id: p for p in self.cfg.code.repos}

        # mooncake：v0.3.9（tag，release 日 2026-05-01）+ main（HEAD 日 2026-06-01）
        mc = VersionedCode(self.cfg, repo="mooncake")
        write_mooncake_snapshot(mc, "v0.3.9", "Mooncake-v0.3.9", "MOONCAKE_OLD_MAGIC")
        write_mooncake_snapshot(mc, "main", "Mooncake-main", "MOONCAKE_NEW_MAGIC")
        write_meta(mc, self.profiles["mooncake"], "v0.3.9",
                   ref="v0.3.9", ref_type="tag", commit="c" * 40,
                   commit_date="2026-04-01T00:00:00Z", tag_date="2026-04-01T00:00:00Z",
                   release_date="2026-05-01T00:00:00Z", date="2026-05-01",
                   fetched_at="2026-06-01T00:00:00Z")
        write_meta(mc, self.profiles["mooncake"], "main",
                   ref="main", branch="main", ref_type="branch", is_default=True,
                   commit="m" * 40, commit_date="2026-06-01T12:00:00Z",
                   date="2026-06-01", fetched_at="2026-06-02T00:00:00Z",
                   snapshot="main")
        mc.build_index_for_version("v0.3.9")
        mc.build_index_for_version("main")

        # cann/hccl：v1.0.0 + main（默认分支 master）
        hc = VersionedCode(self.cfg, repo="cann/hccl")
        write_hccl_snapshot(hc, "v1.0.0", "hccl-v1.0.0", "HCCL_OLD_MAGIC")
        write_hccl_snapshot(hc, "main", "hccl-main", "HCCL_NEW_MAGIC")
        write_meta(hc, self.profiles["cann/hccl"], "v1.0.0",
                   ref="v1.0.0", ref_type="tag", commit="d" * 40,
                   commit_date="2026-03-01T00:00:00Z", tag_date="2026-03-01T00:00:00Z",
                   date="2026-03-01", fetched_at="2026-06-01T00:00:00Z")
        write_meta(hc, self.profiles["cann/hccl"], "main",
                   ref="master", branch="master", ref_type="branch", is_default=True,
                   commit="e" * 40, commit_date="2026-06-02T00:00:00Z",
                   date="2026-06-02", fetched_at="2026-06-02T00:00:00Z",
                   snapshot="main")
        hc.build_index_for_version("v1.0.0")
        hc.build_index_for_version("main")

        app = FastAPI()
        api_code.register(app, SimpleNamespace(cfg=self.cfg))
        self.client = TestClient(app)

    def tearDown(self):
        import os

        for name, old in (("EMBEDDING_API_KEY", self._old_key),
                          ("GITHUB_TOKEN", self._old_gh)):
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old
        self.tmp.cleanup()

    # ---- /code/versions ----

    def test_versions_profile_has_dates_branches_main(self):
        r = self.client.get("/code/versions", params={"repo": "mooncake"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["repo"], "mooncake")
        # 旧字段 versions 仍是字符串列表（兼容 client/旧测试），main 可包含
        self.assertEqual(body["versions"], ["v0.3.9", "main"])
        details = {d["version"]: d for d in body["version_details"]}
        self.assertEqual(details["v0.3.9"]["date"], "2026-05-01")
        self.assertEqual(details["v0.3.9"]["commit"], "c" * 40)
        self.assertEqual(details["main"]["date"], "2026-06-01")
        self.assertEqual(details["main"]["commit"], "m" * 40)
        self.assertEqual(body["branches"], [{
            "name": "main", "commit": "m" * 40,
            "commit_date": "2026-06-01T12:00:00Z", "is_default": True,
        }])
        self.assertEqual(body["main"]["ref"], "main")
        self.assertEqual(body["main"]["date"], "2026-06-01")
        self.assertEqual(body["main"]["commit"], "m" * 40)
        self.assertEqual(body["meta"]["repo"], "mooncake")

    def test_versions_cann_hccl_slash_id_and_master_branch(self):
        r = self.client.get("/code/versions", params={"repo": "cann/hccl"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["repo"], "cann/hccl")
        self.assertEqual(body["versions"], ["v1.0.0", "main"])
        # 默认分支可能是 master：main 别名 + branches 记实际分支名
        self.assertEqual(body["branches"], [{
            "name": "master", "commit": "e" * 40,
            "commit_date": "2026-06-02T00:00:00Z", "is_default": True,
        }])
        self.assertEqual(body["main"]["ref"], "master")
        details = {d["version"]: d for d in body["version_details"]}
        self.assertEqual(details["v1.0.0"]["date"], "2026-03-01")
        self.assertEqual(details["v1.0.0"]["commit"], "d" * 40)

    def test_versions_all_dynamic_includes_configured_repos(self):
        r = self.client.get("/code/versions", params={"repo": "all"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["repo"], "all")
        # 旧两仓保留 + 配置 profile 动态纳入
        self.assertEqual(list(body["by_repo"].keys()),
                         ["vllm-ascend", "vllm", "mooncake", "cann/hccl"])
        self.assertEqual(body["by_repo"]["mooncake"], ["v0.3.9", "main"])
        self.assertEqual(body["by_repo"]["cann/hccl"], ["v1.0.0", "main"])
        for v in ("v0.3.9", "main", "v1.0.0"):
            self.assertIn(v, body["versions"])

    def test_versions_unknown_repo_empty(self):
        r = self.client.get("/code/versions", params={"repo": "bogus"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["versions"], [])

    # ---- /code/search ----

    def test_search_has_date_and_commit(self):
        r = self.client.post("/code/search", json={
            "keyword": "mooncake_fn", "version": "v0.3.9", "repo": "mooncake"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["mode"], "symbol_index")
        self.assertEqual(body["version"], "v0.3.9")
        self.assertEqual(body["commit"], "c" * 40)
        self.assertEqual(body["date"], "2026-05-01")
        self.assertTrue(body["hits"])

        # grep 路径也带 date/commit
        r2 = self.client.post("/code/search", json={
            "keyword": "MOONCAKE_OLD_MAGIC", "version": "v0.3.9", "repo": "mooncake"})
        self.assertEqual(r2.status_code, 200)
        body2 = r2.json()
        self.assertEqual(body2["mode"], "grep")
        self.assertEqual(body2["date"], "2026-05-01")
        self.assertEqual(body2["commit"], "c" * 40)
        self.assertTrue(body2["hits"])

    def test_search_main_version_and_cann_hccl(self):
        r = self.client.post("/code/search", json={
            "keyword": "mooncake_fn", "version": "main", "repo": "mooncake"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["version"], "main")
        self.assertEqual(body["commit"], "m" * 40)
        self.assertEqual(body["date"], "2026-06-01")
        self.assertTrue(body["hits"])

        r2 = self.client.post("/code/search", json={
            "keyword": "hccl_tag", "version": "v1.0.0", "repo": "cann/hccl"})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["commit"], "d" * 40)
        self.assertEqual(r2.json()["date"], "2026-03-01")
        self.assertTrue(r2.json()["hits"])

    def test_search_repo_all_dynamic(self):
        r = self.client.post("/code/search", json={
            "keyword": "mooncake_fn", "repo": "all", "limit": 5})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["mode"], "multi_repo")
        self.assertEqual(body["repo"], "all")
        repos = [p["repo"] for p in body["results"]]
        self.assertEqual(repos, ["vllm-ascend", "vllm", "mooncake", "cann/hccl"])
        mc = next(p for p in body["results"] if p["repo"] == "mooncake")
        self.assertTrue(mc["hits"])
        self.assertIn("commit", mc)
        self.assertIn("date", mc)
        self.assertIn("commit", body)
        self.assertIn("date", body)

    def test_search_unknown_repo_503(self):
        r = self.client.post("/code/search", json={"keyword": "x", "repo": "bogus"})
        self.assertEqual(r.status_code, 503)

    # ---- /code/file ----

    def test_file_has_date_and_commit(self):
        r = self.client.get("/code/file", params={
            "version": "v0.3.9", "path": "mooncake/foo.py", "repo": "mooncake"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("MOONCAKE_OLD_MAGIC", body["content"])
        self.assertEqual(body["version"], "v0.3.9")
        self.assertEqual(body["commit"], "c" * 40)
        self.assertEqual(body["date"], "2026-05-01")

    def test_file_main_and_slash_repo(self):
        r = self.client.get("/code/file", params={
            "version": "main", "path": "mooncake/foo.py", "repo": "mooncake"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["commit"], "m" * 40)
        self.assertEqual(r.json()["date"], "2026-06-01")
        self.assertIn("MOONCAKE_NEW_MAGIC", r.json()["content"])

        r2 = self.client.get("/code/file", params={
            "version": "v1.0.0", "path": "src/foo.cpp", "repo": "cann/hccl"})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["commit"], "d" * 40)
        self.assertEqual(r2.json()["date"], "2026-03-01")

    def test_file_unknown_repo_503(self):
        r = self.client.get("/code/file", params={
            "version": "v1.0.0", "path": "src/foo.cpp", "repo": "bogus"})
        self.assertEqual(r.status_code, 503)

    # ---- /code/diff ----

    def test_diff_profile_versions_has_commit_date(self):
        r = self.client.get("/code/diff", params={
            "version1": "cann/hccl:v1.0.0", "version2": "cann/hccl:main",
            "path": "src/foo.cpp"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["repo"], "cann/hccl")
        self.assertEqual(body["repo2"], "cann/hccl")
        self.assertEqual(body["version1"], "v1.0.0")
        self.assertEqual(body["version2"], "main")
        # 单值 version/commit/date 取新侧（v2），两侧明细见 *1/*2 与 versions
        self.assertEqual(body["version"], "main")
        self.assertEqual(body["commit"], "e" * 40)
        self.assertEqual(body["date"], "2026-06-02")
        self.assertEqual(body["commit1"], "d" * 40)
        self.assertEqual(body["commit2"], "e" * 40)
        self.assertEqual(body["date1"], "2026-03-01")
        self.assertEqual(body["date2"], "2026-06-02")
        self.assertEqual(len(body["versions"]), 2)
        self.assertEqual(body["versions"][0]["version"], "v1.0.0")
        self.assertIn("HCCL_NEW_MAGIC", body["diff"])
        self.assertIn("HCCL_OLD_MAGIC", body["diff"])

    def test_diff_main_alias_and_repo_param(self):
        r = self.client.get("/code/diff", params={
            "version1": "v0.3.9", "version2": "main", "repo": "mooncake",
            "path": "mooncake/foo.py"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["version1"], "v0.3.9")
        self.assertEqual(body["version2"], "main")
        self.assertEqual(body["commit1"], "c" * 40)
        self.assertEqual(body["commit2"], "m" * 40)
        self.assertEqual(body["date1"], "2026-05-01")
        self.assertEqual(body["date2"], "2026-06-01")
        self.assertIn("MOONCAKE_NEW_MAGIC", body["diff"])

    # ---- _split_repo_version / 白名单 ----

    def test_split_repo_version(self):
        from vllm_kb.api_code import split_repo_version, _split_repo_version

        self.assertIs(split_repo_version, _split_repo_version)
        ids = ["mooncake", "cann/hccl", "Ascend/pytorch"]
        cases = [
            ("cann/hccl:0.18.0", None, ids, ("cann/hccl", "0.18.0")),
            ("cann/hccl:main", "mooncake", ids, ("cann/hccl", "main")),
            ("Ascend/pytorch:v1.0.0", None, ids, ("Ascend/pytorch", "v1.0.0")),
            ("mooncake:0.3.9", "vllm-ascend", ids, ("mooncake", "0.3.9")),
            ("vllm-ascend:v0.23.0", None, [], ("vllm-ascend", "v0.23.0")),
            ("vllm:0.23.0", None, [], ("vllm", "0.23.0")),
            ("img:glm5.2", None, [], ("img:glm5.2", "glm5.2")),
            ("fork:hy4@9ab939da68de", None, [], ("fork:hy4", "9ab939da68de")),
            ("fork:hy4", None, [], ("fork:hy4", "")),
            ("v0.23.0", "vllm-ascend", [], ("vllm-ascend", "v0.23.0")),
            # 未传 repo_ids 时，profile id 也能拆（带 / 或普通 id；git tag 不含冒号）
            ("cann/hccl:0.18.0", None, [], ("cann/hccl", "0.18.0")),
            ("mooncake:0.3.9", None, [], ("mooncake", "0.3.9")),
            # 未知前缀也按 repo 拆（后续由 API 白名单拒绝，不当作版本号）
            ("bogus:1.0", None, [], ("bogus", "1.0")),
            # 无冒号：保持旧行为（default_repo + 原样版本号）
            ("v0.23.0", None, [], (None, "v0.23.0")),
        ]
        for spec, default, repo_ids, expected in cases:
            with self.subTest(spec=spec):
                self.assertEqual(split_repo_version(spec, default, repo_ids), expected)

    def test_whitelist_is_dynamic_but_legacy_preserved(self):
        # 配置 profile 可访问
        self.assertEqual(self.client.get("/code/versions", params={"repo": "cann/hccl"})
                         .status_code, 200)
        # 未配置 repo 不可访问（versions 空；search/file 503）
        self.assertEqual(self.client.get("/code/versions", params={"repo": "bogus"})
                         .json()["versions"], [])
        self.assertEqual(self.client.post("/code/search", json={
            "keyword": "x", "repo": "bogus"}).status_code, 503)
        self.assertEqual(self.client.get("/code/file", params={
            "version": "x", "path": "x", "repo": "bogus"}).status_code, 503)
        # 路径穿越/非法 repo 名不被白名单放行（不 500）
        r = self.client.get("/code/versions", params={"repo": "../evil"})
        self.assertIn(r.status_code, (200, 400))
        self.assertEqual(r.json().get("versions", []), [])


if __name__ == "__main__":
    unittest.main()
