"""多仓检索（repo 维度）测试：推导/默认仓/逗号多仓/all 拒绝/隔离/下推/回填兼容。"""
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from vllm_kb.config import AppConfig
from vllm_kb.embed import EmbeddingClient
from vllm_kb.ingest import ingest_docs
from vllm_kb.models import KbDocument
from vllm_kb.repos import (
    normalize_repos,
    repo_id_for_doc,
    repo_id_from_source_id,
    safe_repo_slug,
)
from vllm_kb.search import SearchEngine, title_search
from vllm_kb.vectorstore import PythonVectorStore, build_vector_store

SOURCES = [
    {"id": "vllm-ascend", "type": "github", "repo": "vllm-project/vllm-ascend",
     "enabled": True},
    {"id": "vllm", "type": "github", "repo": "vllm-project/vllm", "enabled": True},
    {"id": "mooncake", "type": "github", "repo": "kvcache-ai/Mooncake", "enabled": True},
    {"id": "memcache", "type": "gitcode", "repo": "Ascend/memcache", "enabled": True},
    {"id": "cann/hccl", "type": "gitcode", "repo": "cann/hccl", "enabled": True},
]

DOCS = [
    KbDocument(
        source_type="github_issue", source_id="github:vllm-project-vllm-ascend:issue:1",
        url="https://github.com/vllm-project/vllm-ascend/issues/1",
        title="HCCL 超时 挂死",
        body="HCCL 集合通信超时，P 节点挂死；排查链路与端口。",
        status="closed", resolved_at="2026-01-01T00:00:00Z",
        component="vllm-ascend",
        extra={"repo_id": "vllm-ascend", "kind": "bug"},
    ),
    KbDocument(
        source_type="github_issue", source_id="github:vllm-project-vllm:issue:2",
        url="https://github.com/vllm-project/vllm/issues/2",
        title="vllm 显存 OOM",
        body="vllm 显存不足 OOM，调整 gpu-memory-utilization。",
        status="open", component="vllm",
        extra={"repo_id": "vllm", "kind": "bug"},
    ),
    KbDocument(
        source_type="gitcode_issue", source_id="gitcode:kvcache-ai-Mooncake:issue:3",
        url="https://gitcode.com/kvcache-ai/Mooncake/issues/3",
        title="Mooncake RDMA transfer timeout",
        body="Mooncake transfer engine RDMA timeout；KV transfer 超时。",
        status="open", component="mooncake",
        extra={"repo_id": "mooncake", "kind": "bug"},
    ),
    KbDocument(
        source_type="doc_pdf", source_id="pdf:guide", url="",
        title="HCCL 超时排查指南", body="hccn_tool 排查命令；超时参数。",
        tags=["超时排查"], extra={"verification": "expert"},
    ),
]


def make_cfg(tmp: Path, **extra) -> AppConfig:
    data_root = tmp / "data_root"
    data_root.mkdir(exist_ok=True)
    os.environ["VLLM_KB_DATA_ROOT"] = str(data_root)
    data = {
        "embedding": {"provider": "echo", "dimensions": 64},
        "sources": SOURCES,
        "retrieval": {"default_repos": ["vllm-ascend"], "allow_all_repos": False},
        "storage": {
            "vector_backend": "python",
            "lancedb_path": "data/lancedb",
            "sqlite_path": "data/kb.sqlite3",
            "canonical_file": "data/raw/canonical.jsonl",
            "review_path": "data/review.sqlite3",
        },
    }
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k].update(v)
        else:
            data[k] = v
    p = tmp / "config.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return AppConfig.load(str(p), require_keys=False)


class TestRepoHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)

    def tearDown(self):
        os.environ.pop("VLLM_KB_DATA_ROOT", None)
        self.tmp.cleanup()

    def test_repo_id_from_source_id(self):
        self.assertEqual(
            repo_id_from_source_id("github:vllm-project-vllm-ascend:issue:1", self.cfg),
            "vllm-ascend")
        self.assertEqual(
            repo_id_from_source_id("github:vllm-project-vllm:pr:2", self.cfg), "vllm")
        self.assertEqual(
            repo_id_from_source_id("gitcode:Ascend-memcache:issue:9", self.cfg), "memcache")
        self.assertEqual(
            repo_id_from_source_id("gitcode:cann-hccl:issue:1", self.cfg), "cann/hccl")
        self.assertEqual(repo_id_from_source_id("pdf:guide", self.cfg), "")
        self.assertEqual(repo_id_from_source_id("github:unknown-repo:issue:1", self.cfg),
                         "unknown-repo")
        self.assertEqual(repo_id_for_doc("github:vllm-project-vllm:issue:2",
                                         {"repo_id": "custom"}, self.cfg), "custom")

    def test_safe_slug(self):
        self.assertEqual(safe_repo_slug("cann/hccl"), "cann__hccl")
        self.assertEqual(safe_repo_slug("Ascend/pytorch"), "Ascend__pytorch")

    def test_normalize_repos(self):
        self.assertEqual(normalize_repos(None, self.cfg), ["vllm-ascend"])
        self.assertEqual(normalize_repos("", self.cfg), ["vllm-ascend"])
        self.assertEqual(normalize_repos("vllm,mooncake", self.cfg), ["vllm", "mooncake"])
        self.assertEqual(normalize_repos(" vllm , , vllm ", self.cfg), ["vllm"])
        with self.assertRaises(ValueError):
            normalize_repos("all", self.cfg)
        cfg2 = make_cfg(self.root, retrieval={"default_repos": ["vllm-ascend"],
                                               "allow_all_repos": True})
        self.assertEqual(normalize_repos("all", cfg2), [])


class TestRepoSearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.store = build_vector_store(self.cfg)
        ingest_docs(self.cfg, DOCS, EmbeddingClient(self.cfg.embedding), self.store)
        from fastapi.testclient import TestClient

        from vllm_kb.api import create_app

        self.client = TestClient(create_app(str(self.root / "config.json")))
        self.engine = SearchEngine(self.cfg, read_only=True)

    def tearDown(self):
        self.engine.close()
        self.client.close()
        os.environ.pop("VLLM_KB_DATA_ROOT", None)
        self.tmp.cleanup()

    def _ids(self, resp):
        return [r["doc_id"] for r in resp["results"]]

    def test_ingest_writes_repo(self):
        conn = sqlite3.connect(str(self.cfg.resolve("data/kb.sqlite3")))
        try:
            rows = dict(conn.execute("SELECT source_id, repo FROM docs").fetchall())
        finally:
            conn.close()
        self.assertEqual(rows["github:vllm-project-vllm-ascend:issue:1"], "vllm-ascend")
        self.assertEqual(rows["github:vllm-project-vllm:issue:2"], "vllm")
        self.assertEqual(rows["gitcode:kvcache-ai-Mooncake:issue:3"], "mooncake")
        self.assertEqual(rows["pdf:guide"], "")

    def test_api_default_repo_is_vllm_ascend_not_all(self):
        r = self.client.post("/search", json={"query": "超时", "top_k": 10})
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual(data["scope"]["repos"], ["vllm-ascend"])
        self.assertTrue(data["scope"]["default"])
        ids = self._ids(data)
        self.assertIn("github:vllm-project-vllm-ascend:issue:1", ids)
        self.assertNotIn("github:vllm-project-vllm:issue:2", ids)
        self.assertNotIn("gitcode:kvcache-ai-Mooncake:issue:3", ids)
        # 每条结果带 repo
        for res in data["results"]:
            self.assertIn("repo", res)

    def test_api_comma_multi_repo(self):
        r = self.client.post("/search", json={"query": "超时", "top_k": 10,
                                              "repo": "vllm,mooncake"})
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual(data["scope"]["repos"], ["vllm", "mooncake"])
        ids = self._ids(data)
        self.assertIn("github:vllm-project-vllm:issue:2", ids)
        self.assertIn("gitcode:kvcache-ai-Mooncake:issue:3", ids)
        self.assertNotIn("github:vllm-project-vllm-ascend:issue:1", ids)

    def test_api_repo_all_rejected_by_default(self):
        r = self.client.post("/search", json={"query": "超时", "repo": "all"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("all", r.json()["detail"])

    def test_api_component_infers_repo(self):
        """显式 component（如 vllm/mooncake）未传 repo 时按组件推断仓库，不被默认仓误伤。"""
        r = self.client.post("/search", json={"query": "OOM", "component": "vllm"})
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual(data["scope"]["repos"], ["vllm"])
        self.assertIn("github:vllm-project-vllm:issue:2", self._ids(data))
        r2 = self.client.post("/search", json={"query": "RDMA", "component": "mooncake"})
        self.assertEqual(r2.json()["scope"]["repos"], ["mooncake"])

    def test_engine_repo_filter(self):
        res = self.engine.search("超时", top_k=10, lane="case", repo=["mooncake"])
        self.assertTrue(res)
        self.assertTrue(all(r.repo == "mooncake" for r in res))
        # 不传 repo：引擎层不过滤（默认仓在 API 层）
        res2 = self.engine.search("超时", top_k=10, lane="case")
        self.assertGreaterEqual(len({r.repo for r in res2}), 2)

    def test_reference_lane_ignores_repo(self):
        res = self.engine.search("HCCL 超时排查", top_k=10, lane="reference",
                                 repo=["vllm-ascend"])
        self.assertTrue(res)
        self.assertTrue(all(r.meta.get("source_type", "").startswith("doc_") for r in res))

    def test_title_and_signature_repo(self):
        r = self.client.get("/title", params={"keyword": "OOM", "repo": "vllm"})
        self.assertEqual(r.status_code, 200, r.text)
        ids = [x["doc_id"] for x in r.json()["results"]]
        self.assertIn("github:vllm-project-vllm:issue:2", ids)
        self.assertNotIn("github:vllm-project-vllm-ascend:issue:1", ids)
        # 标题检索默认仓同样不是全量
        r2 = self.client.get("/title", params={"keyword": "OOM"})
        ids2 = [x["doc_id"] for x in r2.json()["results"]]
        self.assertNotIn("github:vllm-project-vllm:issue:2", ids2)
        # 手册（doc_*）无仓库归属，不参与 repo 隔离（title 仍可查手册）
        r_doc = self.client.get("/title", params={"keyword": "HCCL", "repo": "vllm"})
        self.assertIn("pdf:guide", [x["doc_id"] for x in r_doc.json()["results"]])
        r3 = self.client.post("/signature-search", json={"text": "HCCL 超时", "repo": "vllm"})
        self.assertEqual(r3.status_code, 200, r3.text)

    def test_repos_endpoint(self):
        r = self.client.get("/repos")
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual(data["default_repos"], ["vllm-ascend"])
        by = {x["repo"]: x for x in data["repos"]}
        self.assertEqual(by["vllm-ascend"]["docs"], 1)
        self.assertEqual(by["mooncake"]["docs"], 1)
        self.assertIn("cann/hccl", by)

    def test_old_db_fallback_derives_repo(self):
        """旧库 docs.repo 为空且向量 meta 无 repo：仍能按 source_id 推导 + 后过滤。"""
        conn = sqlite3.connect(str(self.cfg.resolve("data/kb.sqlite3")))
        conn.execute("UPDATE docs SET repo = ''")
        conn.commit()
        conn.close()
        # 去掉 Python 向量库中的 repo 字段，模拟旧数据
        store = PythonVectorStore(self.cfg.resolve("data/lancedb_py.json"))
        for it in store._items.values():
            it.meta.pop("repo", None)
        store._save()
        engine = SearchEngine(self.cfg, read_only=True)
        try:
            res = engine.search("超时", top_k=10, lane="case", repo=["vllm-ascend"])
            self.assertTrue(res)
            self.assertTrue(all(r.repo == "vllm-ascend" for r in res))
        finally:
            engine.close()

    def test_backfill_repo_script(self):
        """backfill_repo：清空 docs.repo/向量 meta 后能按 source_id 回填（Python 后端）。"""
        import importlib.util

        script = Path(__file__).resolve().parent.parent / "scripts" / "backfill_repo.py"
        spec = importlib.util.spec_from_file_location("backfill_repo_test", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        conn = sqlite3.connect(str(self.cfg.resolve("data/kb.sqlite3")))
        conn.execute("UPDATE docs SET repo = ''")
        conn.commit()
        conn.close()
        store = PythonVectorStore(self.cfg.resolve("data/lancedb_py.json"))
        for it in store._items.values():
            it.meta.pop("repo", None)
        store._save()
        mod.backfill_sqlite(self.cfg)
        mod.backfill_vector(self.cfg)
        conn = sqlite3.connect(str(self.cfg.resolve("data/kb.sqlite3")))
        try:
            rows = dict(conn.execute("SELECT source_id, repo FROM docs").fetchall())
        finally:
            conn.close()
        self.assertEqual(rows["github:vllm-project-vllm-ascend:issue:1"], "vllm-ascend")
        self.assertEqual(rows["gitcode:kvcache-ai-Mooncake:issue:3"], "mooncake")
        store2 = PythonVectorStore(self.cfg.resolve("data/lancedb_py.json"))
        by_doc = {it.meta.get("doc_id"): it.meta.get("repo") for it in store2._items.values()}
        self.assertEqual(by_doc["github:vllm-project-vllm:issue:2"], "vllm")

    def test_title_search_repo_direct(self):
        conn = sqlite3.connect(str(self.cfg.resolve("data/kb.sqlite3")))
        try:
            hits = title_search(conn, "OOM", repos=["vllm"])
            self.assertEqual([h.doc_id for h in hits], ["github:vllm-project-vllm:issue:2"])
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
