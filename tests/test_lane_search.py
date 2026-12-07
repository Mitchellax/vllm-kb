"""检索分道（lane）测试：分道派生/召回下推/互串/参考端点/机型过滤/配置覆盖/遥测 lane。"""
import json
import os
import tempfile
import unittest
from pathlib import Path

from vllm_kb.config import (
    AppConfig,
    RetrievalCfg,
    lane_confidence_override,
    lane_for_source_type,
    lane_retrieval_cfg,
)
from vllm_kb.confidence import ConfidenceCfg, reliability_score
from vllm_kb.embed import EmbeddingClient
from vllm_kb.ingest import chunk_meta, ingest_docs
from vllm_kb.models import KbDocument
from vllm_kb.vectorstore import PythonVectorStore


def make_cfg(tmp: Path, extra: dict | None = None) -> AppConfig:
    data_root = tmp / "data_root"
    data_root.mkdir(exist_ok=True)
    os.environ["VLLM_KB_DATA_ROOT"] = str(data_root)
    data = {
        "embedding": {"provider": "echo", "dimensions": 64},
        "tags": {
            "registry": [
                {"name": "HCCL", "tier": "domain"},
                {"name": "命令参考", "tier": "purpose"},
                {"name": "超时排查", "tier": "purpose"},
            ],
            "devices": [
                {"name": "A2", "kind": "machine", "aliases": ["800I A2", "800T A2"],
                 "uses_chips": ["910B"]},
            ],
        },
        "storage": {
            "vector_backend": "python",
            "lancedb_path": "data/lancedb",
            "sqlite_path": "data/kb.sqlite3",
            "canonical_file": "data/raw/canonical.jsonl",
            "review_path": "data/review.sqlite3",
        },
    }
    if extra:
        for k, v in extra.items():
            if isinstance(v, dict) and isinstance(data.get(k), dict):
                data[k].update(v)
            else:
                data[k] = v
    cfg_path = tmp / "config.json"
    cfg_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return AppConfig.load(str(cfg_path), require_keys=False)


REF_DOC = KbDocument(
    source_type="doc_markdown",
    source_id="md:cmdref",
    url="",
    title="Atlas 800I A2 命令参考 npu-smi",
    body="npu-smi info 命令参考。超时参数说明：set timeout 300。",
    tags=["命令参考"],
    extra={"verification": "unverified"},
)
CASE_DOC = KbDocument(
    source_type="github_issue",
    source_id="github:vllm-project-vllm-ascend:issue:1",
    url="https://github.com/vllm-project/vllm-ascend/issues/1",
    title="HCCL 超时",
    body="HCCL 通信超时排查：检查链路，超时后集合通信挂死。",
    tags=["HCCL", "超时排查"],
    status="closed",
    resolved_at="2026-01-01T00:00:00Z",
    extra={},
)


class TestLaneDerivation(unittest.TestCase):
    def test_lane_for_source_type(self):
        for st in ("doc_pdf", "doc_markdown", "doc_word", "doc_excel", "doc_html", "doc_other"):
            self.assertEqual(lane_for_source_type(st), "reference")
        for st in ("github_issue", "github_pr", "discussion", "wiki", ""):
            self.assertEqual(lane_for_source_type(st), "case")

    def test_doc_family_official_baseline(self):
        """doc_* 纳入官方文档基线（0.85）——修复"md/word/html 手册只有 0.5"的结构偏差。"""
        for st in ("doc_pdf", "doc_markdown", "doc_word", "doc_excel", "doc_html"):
            self.assertAlmostEqual(reliability_score(st, "open", None, None, ConfidenceCfg()), 0.85)
        # 社区语义不变
        self.assertAlmostEqual(reliability_score("github_issue", "closed", "2026-01-01", None, ConfidenceCfg()), 0.6)
        self.assertAlmostEqual(reliability_score("github_issue", "open", None, None, ConfidenceCfg()), 0.4)

    def test_lane_cfg_defaults_and_overrides(self):
        ref = lane_retrieval_cfg(RetrievalCfg(), "reference")
        self.assertEqual(ref.fts_sim_cap, 0.75)
        self.assertEqual(ref.crossover_top_n, 3)
        case = lane_retrieval_cfg(RetrievalCfg(), "case")
        self.assertEqual(case.fts_sim_cap, 0.5)
        self.assertEqual(case.crossover_top_n, 2)
        # config 显式覆盖 > 默认
        rc = RetrievalCfg.model_validate({"lanes": {"reference": {"fts_sim_cap": 0.9}}})
        self.assertEqual(lane_retrieval_cfg(rc, "reference").fts_sim_cap, 0.9)

    def test_lane_confidence_defaults(self):
        over = lane_confidence_override(ConfidenceCfg(), "reference")
        self.assertFalse(over.verification_in_score)
        self.assertEqual(over.gamma, 0.75)
        case = lane_confidence_override(ConfidenceCfg(), "case")
        self.assertTrue(case.verification_in_score)

    def test_chunk_meta_lane(self):
        doc = REF_DOC
        m = chunk_meta(doc, 0.85)
        self.assertEqual(m["lane"], "reference")
        self.assertEqual(m["devices"], [])  # 无词表入参时不提取
        m2 = chunk_meta(CASE_DOC, 0.6)
        self.assertEqual(m2["lane"], "case")


class TestLaneRecall(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # 互串阈值压低：echo 嵌入的跨文档相似度不可控，测试关注"互串分组存在且不串道"
        self.cfg = make_cfg(self.root, extra={
            "retrieval": {"lanes": {
                "case": {"crossover_threshold": 0.0, "crossover_top_n": 2},
                "reference": {"crossover_threshold": 0.0, "crossover_top_n": 2},
            }},
        })
        self.store = PythonVectorStore(self.cfg.resolve("data/vec.json"))
        ingest_docs(self.cfg, [REF_DOC, CASE_DOC], EmbeddingClient(self.cfg.embedding), self.store)

    def tearDown(self):
        os.environ.pop("VLLM_KB_DATA_ROOT", None)
        self.tmp.cleanup()

    def _engine(self):
        from vllm_kb.search import SearchEngine

        return SearchEngine(self.cfg, read_only=True)

    def test_lane_purity(self):
        """"超时"同时命中两篇（FTS），分道后各只返回自己 lane 的文档。"""
        eng = self._engine()
        try:
            conn = eng._ro_conn()
            try:
                self.assertTrue(eng._fts_search("超时", 10, conn=conn), "共用词应双路命中（分道前）")
            finally:
                conn.close()
            for r in eng.search("超时", lane="case"):
                self.assertEqual(r.meta.get("lane") or "case", "case")
                self.assertEqual(r.doc_id, CASE_DOC.source_id)
            for r in eng.search("超时", lane="reference"):
                self.assertEqual(r.meta.get("lane"), "reference")
                self.assertEqual(r.doc_id, REF_DOC.source_id)
        finally:
            eng.close()

    def test_fts_pushdown(self):
        """FTS 下推：lane 过滤在 SQL 内（LIMIT 前），case lane 不命中 doc_*。"""
        eng = self._engine()
        try:
            conn = eng._ro_conn()
            try:
                case_rows = eng._fts_query("超时", 10, conn=conn, lane="case")
                ref_rows = eng._fts_query("超时", 10, conn=conn, lane="reference")
                case_meta = [eng._doc_meta_from_fts(t, cid, conn=conn) for cid, _, t in case_rows]
                ref_meta = [eng._doc_meta_from_fts(t, cid, conn=conn) for cid, _, t in ref_rows]
            finally:
                conn.close()
            self.assertTrue(case_rows and ref_rows)
            self.assertTrue(all(m.get("source_type", "").startswith("doc_") is False for m in case_meta))
            self.assertTrue(all(m.get("lane") == "case" for m in case_meta))
            self.assertTrue(all(m.get("source_type", "").startswith("doc_") for m in ref_meta))
            self.assertTrue(all(m.get("lane") == "reference" for m in ref_meta))
        finally:
            eng.close()

    def test_search_layered_crossover(self):
        """互串：主 lane 独立截断，另一道高相似命中进 related_* 分组（不占席位）。"""
        eng = self._engine()
        try:
            main, related, lane = eng.search_layered("超时", lane="case")
            self.assertEqual(lane, "case")
            self.assertTrue(all(r.doc_id != REF_DOC.source_id for r in main))
            self.assertIn(REF_DOC.source_id, {r.doc_id for r in related})
            # 反向
            main2, related2, lane2 = eng.search_layered("超时", lane="reference")
            self.assertEqual(lane2, "reference")
            self.assertTrue(all(r.doc_id != CASE_DOC.source_id for r in main2))
            self.assertIn(CASE_DOC.source_id, {r.doc_id for r in related2})
        finally:
            eng.close()

    def test_device_filter(self):
        """机型过滤：设备词表别名归一（800I A2→A2），无 devices 的旧数据退化为标题匹配。

        devices 列表只存在于向量 meta（FTS-only 命中无此字段）——入库侧落库断言
        单独在 test_ingest_devices 做；这里验证过滤语义（两种数据形态都能命中）。"""
        eng = self._engine()
        try:
            hits = eng.search("npu-smi", lane="reference", filters={"device": "800I A2"})
            self.assertEqual({r.doc_id for r in hits}, {REF_DOC.source_id})
            self.assertEqual(eng.search("npu-smi", lane="reference", filters={"device": "300I"}), [])
        finally:
            eng.close()

    def test_ingest_devices(self):
        """入库期机型提取：doc_* 文档按设备词表归一写进向量 meta.devices。"""
        data = json.loads(self.cfg.resolve("data/vec.json").read_text(encoding="utf-8"))
        metas = [rec["meta"] for rec in data if rec["id"].startswith("md:cmdref")]
        self.assertTrue(metas and metas[0].get("devices") == ["A2"])
        self.assertEqual(metas[0]["lane"], "reference")


class TestReferenceEndpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root, extra={
            "retrieval": {"lanes": {
                "case": {"crossover_threshold": 0.0, "crossover_top_n": 2},
                "reference": {"crossover_threshold": 0.0, "crossover_top_n": 2},
            }},
        })
        store = PythonVectorStore(self.cfg.resolve("data/vec.json"))
        ingest_docs(self.cfg, [REF_DOC, CASE_DOC], EmbeddingClient(self.cfg.embedding), store)
        from fastapi.testclient import TestClient

        from vllm_kb.api import create_app

        self.client = TestClient(create_app(str(self.root / "config.json")))

    def tearDown(self):
        self.client.close()
        os.environ.pop("VLLM_KB_DATA_ROOT", None)
        self.tmp.cleanup()

    def test_search_default_case_lane(self):
        r = self.client.post("/search", json={"query": "超时"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["lane"], "case")
        self.assertTrue(all(x["doc_id"] != REF_DOC.source_id for x in d["results"]))
        self.assertIn(REF_DOC.source_id, {x["doc_id"] for x in d["related_references"]})
        self.assertEqual(d["related_cases"], [])

    def test_search_explicit_reference_lane(self):
        r = self.client.post("/search", json={"query": "超时", "lane": "reference"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["lane"], "reference")
        self.assertEqual({x["doc_id"] for x in d["results"]}, {REF_DOC.source_id})

    def test_reference_endpoint(self):
        r = self.client.post("/reference", json={"query": "超时"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["lane"], "reference")
        self.assertEqual(d["filters_applied"], {})
        self.assertEqual({x["doc_id"] for x in d["results"]}, {REF_DOC.source_id})
        # 互串继承请求过滤：未带 device 时相关案例正常出现
        self.assertIn(CASE_DOC.source_id, {x["doc_id"] for x in d["related_cases"]})
        # devices 只在向量 meta 上（FTS-only 命中为空列表），落库断言见 test_ingest_devices

    def test_reference_endpoint_device_filter(self):
        """device 过滤传导到互串：案例文档无机型信息，related_cases 为空属预期。"""
        r = self.client.post("/reference", json={"query": "npu-smi", "device": "800I A2"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["filters_applied"], {"device": "800I A2"})
        self.assertEqual({x["doc_id"] for x in d["results"]}, {REF_DOC.source_id})
        self.assertEqual(d["related_cases"], [])

    def test_reference_kind_filter(self):
        r = self.client.post("/reference", json={"query": "超时", "kind": "doc_pdf"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["results"], [])
        r2 = self.client.post("/reference", json={"query": "超时", "kind": "doc_markdown"})
        self.assertEqual({x["doc_id"] for x in r2.json()["results"]}, {REF_DOC.source_id})


class TestTelemetryLane(unittest.TestCase):
    def test_lane_recorded(self):
        from vllm_kb.telemetry import TelemetryStore, _extract_request_info

        tmp = tempfile.TemporaryDirectory()
        try:
            store = TelemetryStore(Path(tmp.name) / "telemetry.sqlite3")
            store.record(session_id="s1", ts="2026-01-01T00:00:00Z", endpoint="/search",
                         method="POST", lane="reference", result_doc_ids="[]")
            import sqlite3

            conn = sqlite3.connect(str(Path(tmp.name) / "telemetry.sqlite3"))
            try:
                row = conn.execute("SELECT lane FROM query_events").fetchone()
            finally:
                conn.close()
            self.assertEqual(row[0], "reference")

            # 请求体 lane 提取：/search 显式 lane；/reference 恒 reference
            class FakeUrl:
                path = "/search"

                def __str__(self):
                    return "http://x/search"

            class FakeReq:
                url = FakeUrl()
                method = "POST"

            info = _extract_request_info(FakeReq(), json.dumps({"query": "q", "lane": "reference"}).encode())
            self.assertEqual(info["lane"], "reference")
        finally:
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
