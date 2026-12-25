# -*- coding: utf-8 -*-
"""embedding 并发与向量 meta 批量刷新测试（不访问网络）。"""
from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from vllm_kb.config import EmbeddingCfg
from vllm_kb.embed import EmbeddingClient
from vllm_kb.vectorstore import LanceDBVectorStore, VectorItem


class TestEmbedConcurrency(unittest.TestCase):
    def test_parallel_batches_preserve_order(self):
        cfg = EmbeddingCfg(
            provider="openai_compatible", base_url="http://example.invalid/v1",
            api_key="k", batch_size=2, concurrency=3,
            max_requests_per_minute=0, max_tokens_per_minute=0,
        )
        client = EmbeddingClient(cfg)
        lock = threading.Lock()
        active = {"now": 0, "max": 0}
        calls = []

        def fake_batch(batch):
            with lock:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
                calls.append(list(batch))
            time.sleep(0.05)
            with lock:
                active["now"] -= 1
            return [[float(t.lstrip("t"))] for t in batch]

        client._embed_api_batch = fake_batch  # type: ignore[method-assign]
        texts = [f"t{i}" for i in range(10)]
        out = client.embed_texts(texts)
        self.assertEqual(out, [[float(i)] for i in range(10)])
        self.assertEqual(len(calls), 5)  # 10 / batch_size=2
        self.assertGreater(active["max"], 1, "应并发提交多个 batch")

    def test_single_batch_uses_direct_path(self):
        cfg = EmbeddingCfg(provider="openai_compatible", base_url="http://example.invalid/v1",
                           api_key="k", batch_size=8, concurrency=4)
        client = EmbeddingClient(cfg)
        seen = []
        client._embed_api_batch = lambda batch: seen.append(list(batch)) or [[1.0] for _ in batch]  # type: ignore[method-assign]
        self.assertEqual(client.embed_texts(["a", "b"]), [[1.0], [1.0]])
        self.assertEqual(seen, [["a", "b"]])

    def test_echo_never_hits_api(self):
        cfg = EmbeddingCfg(provider="echo", dimensions=16, batch_size=2, concurrency=4)
        client = EmbeddingClient(cfg)
        out = client.embed_texts(["hello", "world", "测试"])
        self.assertEqual(len(out), 3)
        self.assertEqual(len(out[0]), 16)

    def test_clean_input_strips_control_chars(self):
        cfg = EmbeddingCfg(provider="openai_compatible", base_url="http://example.invalid/v1",
                           api_key="k", max_input_chars=100)
        client = EmbeddingClient(cfg)
        cleaned = client._clean_input("ab\x00cd\x07ef\n\tok\ufffd\u200b")
        self.assertEqual(cleaned, "abcdef\n\tok")
        self.assertEqual(client._clean_input(""), " ")
        self.assertEqual(client._clean_input("\x00\x01"), " ")


class TestMetaBatchUpdate(unittest.TestCase):
    def test_lancedb_update_chunk_meta_batch_preserves_other_columns(self):
        with tempfile.TemporaryDirectory() as td:
            store = LanceDBVectorStore(Path(td))
            items = [
                VectorItem(id="c1", vector=[0.1, 0.2], text="hello",
                           meta={"doc_id": "d1", "source_type": "github_issue",
                                 "lane": "case", "repo": "vllm-ascend"}),
                VectorItem(id="c2", vector=[0.3, 0.4], text="world",
                           meta={"doc_id": "d1", "source_type": "github_issue",
                                 "lane": "case", "repo": "vllm-ascend"}),
                VectorItem(id="c3", vector=[0.5, 0.6], text="ref",
                           meta={"doc_id": "doc:x", "source_type": "doc_pdf",
                                 "lane": "reference", "repo": ""}),
            ]
            store.add_items(items)
            new_meta = {"doc_id": "d1", "source_type": "github_issue",
                        "lane": "case", "repo": "vllm-ascend", "tags": ["新标签"]}
            store.update_chunk_meta_batch([("c1", new_meta), ("c2", new_meta)])
            rows = {r["id"]: r for r in store._table.to_arrow().to_pylist()}
            self.assertIn("新标签", rows["c1"]["meta_json"])
            self.assertIn("新标签", rows["c2"]["meta_json"])
            self.assertEqual(rows["c1"]["text"], "hello")
            self.assertEqual(rows["c1"]["repo"], "vllm-ascend")
            self.assertEqual(rows["c1"]["lane"], "case")
            self.assertEqual(rows["c3"]["meta_json"], '{"doc_id": "doc:x", "source_type": "doc_pdf", "lane": "reference", "repo": ""}')


if __name__ == "__main__":
    unittest.main()
