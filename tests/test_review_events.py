"""A1 决策事件测试：各写点接入、append-only 语义、撤销=逆事件数据形态、别名向前生效。

设计：docs/analysis/design-review-console-v2.md §3.2/§4。事件写点覆盖：
- seed 清过期 verification（verification_expired，此前完全无痕）；
- 覆盖层写入（tag_add/tag_exclude/verify/verification_reset）；
- rename 别名（rename + tag_aliases + 打标侧收敛模拟）；
- 候选采纳/拒绝（adopt/reject + tag_candidates 收件箱落行）；
- 队列按需收缩（queue_deprioritized 批量汇总）；
- OCR 复核一致自动翻案（auto_flip）与 mirror 回撤（deleted, role=system）。
"""
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from vllm_kb.config import AppConfig
from vllm_kb.review import (
    ReviewStore,
    adopt_tag_candidate,
    apply_verification,
    rename_tag,
    seed_ocr_auto_flip_events,
    seed_verification_pending,
    set_doc_tags_conn,
)
from vllm_kb.review_tags import (
    alias_map,
    get_event,
    list_events,
    log_event,
    log_revert_event,
)
from vllm_kb.tagging import TagRegistry, resolve_alias


def make_cfg(tmp: Path) -> AppConfig:
    """审核域测试配置：kb/review/telemetry 全部落在临时目录（不触真实 data/）。"""
    return AppConfig.model_validate({
        "embedding": {"provider": "echo", "dimensions": 8},
        "confidence": {"telemetry_path": str(tmp / "telemetry.sqlite3")},
        "storage": {"vector_backend": "python",
                    "lancedb_path": str(tmp / "vec.json"),
                    "sqlite_path": str(tmp / "kb.sqlite3"),
                    "canonical_file": str(tmp / "canonical.jsonl"),
                    "review_path": str(tmp / "review.sqlite3")},
    })


def make_full_kb(tmp: Path) -> Path:
    """完整列 docs 表（reliability 重算需要 source_type/status/resolved_at）。"""
    kb = tmp / "kb.sqlite3"
    conn = sqlite3.connect(kb)
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS docs (source_id TEXT PRIMARY KEY, source_type TEXT,"
        " title TEXT, component TEXT, url TEXT, status TEXT, resolved_at TEXT, extra TEXT,"
        " reliability REAL)"
    )
    conn.commit()
    conn.close()
    return kb


class TestVerificationExpiredEvents(unittest.TestCase):
    """§3.2① 最高优先写点：seed 清过期人工认证必须留痕（此前完全无痕）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.store = ReviewStore(self.root / "review.sqlite3")
        self.kb = make_full_kb(self.root)
        conn = sqlite3.connect(self.kb)
        conn.execute(
            "INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?)",
            ("md:case", "doc_markdown", "案例", "", "", None, None,
             json.dumps({"verification": "tested", "asset": {"sha256": "b" * 64}}), 0.85),
        )
        # 覆盖层：认证时内容指纹是旧内容（a*64），文档已变（b*64）→ 过期
        conn.execute(
            "CREATE TABLE doc_verification (source_id TEXT PRIMARY KEY, verification TEXT,"
            " canonical_verification TEXT, content_sha TEXT, reviewer TEXT, updated_at TEXT)"
        )
        conn.execute("INSERT INTO doc_verification VALUES(?,?,?,?,?,?)",
                     ("md:case", "tested", "unverified", "a" * 64, "alice", "2026-01-01"))
        conn.commit()
        conn.close()

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_seed_logs_expired_event_per_doc(self):
        n = seed_verification_pending(self.cfg, self.store)
        conn = sqlite3.connect(self.kb)
        try:
            rows = conn.execute("SELECT verification FROM doc_verification").fetchall()
        finally:
            conn.close()
        self.assertEqual(rows, [])                      # 过期覆盖层已清
        evs = [e for e in list_events(self.store, entity_type="doc", action="verification_expired")]
        self.assertEqual(len(evs), 1)
        ev = evs[0]
        self.assertEqual(ev["entity_id"], "md:case")
        self.assertEqual(ev["role"], "system")
        self.assertEqual(ev["before"], {"verification": "tested"})   # 被清的人工认证
        self.assertIsNone(ev["after"])
        self.assertEqual(ev["reason"], "content_changed")
        # 文档进队列（内容变更重审语义保持）
        self.assertEqual(n, 1)


class TestOverlayEvents(unittest.TestCase):
    """§3.2③ 覆盖层写入：doc_tags（excluded/manual）与 doc_verification 的 before/after。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.review_db = self.root / "review.sqlite3"
        self.store = ReviewStore(self.review_db)
        self.kb = make_full_kb(self.root)
        conn = sqlite3.connect(self.kb)
        conn.executemany("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?)", [
            ("md:a", "doc_markdown", "A", "", "", None, None, "{}", 0.5),
            ("md:b", "doc_markdown", "B", "", "", None, None,
             json.dumps({"verification": "unverified"}), 0.5),
        ])
        conn.commit()
        conn.close()

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_tag_overlay_writes_logged(self):
        conn = sqlite3.connect(self.kb)
        try:
            set_doc_tags_conn(conn, "md:a", excluded=["HCCL"], manual=["命令参考"],
                              reviewer="alice", review_db=self.review_db)
            conn.commit()
            set_doc_tags_conn(conn, "md:a", excluded=[], manual=[],
                              reviewer="alice", review_db=self.review_db)
            conn.commit()
        finally:
            conn.close()
        by_action = {}
        for e in list_events(self.review_db, entity_type="doc", entity_id="md:a"):
            by_action.setdefault(e["action"], []).append(e)
        self.assertEqual([e["after"]["tag"] for e in by_action["tag_add"]], ["命令参考"])
        self.assertEqual([e["after"]["tag"] for e in by_action["tag_exclude"]], ["HCCL"])
        self.assertEqual([e["before"]["tag"] for e in by_action["tag_remove"]], ["命令参考"])
        self.assertEqual([e["before"]["tag"] for e in by_action["tag_restore"]], ["HCCL"])
        self.assertTrue(all(e["role"] == "human" and e["actor"] == "alice"
                            for evs in by_action.values() for e in evs))

    def test_verification_overlay_write_and_reset_logged(self):
        apply_verification(self.cfg, "md:b", "tested", "alice")
        apply_verification(self.cfg, "md:b", None, "alice", clear=True)
        evs = list_events(self.review_db, entity_type="doc", entity_id="md:b")
        actions = [e["action"] for e in evs]
        self.assertIn("verify", actions)
        self.assertIn("verification_reset", actions)
        v = next(e for e in evs if e["action"] == "verify")
        self.assertEqual((v["before"], v["after"]),
                         ({"verification": None}, {"verification": "tested"}))
        r = next(e for e in evs if e["action"] == "verification_reset")
        self.assertEqual((r["before"], r["after"]),
                         ({"verification": "tested"}, {"verification": "unverified"}))


class TestRenameAliasEvents(unittest.TestCase):
    """rename → 持久别名（默认 migrate_existing=False）：事件 + tag_aliases + 向前生效。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.cfg_path = self.root / "config.json"
        self.cfg_path.write_text(json.dumps({
            "embedding": {"provider": "echo"},
            "tags": {"registry": [{"name": "旧词", "tier": "domain"}]},
        }, ensure_ascii=False), encoding="utf-8")
        self.kb = make_full_kb(self.root)
        conn = sqlite3.connect(self.kb)
        conn.execute("ALTER TABLE docs ADD COLUMN tags TEXT")
        conn.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?,?)",
                     ("md:a", "doc_markdown", "A", "", "", None, None, "{}", 0.5,
                      json.dumps(["旧词"], ensure_ascii=False)))
        conn.commit()
        conn.close()
        self.store = ReviewStore(self.root / "review.sqlite3")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_rename_writes_alias_event_and_keeps_data(self):
        r = rename_tag(self.cfg, "旧词", "新词", self.kb, config_path=self.cfg_path)
        self.assertEqual(r["alias"], {"old": "旧词", "new": "新词"})
        self.assertEqual(r["docs_updated"], 0)          # 默认不做全库替换
        # 别名落库
        self.assertEqual(alias_map(self.store.db_path), {"旧词": "新词"})
        # 决策事件（rename，after 带 alias）
        ev = next(e for e in list_events(self.store, entity_type="tag", action="rename"))
        self.assertEqual(ev["before"], {"name": "旧词", "tier": "domain"})
        self.assertEqual(ev["after"], {"name": "新词", "tier": "domain", "alias": "旧词"})
        # config 导出：新词在、旧词不在（导出产物语义）
        data = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        names = [x["name"] for x in data["tags"]["registry"]]
        self.assertEqual(names, ["新词"])
        # 存量 docs.tags 不动（旧词面保留——向前生效，不做一次性替换）
        conn = sqlite3.connect(self.kb)
        try:
            row = conn.execute("SELECT tags FROM docs WHERE source_id='md:a'").fetchone()
        finally:
            conn.close()
        self.assertEqual(json.loads(row[0]), ["旧词"])

    def test_alias_forward_effect_on_tagging_side(self):
        """别名生效路径（migrate_existing=False）：打标侧用 tagging 收敛逻辑模拟。"""
        rename_tag(self.cfg, "旧词", "新词", self.kb, config_path=self.cfg_path)
        amap = alias_map(self.store.db_path)
        self.assertEqual(resolve_alias("旧词", amap), "新词")
        # 传入 alias_map 的词典：contains/match 把旧词面收敛到新词条（向前生效）
        reg = TagRegistry.load_from_config_file(self.cfg_path, alias_map=amap)
        self.assertTrue(reg.contains("旧词"))
        hits = reg.match("一篇讲旧词的文档")
        self.assertEqual([h.name for h in hits], ["新词"])
        # 默认加载（ingest 主路径，不传 alias_map）行为不变：旧词不再是词条
        reg_default = TagRegistry.load_from_config_file(self.cfg_path)
        self.assertFalse(reg_default.contains("旧词"))
        self.assertEqual([h.name for h in reg_default.match("一篇讲旧词的文档")], [])


class TestCandidateDecisionEvents(unittest.TestCase):
    """候选采纳/拒绝：tag 级事件 + tag_candidates 收件箱落行（负决策沉淀）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.cfg_path = self.root / "config.json"
        self.cfg_path.write_text(json.dumps({"embedding": {"provider": "echo"}},
                                            ensure_ascii=False), encoding="utf-8")
        self.kb = make_full_kb(self.root)
        conn = sqlite3.connect(self.kb)
        conn.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?)",
                     ("md:a", "doc_markdown", "A", "", "", None, None, "{}", 0.5))
        conn.commit()
        conn.close()
        self.store = ReviewStore(self.root / "review.sqlite3")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_adopt_logs_event_and_marks_inbox(self):
        self.store.add_item("tag_candidate", "tag:新词候选",
                            {"candidate": "新词候选", "doc_count": 1,
                             "docs": [{"source_id": "md:a"}]})
        iid = self.store.list_items(category="tag_candidate")[0]["id"]
        r = adopt_tag_candidate(self.cfg, self.store, iid, "alice", config_path=self.cfg_path)
        self.assertEqual(r["tag"], "新词候选")
        ev = next(e for e in list_events(self.store, entity_type="tag", action="adopt"))
        self.assertEqual((ev["actor"], ev["role"], ev["entity_id"]), ("alice", "human", "新词候选"))
        self.assertEqual(ev["after"]["tier"], r["tier"])
        # 收件箱落行
        conn = sqlite3.connect(self.store.db_path)
        try:
            row = conn.execute("SELECT status, decided_by, decided_at, decided_as "
                               "FROM tag_candidates WHERE tag_key='新词候选'").fetchone()
        finally:
            conn.close()
        self.assertEqual(row[0], "adopted")
        self.assertEqual((row[1], row[3]), ("alice", "adopt"))
        self.assertIsNotNone(row[2])
        # 文档已打标 + config 已导出
        conn = sqlite3.connect(self.kb)
        try:
            manual = json.loads(conn.execute("SELECT manual FROM doc_tags").fetchone()[0])
        finally:
            conn.close()
        self.assertEqual(manual, ["新词候选"])
        data = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertIn("新词候选", [x["name"] for x in data["tags"]["registry"]])

    def test_ignore_logs_reject_event_and_negative_decision(self):
        self.store.add_item("tag_candidate", "tag:噪音词", {"candidate": "噪音词", "doc_count": 1})
        iid = self.store.list_items(category="tag_candidate")[0]["id"]
        self.store.review(iid, "approved", "bob", {"action": "ignore", "reason": "无检索价值"})
        ev = next(e for e in list_events(self.store, entity_type="tag", action="reject"))
        self.assertEqual((ev["actor"], ev["entity_id"]), ("bob", "噪音词"))
        self.assertEqual(ev["after"], {"status": "rejected", "candidate": "噪音词"})
        conn = sqlite3.connect(self.store.db_path)
        try:
            row = conn.execute("SELECT status, decided_as FROM tag_candidates "
                               "WHERE tag_key='噪音词'").fetchone()
        finally:
            conn.close()
        self.assertEqual(row, ("rejected", "ignore"))


class TestQueueDeprioritizedEvent(unittest.TestCase):
    """按需生成的存量收缩：批量记一条汇总事件（不逐条记）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.store = ReviewStore(self.root / "review.sqlite3")
        self.kb = make_full_kb(self.root)
        conn = sqlite3.connect(self.kb)
        for sid in ("md:one", "md:two"):
            conn.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?)",
                         (sid, "doc_markdown", sid, "", "", None, None,
                          json.dumps({"verification": "unverified"}), 0.5))
        conn.commit()
        conn.close()

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_shrink_logs_single_batch_event(self):
        self.assertEqual(seed_verification_pending(self.cfg, self.store), 2)   # (b) 从未入队全入
        self.assertEqual(seed_verification_pending(self.cfg, self.store), 0)   # 第二轮不再新增
        st = {i["item_ref"]: i["status"]
              for i in self.store.list_items(category="verification_pending")}
        self.assertEqual(st, {"md:one": "ignored", "md:two": "ignored"})
        evs = list_events(self.store, entity_type="queue", action="queue_deprioritized")
        self.assertEqual(len(evs), 1)                   # 批量一条，不逐条
        self.assertEqual(evs[0]["role"], "system")
        self.assertEqual(evs[0]["after"]["ignored"], 2)
        self.assertEqual(evs[0]["after"]["reactivated"], 0)


class TestAppendOnlyAndRevert(unittest.TestCase):
    """append-only 语义（reopen 不丢旧事件）与撤销=逆事件的数据形态。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ReviewStore(Path(self.tmp.name) / "review.sqlite3")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_reopen_keeps_old_events(self):
        self.store.add_item("verification_pending", "md:a", {"title": "t"})
        iid = self.store.list_items()[0]["id"]
        self.store.review(iid, "approved", "alice", {"note": "first"})
        self.store.reopen(iid, "bob", {"action": "verification", "verification": "unverified"})
        self.store.review(iid, "suspected", "carol", {"note": "second"})
        evs = [e for e in list_events(self.store, entity_type="item", entity_id=str(iid))]
        self.assertEqual([e["action"] for e in evs], ["approved", "reopen", "suspected"])
        # item.result 被覆盖（前端 resultSummary 兼容），但事件里 before 全量保留
        self.assertEqual(evs[0]["after"]["result"]["note"], "first")
        self.assertEqual(evs[1]["before"]["result"]["note"], "first")
        # reopen 写入的新 result 在第三次事件（suspected）的 before 里可见
        self.assertEqual(evs[2]["before"]["result"]["verification"], "unverified")
        self.assertEqual(evs[2]["after"]["result"]["note"], "second")
        it = self.store.get_item(iid)
        self.assertEqual(it["result"]["note"], "second")

    def test_revert_event_swaps_before_after(self):
        eid = log_event(self.store, "alice", "human", "doc", "md:a", "tag_add",
                        before=None, after={"tag": "X"}, reason="人工添加标签")
        rid = log_revert_event(self.store, eid, "bob")
        self.assertIsNotNone(rid)
        orig = get_event(self.store, eid)
        rev = get_event(self.store, rid)
        self.assertEqual(rev["action"], "revert")
        self.assertEqual((rev["entity_type"], rev["entity_id"]),
                         (orig["entity_type"], orig["entity_id"]))
        self.assertEqual(rev["before"], orig["after"])   # 逆事件：before/after 互换
        self.assertEqual(rev["after"], orig["before"])
        self.assertIn(str(eid), rev["reason"])


class TestOcrAutoFlipEvents(unittest.TestCase):
    """§6 OCR 复核一致自动翻案补记事件（幂等，按 sha 查重）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        os.environ["VLLM_KB_DATA_ROOT"] = str(self.root / "data_root")
        (self.root / "data_root").mkdir(exist_ok=True)
        self.cfg = make_cfg(self.root)
        self.store = ReviewStore(self.root / "review.sqlite3")
        self.sha = "cd" * 32
        img_dir = self.root / "data_root" / "parsed" / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        (img_dir / f"img_{self.sha[:16]}.ocr.json").write_text(json.dumps({
            "sha256": self.sha, "text": "签名文本", "confidence": 0.85,
            "confidence_source": "cross_confirmed",
            "second_opinion": {"engine": "PP-OCR(local)", "text": "签名文本", "agree": 0.92},
        }, ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        self.store.close()
        os.environ.pop("VLLM_KB_DATA_ROOT", None)
        self.tmp.cleanup()

    def test_auto_flip_event_logged_once(self):
        self.assertEqual(seed_ocr_auto_flip_events(self.cfg, self.store), 1)
        ev = next(e for e in list_events(self.store, entity_type="ocr", action="auto_flip"))
        self.assertEqual((ev["actor"], ev["role"], ev["entity_id"]),
                         ("system", "system", self.sha))
        self.assertEqual(ev["before"], {"confidence": 0.85})
        self.assertEqual(ev["after"], {"confidence_source": "cross_confirmed", "agree": 0.92})
        # 幂等：第二次扫描不重复补记
        self.assertEqual(seed_ocr_auto_flip_events(self.cfg, self.store), 0)


class TestSourceSyncWithdrawEvent(unittest.TestCase):
    """§3.2⑥ mirror 自动回撤（source_sync → store.mark_deleted）：事件在 mark_deleted 内记。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.kb = make_full_kb(self.root)
        conn = sqlite3.connect(self.kb)
        conn.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?)",
                     ("md:w", "doc_markdown", "W", "", "", None, None, "{}", 0.5))
        conn.commit()
        conn.close()
        self.store = ReviewStore(self.root / "review.sqlite3")
        self.store.add_item("verification_pending", "md:w", {"title": "W"})

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_mark_deleted_by_source_sync_is_system_role(self):
        iid = self.store.list_items()[0]["id"]
        self.assertTrue(self.store.mark_deleted(iid, "source-sync", self.kb,
                                                note="来源 mirror 回撤自动删除"))
        ev = next(e for e in list_events(self.store, entity_type="item", entity_id=str(iid)))
        self.assertEqual((ev["action"], ev["actor"], ev["role"]),
                         ("deleted", "source-sync", "system"))
        self.assertEqual(ev["after"]["deleted"], ["md:w"])
        self.assertIn("回撤", ev["reason"])


class TestConfigExporter(unittest.TestCase):
    """§2 config.json 导出器：原子替换、其他段原样保留、失败降级不抛、并发无丢失。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg_path = self.root / "config.json"
        self.cfg_path.write_text(json.dumps({
            "embedding": {"provider": "echo", "base_url": "http://x/v1"},
            "sources": [{"id": "a", "type": "github"}],
            "tags": {"registry": [{"name": "旧词条", "tier": "domain"}],
                     "devices": [{"name": "A2", "kind": "machine"}]},
        }, ensure_ascii=False), encoding="utf-8")
        self.review_db = self.root / "review.sqlite3"
        self.store = ReviewStore(self.review_db)
        for name, tier in (("词一", "domain"), ("词二", "purpose")):
            from vllm_kb.review_tags import registry_upsert

            registry_upsert(self.review_db, name, tier, created_by="test")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_export_preserves_other_sections(self):
        from vllm_kb.review_tags import export_tags_config

        self.assertTrue(export_tags_config(self.review_db, self.cfg_path))
        data = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual([x["name"] for x in data["tags"]["registry"]], ["词一", "词二"])
        self.assertEqual(data["embedding"]["base_url"], "http://x/v1")   # 其他段原样
        self.assertEqual(data["sources"], [{"id": "a", "type": "github"}])
        self.assertEqual(data["tags"]["devices"], [{"name": "A2", "kind": "machine"}])
        # 无半截 tmp 文件残留
        self.assertEqual([p.name for p in self.root.glob("*.tmp*")], [])

    def test_export_failure_degrades_without_raise(self):
        from vllm_kb.review_tags import export_tags_config

        # config 不存在 → 告警返回 False（不抛——降级为旧 config 语义）
        self.assertFalse(export_tags_config(self.review_db, self.root / "nope.json"))

    def test_concurrent_export_no_loss(self):
        """进程内锁 + 原子替换：并发导出后文件仍是完整 JSON 且与 DB 一致。"""
        import threading

        from vllm_kb.review_tags import export_tags_config

        results: list[bool] = []
        threads = [threading.Thread(target=lambda: results.append(
            export_tags_config(self.review_db, self.cfg_path))) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertTrue(all(results))
        data = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual([x["name"] for x in data["tags"]["registry"]], ["词一", "词二"])


if __name__ == "__main__":
    unittest.main()
