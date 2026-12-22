"""多仓检索 repo 列回填（一次性迁移，幂等）。

背景：多仓隔离检索（docs/analysis/design-multi-project.md v4）要求 docs/向量表带
repo 结构化列（召回侧下推）。新构建的表/文档自动带列（ingest._upsert_docs_row /
vectorstore._row）；**旧库**没有该列——检索层会退化为"扩容召回 + 后过滤"（正确但
浪费召回席位）。跑本脚本一次性回填后恢复下推。

用法（建议先停 serve_api——与建图同级的数据写操作）：
    python scripts/backfill_repo.py [--config config.json]

流程（幂等）：
    1. SQLite docs 加 repo 列（若缺）；按 source_id/extra 推导 repo id 并回填；
    2. 向量表加 repo 列（若缺）；按 doc_id 前缀（github:/gitcode: + source repo slug）
       更新为对应 repo id；doc_* 保持空串；
    3. 打印分布；不触碰向量列、不重嵌。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm_kb.config import AppConfig  # noqa: E402
from vllm_kb.repos import repo_id_for_doc  # noqa: E402


def _source_prefixes(cfg: AppConfig) -> list[tuple[str, str]]:
    """[(source_id 前缀, repo id)]：github:/gitcode: + repo slug。"""
    out: list[tuple[str, str]] = []
    for src in cfg.effective_sources():
        if src.type not in ("github", "gitcode"):
            continue
        repo = str(src.get("repo", "") or "")
        if not repo:
            continue
        slug = repo.replace("/", "-")
        out.append((f"{src.type}:{slug}:", src.id))
    return out


def backfill_sqlite(cfg: AppConfig) -> dict:
    db = cfg.resolve(cfg.storage.sqlite_path)
    if not db.exists():
        print(f"[repo] SQLite 不存在: {db}——跳过")
        return {}
    conn = sqlite3.connect(str(db))
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(docs)")]
        if "repo" not in cols:
            conn.execute("ALTER TABLE docs ADD COLUMN repo TEXT")
            print("[repo] SQLite docs 加 repo 列")
        rows = conn.execute("SELECT source_id, extra, repo FROM docs").fetchall()
        dist: dict[str, int] = {}
        changed = 0
        for sid, extra_raw, old_repo in rows:
            try:
                extra = json.loads(extra_raw or "{}")
            except (TypeError, ValueError):
                extra = {}
            rid = repo_id_for_doc(sid, extra, cfg)
            if rid and rid != (old_repo or ""):
                conn.execute("UPDATE docs SET repo = ? WHERE source_id = ?", (rid, sid))
                changed += 1
            key = rid or "(doc/无 repo)"
            dist[key] = dist.get(key, 0) + 1
        conn.commit()
        print(f"[repo] SQLite 回填 {changed}/{len(rows)} 行；分布: {dict(sorted(dist.items()))}")
        return dist
    finally:
        conn.close()


def backfill_vector(cfg: AppConfig) -> None:
    from vllm_kb.vectorstore import LanceDBVectorStore, PythonVectorStore

    prefixes = _source_prefixes(cfg)
    if cfg.storage.vector_backend == "python":
        store = PythonVectorStore(cfg.resolve(cfg.storage.lancedb_path + "_py.json"))
        changed = 0
        dist: dict[str, int] = {}
        for it in store._items.values():
            did = str(it.meta.get("doc_id") or "")
            rid = ""
            for prefix, repo_id in prefixes:
                if did.startswith(prefix):
                    rid = repo_id
                    break
            if rid and it.meta.get("repo") != rid:
                it.meta["repo"] = rid
                changed += 1
            key = str(it.meta.get("repo") or "(空/doc)")
            dist[key] = dist.get(key, 0) + 1
        if changed:
            store._save()
        print(f"[repo] Python 向量库回填 {changed} 条；分布: {dict(sorted(dist.items()))}")
        return

    store = LanceDBVectorStore(cfg.resolve(cfg.storage.lancedb_path))
    if store._table is None:
        print("[repo] 向量表为空（尚无数据），首次构建会自动带 repo 列，无需回填")
        return
    tbl = store._table
    if "repo" not in tbl.schema.names:
        tbl.add_columns({"repo": "''"})
        print("[repo] 向量表加 repo 列")
    total = tbl.count_rows()
    for prefix, rid in prefixes:
        esc_prefix = prefix.replace("'", "''")
        esc_rid = rid.replace("'", "''")
        try:
            tbl.update(where=f"starts_with(doc_id, '{esc_prefix}')",
                       values={"repo": rid})
        except Exception as e:
            print(f"[repo] 更新前缀 {prefix} 失败: {e}")
    # 兜底：未知前缀（旧配置/手工 source_id）按 source_id 的 repo 段尽量回填
    rows = tbl.to_arrow().select(["doc_id", "repo"]).to_pylist()
    dist: dict[str, int] = {}
    missing = 0
    for r in rows:
        rid = r.get("repo") or ""
        if not rid:
            did = str(r.get("doc_id") or "")
            parts = did.split(":")
            if len(parts) >= 2 and parts[0] in ("github", "gitcode"):
                missing += 1
        dist[rid or "(空/doc)"] = dist.get(rid or "(空/doc)", 0) + 1
    print(f"[repo] 向量表 {total} 行；分布: {dict(sorted(dist.items()))}")
    if missing:
        print(f"[repo] 提示：{missing} 行仍为空（未匹配 source 配置的 repo 前缀；"
              f"可检查 sources 配置或 source_id 形态）")


def main() -> int:
    ap = argparse.ArgumentParser(description="多仓检索 repo 列回填（SQLite + 向量表）")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = AppConfig.load(args.config, require_keys=False)
    backfill_sqlite(cfg)
    backfill_vector(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
