"""标签域统一存储 + 决策事件 + config.json 导出器（审核工作台 v2 · A1）。

设计：docs/analysis/design-review-console-v2.md §3.1/§3.2/§6。要点：

- **标签域唯一事实源迁入 review.sqlite3**：tag_registry（词典）/ tag_aliases（显式别名，
  "哪些词面是同一个概念"的直接答案）/ tag_candidates（候选收件箱，承接 review_items
  已裁决项与 manual.json 导入）；
- **config.json 的 tags.registry 降级为导出产物**：单一导出器在标签域变更后原子写
  （进程内锁 + tmp + os.replace；失败告警不抛——降级为旧 config 语义，ingest 兼容期
  仍读 config，本轮不改 ingest 读路径）；
- **decision_events（append-only）**：机器/人工决策全落事件；撤销 = 追加逆事件
  （before/after 互换，action=revert），不删历史；
- doc_query_stats 只读消费（影响排序数据源，缺表退化；由 build_feedback 离线聚合产出）。
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .tagging import (
    TIER_DOMAIN,
    TIER_PURPOSE,
    TagRegistry,
    normalize_tag,
    tag_key,
    tier_for,
)

if TYPE_CHECKING:
    from .config import AppConfig

# ---------------- 表结构（ReviewStore.__init__ 与本模块写路径共用，幂等） ----------------

_TAG_DOMAIN_DDL = """
CREATE TABLE IF NOT EXISTS tag_registry (
  name TEXT PRIMARY KEY,
  tier TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  note TEXT DEFAULT '',
  created_by TEXT DEFAULT '',
  created_at TEXT
);
CREATE TABLE IF NOT EXISTS tag_aliases (
  alias TEXT PRIMARY KEY,
  canonical TEXT NOT NULL,
  created_by TEXT DEFAULT '',
  created_at TEXT
);
CREATE TABLE IF NOT EXISTS tag_candidates (
  tag_key TEXT PRIMARY KEY,
  display TEXT,
  doc_count INTEGER,
  doc_refs TEXT,
  first_seen TEXT,
  last_seen TEXT,
  status TEXT DEFAULT 'pending',
  decided_by TEXT DEFAULT '',
  decided_at TEXT,
  decided_as TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS decision_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT,
  actor TEXT,
  role TEXT,
  entity_type TEXT,
  entity_id TEXT,
  action TEXT,
  before TEXT,
  after TEXT,
  reason TEXT
);
CREATE TABLE IF NOT EXISTS doc_query_stats (
  doc_id TEXT PRIMARY KEY,
  hit_count INTEGER,
  miss_count INTEGER,
  last_hit TEXT
);
"""

# 候选收件箱状态（tag_candidates.status）
CANDIDATE_STATUSES = ("pending", "adopted", "rejected", "merged_into")

# 人工贴回工作流的 TF-IDF 导出文件（本轮废除其"必须贴回 config"地位）
MANUAL_CANDIDATES_FILE = "data/tag_candidates_manual.json"


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_review_v2_tables(conn: sqlite3.Connection) -> None:
    """幂等建标签域/事件表（ReviewStore 初始化与旧库直连防御共用）。"""
    conn.executescript(_TAG_DOMAIN_DDL)


def _ensure_db(db) -> Path:
    """路径规范化 + 幂等建表（写路径自愈：直接拿路径用而不经 ReviewStore 的场景）。"""
    p = Path(db)
    conn = sqlite3.connect(str(p))
    try:
        conn.executescript(_TAG_DOMAIN_DDL)
        conn.commit()
    finally:
        conn.close()
    return p


# ---------------- 决策事件（decision_events，append-only） ----------------

def _event_db_path(target) -> Optional[Path]:
    """事件目标解析：ReviewStore（有 db_path 属性）或 review.sqlite3 路径；其余 → None。"""
    p = getattr(target, "db_path", None)
    if p is not None:
        return Path(p)
    if isinstance(target, (str, Path)):
        return Path(target)
    return None


def role_of(reviewer: str) -> str:
    """reviewer → 事件角色：机器执行者（system / source-sync）= system，其余 = human。"""
    return "system" if str(reviewer or "").strip().lower() in ("system", "source-sync") else "human"


def _json_or_none(v) -> Optional[str]:
    if v is None:
        return None
    try:
        return json.dumps(v, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps({"repr": repr(v)}, ensure_ascii=False)


def log_event(target, actor, role, entity_type, entity_id, action,
              before=None, after=None, reason="") -> Optional[int]:
    """追加一条决策事件（append-only，§3.2）。target = ReviewStore | review.sqlite3 路径。

    - 撤销不是删事件：log_revert_event 追加逆事件（before/after 互换，action=revert）；
    - 失败只告警不抛：审计缺失可接受，主写入/导出不可被事件拖垮（与导出器同原则）。
    返回事件 id（失败 None）。
    """
    path = _event_db_path(target)
    if path is None:
        return None
    try:
        conn = sqlite3.connect(str(path))
        try:
            try:
                cur = conn.execute(
                    "INSERT INTO decision_events(ts, actor, role, entity_type, entity_id,"
                    " action, before, after, reason) VALUES(?,?,?,?,?,?,?,?,?)",
                    (_now(), str(actor or ""), str(role or "human"), str(entity_type or ""),
                     str(entity_id or ""), str(action or ""),
                     _json_or_none(before), _json_or_none(after), str(reason or "")),
                )
            except sqlite3.OperationalError:
                ensure_review_v2_tables(conn)  # 直连旧库防御（幂等）
                cur = conn.execute(
                    "INSERT INTO decision_events(ts, actor, role, entity_type, entity_id,"
                    " action, before, after, reason) VALUES(?,?,?,?,?,?,?,?,?)",
                    (_now(), str(actor or ""), str(role or "human"), str(entity_type or ""),
                     str(entity_id or ""), str(action or ""),
                     _json_or_none(before), _json_or_none(after), str(reason or "")),
                )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()
    except sqlite3.Error as e:
        print(f"[review-tags] 决策事件写入失败（不阻塞主流程）: {e}")
        return None


def list_events(target, entity_type: Optional[str] = None, entity_id: Optional[str] = None,
                action: Optional[str] = None, role: Optional[str] = None,
                limit: int = 500) -> list[dict]:
    """决策事件读取（审计/查重/撤销用；id 升序 = 时间序；before/after 反序列化）。"""
    path = _event_db_path(target)
    if path is None or not path.exists():
        return []
    sql = ("SELECT id, ts, actor, role, entity_type, entity_id, action, before, after, reason "
           "FROM decision_events")
    conds, args = [], []
    if entity_type:
        conds.append("entity_type=?")
        args.append(entity_type)
    if entity_id:
        conds.append("entity_id=?")
        args.append(entity_id)
    if action:
        conds.append("action=?")
        args.append(action)
    if role:
        conds.append("role=?")
        args.append(role)
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    sql += " ORDER BY id LIMIT ?"
    args.append(int(limit))
    try:
        conn = sqlite3.connect(str(path))
        try:
            rows = conn.execute(sql, args).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    keys = ("id", "ts", "actor", "role", "entity_type", "entity_id", "action",
            "before", "after", "reason")
    out = []
    for r in rows:
        d = dict(zip(keys, r))
        for f in ("before", "after"):
            try:
                d[f] = json.loads(d[f]) if d[f] else None
            except ValueError:
                pass
        out.append(d)
    return out


def get_event(target, event_id: int) -> Optional[dict]:
    """按 id 取单条事件（撤销用）。"""
    for e in list_events(target, limit=1000000):
        if e["id"] == int(event_id):
            return e
    return None


def log_revert_event(target, event_id: int, actor: str, reason: str = "") -> Optional[int]:
    """撤销 = 追加逆事件（append-only）：before/after 互换，action=revert，entity 沿用。"""
    ev = get_event(target, event_id)
    if ev is None:
        return None
    return log_event(target, actor, role_of(actor), ev["entity_type"], ev["entity_id"],
                     "revert", before=ev["after"], after=ev["before"],
                     reason=reason or f"撤销事件 #{event_id}（{ev['action']}）")


# ---------------- tag_registry（词典唯一事实源，DB 侧） ----------------

def registry_entries(db, include_inactive: bool = False) -> list[dict]:
    """全部词条（rowid 序 = 导入序，导出产物顺序稳定；表缺失 → []）。"""
    p = Path(db)
    if not p.exists():
        return []
    conn = sqlite3.connect(str(p))
    try:
        sql = "SELECT name, tier, status, note, created_by, created_at FROM tag_registry"
        if not include_inactive:
            sql += " WHERE status='active'"
        rows = conn.execute(sql + " ORDER BY rowid").fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()
    return [dict(zip(("name", "tier", "status", "note", "created_by", "created_at"), r))
            for r in rows]


def registry_entry_by_key(db, key: str) -> Optional[dict]:
    """按聚合键取词条（同 key 变体 "Atlas A3"/"atlas_a3" 收敛到首条）。"""
    k = tag_key(key)
    return next((e for e in registry_entries(db) if tag_key(e["name"]) == k), None)


def registry_upsert(db, name: str, tier: str, created_by: str = "",
                    note: str = "") -> dict:
    """新增/更新词条（ON CONFLICT 保 rowid 与 created_at；tier 由调用方定稿）。"""
    name = normalize_tag(name)
    if not name:
        raise ValueError("标签名不能为空")
    if tier not in (TIER_DOMAIN, TIER_PURPOSE):
        tier = tier_for(name)
    p = _ensure_db(db)
    conn = sqlite3.connect(str(p))
    try:
        conn.execute(
            "INSERT INTO tag_registry(name, tier, status, note, created_by, created_at) "
            "VALUES(?,?,'active',?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET tier=excluded.tier, note=excluded.note",
            (name, tier, note or "", created_by or "", _now()),
        )
        conn.commit()
    finally:
        conn.close()
    return {"name": name, "tier": tier}


def registry_remove(db, name: str) -> bool:
    """移出词典（delete_tag / 变体归一用；已打标文档不动）。"""
    name = normalize_tag(name)
    if not name:
        return False
    p = _ensure_db(db)
    conn = sqlite3.connect(str(p))
    try:
        cur = conn.execute("DELETE FROM tag_registry WHERE name=?", (name,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def registry_set_tier(db, name: str, tier: str) -> bool:
    """改词条层级（按聚合键查找，UI 传变体名也能命中）。"""
    if tier not in (TIER_DOMAIN, TIER_PURPOSE):
        raise ValueError(f"非法 tier: {tier}")
    e = registry_entry_by_key(db, name)
    if e is None:
        return False
    p = _ensure_db(db)
    conn = sqlite3.connect(str(p))
    try:
        conn.execute("UPDATE tag_registry SET tier=? WHERE name=?", (tier, e["name"]))
        conn.commit()
    finally:
        conn.close()
    return True


# ---------------- tag_aliases（显式别名："哪些词面是同一个概念"的直接答案） ----------------

def alias_add(db, alias: str, canonical: str, created_by: str = "") -> bool:
    """写显式别名（alias→canonical）。自别名/空值忽略（无信息量）。"""
    alias = normalize_tag(alias)
    canonical = normalize_tag(canonical)
    if not alias or not canonical or alias == canonical:
        return False
    p = _ensure_db(db)
    conn = sqlite3.connect(str(p))
    try:
        conn.execute(
            "INSERT INTO tag_aliases(alias, canonical, created_by, created_at) VALUES(?,?,?,?) "
            "ON CONFLICT(alias) DO UPDATE SET canonical=excluded.canonical",
            (alias, canonical, created_by or "", _now()),
        )
        conn.commit()
    finally:
        conn.close()
    return True


def alias_all(db) -> list[dict]:
    """全部别名映射（{alias, canonical, created_by, created_at}；表缺失 → []）。"""
    p = Path(db)
    if not p.exists():
        return []
    conn = sqlite3.connect(str(p))
    try:
        rows = conn.execute(
            "SELECT alias, canonical, created_by, created_at FROM tag_aliases ORDER BY rowid"
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()
    return [dict(zip(("alias", "canonical", "created_by", "created_at"), r)) for r in rows]


def alias_map(db) -> dict[str, str]:
    """别名映射扁平表（{alias 词面: canonical 词面}）——打标/查询侧 resolve_alias 输入。"""
    return {a["alias"]: a["canonical"] for a in alias_all(db)}


# ---------------- tag_candidates（候选收件箱） ----------------

def candidate_decide(db, key: str, status: str, decided_by: str, decided_as: str = "",
                     display: str = "", doc_count: int = 0,
                     doc_refs: Optional[list] = None) -> bool:
    """候选裁决落 tag_candidates（upsert：无行则建；负决策沉淀为"该 key 不再重生"）。"""
    if status not in CANDIDATE_STATUSES:
        raise ValueError(f"非法候选状态: {status}（支持 {CANDIDATE_STATUSES}）")
    key = tag_key(key)
    if not key:
        return False
    now = _now()
    refs = json.dumps([d for d in (doc_refs or [])], ensure_ascii=False)
    p = _ensure_db(db)
    conn = sqlite3.connect(str(p))
    try:
        row = conn.execute("SELECT 1 FROM tag_candidates WHERE tag_key=?", (key,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO tag_candidates(tag_key, display, doc_count, doc_refs, first_seen,"
                " last_seen, status, decided_by, decided_at, decided_as) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (key, display or key, int(doc_count or 0), refs, now, now,
                 status, decided_by or "", now, decided_as or ""),
            )
        else:
            conn.execute(
                "UPDATE tag_candidates SET status=?, decided_by=?, decided_at=?, decided_as=?,"
                " last_seen=? WHERE tag_key=?",
                (status, decided_by or "", now, decided_as or "", now, key),
            )
        conn.commit()
        return True
    finally:
        conn.close()


def candidates_keys(db, statuses) -> set[str]:
    """指定状态的候选 key 集合（seed handled_keys 双源之一）。"""
    p = Path(db)
    if not p.exists():
        return set()
    sts = list(statuses)
    if not sts:
        return set()
    conn = sqlite3.connect(str(p))
    try:
        qmarks = ",".join("?" * len(sts))
        rows = conn.execute(
            f"SELECT tag_key FROM tag_candidates WHERE status IN ({qmarks})", sts).fetchall()
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()
    return {r[0] for r in rows}


# ---------------- 存量迁移（幂等；seed_all 执行一次） ----------------

def ensure_registry_bootstrapped(db, config_path=None) -> int:
    """tag_registry 为空且 config.json 有词条 → 一次性自举导入（幂等防重复）。

    升级后首个标签域请求即有完整词典视图；目标表非空则跳过（防重复导入）。
    返回导入条数。
    """
    if registry_entries(db):
        return 0
    registry = TagRegistry.load_from_config_file(config_path)
    if not registry.entries:
        return 0
    _ensure_db(db)
    conn = sqlite3.connect(str(db))
    try:
        for e in registry.entries:
            conn.execute(
                "INSERT OR IGNORE INTO tag_registry(name, tier, status, note, created_by, created_at) "
                "VALUES(?,?,'active','', 'bootstrap', ?)",
                (e.name, e.tier, _now()),
            )
        conn.commit()
    finally:
        conn.close()
    return len(registry.entries)


def migrate_tag_domain(cfg: "AppConfig", store, config_path=None,
                       manual_path=None) -> dict[str, int]:
    """A1 存量迁移（幂等，seed_all 启动执行一次）：

    1. config.json tags.registry → tag_registry（目标表非空跳过，防重复导入）；
    2. review_items 已终态的 tag_candidate → tag_candidates（status 映射：approved→adopted、
       其余→rejected；decided_* 取 reviewed_at/reviewer/result.action；pending 不迁——
       仍是活队列项；收件箱已有同 key 行时跳过——运行期裁决数据比迁移映射更新）；
    3. data/tag_candidates_manual.json（TF-IDF 人工贴回工作流，本轮废除其"必须贴回"地位）
       存在 → 导入候选（status=pending；词典已收录或已有同 key 行跳过）→ 重命名
       .imported 归档（幂等：文件不在场即跳过）。

    返回 {"registry": n, "candidates": n, "manual": n}。
    """
    db = store.db_path
    n_reg = ensure_registry_bootstrapped(db, config_path)
    # ---- 2) 已终态候选 → tag_candidates ----
    n_cand = 0
    _ensure_db(db)
    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute(
            "SELECT item_ref, payload, status, created_at, reviewed_at, reviewer, result "
            "FROM review_items WHERE category='tag_candidate' "
            "AND status IN ('approved','suspected','deleted')"
        ).fetchall()
        for ref, payload_raw, status, created_at, reviewed_at, reviewer, result_raw in rows:
            if not str(ref or "").startswith("tag:"):
                continue  # 旧版逐条格式（source_id::name）不迁（cleanup_old_tag_candidates 负责）
            key = tag_key(ref[4:])
            if not key:
                continue
            if conn.execute("SELECT 1 FROM tag_candidates WHERE tag_key=?", (key,)).fetchone():
                continue
            try:
                p = json.loads(payload_raw or "{}")
            except ValueError:
                p = {}
            try:
                res = json.loads(result_raw) if result_raw else {}
            except (TypeError, ValueError):
                res = {}
            cand_status = "adopted" if status == "approved" else "rejected"
            docs = [d.get("source_id") for d in (p.get("docs") or [])
                    if isinstance(d, dict) and d.get("source_id")]
            conn.execute(
                "INSERT INTO tag_candidates(tag_key, display, doc_count, doc_refs, first_seen,"
                " last_seen, status, decided_by, decided_at, decided_as) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (key, p.get("candidate") or ref[4:], int(p.get("doc_count") or len(docs)),
                 json.dumps(docs, ensure_ascii=False), created_at, reviewed_at or created_at,
                 cand_status, reviewer or "", reviewed_at or "", str(res.get("action") or "")),
            )
            n_cand += 1
        conn.commit()
    finally:
        conn.close()
    # ---- 3) manual.json 一次性导入 + 归档 ----
    n_manual = _import_manual_candidates(cfg, db, manual_path)
    return {"registry": n_reg, "candidates": n_cand, "manual": n_manual}


def _import_manual_candidates(cfg: "AppConfig", db, manual_path=None) -> int:
    """tag_candidates_manual.json 一次性导入候选（status=pending）后归档 .imported。

    词典已收录的词跳过（已生效，导入只会复活工作量）；文件缺失/损坏 → 0（不致命）。
    """
    p = Path(manual_path) if manual_path else cfg.resolve(MANUAL_CANDIDATES_FILE)
    if not p.exists():
        return 0
    try:
        rows = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"[review-tags] {p.name} 读取失败（跳过导入）: {e}")
        return 0
    reg_keys = {tag_key(e["name"]) for e in registry_entries(db)}
    agg: dict[str, dict] = {}
    for row in (rows if isinstance(rows, list) else []):
        if not isinstance(row, dict):
            continue
        doc_id = str(row.get("doc_id", "") or "")
        for c in (row.get("candidates") or []):
            if not isinstance(c, dict):
                continue
            name = normalize_tag(str(c.get("name", "") or ""))
            if not name:
                continue
            key = tag_key(name)
            if not key or key in reg_keys:
                continue
            g = agg.setdefault(key, {"display": name, "docs": []})
            if doc_id and doc_id not in g["docs"]:
                g["docs"].append(doc_id)
    n = 0
    if agg:
        _ensure_db(db)
        conn = sqlite3.connect(str(db))
        try:
            now = _now()
            for key, g in agg.items():
                cur = conn.execute(
                    "INSERT OR IGNORE INTO tag_candidates(tag_key, display, doc_count, doc_refs,"
                    " first_seen, last_seen, status, decided_by, decided_at, decided_as) "
                    "VALUES(?,?,?,?,?,?, 'pending', '', NULL, '')",
                    (key, g["display"], len(g["docs"]),
                     json.dumps(g["docs"], ensure_ascii=False), now, now),
                )
                n += cur.rowcount
            conn.commit()
        finally:
            conn.close()
    # 归档（幂等：目标已存在则覆盖——内容同源，重导入由 INSERT OR IGNORE 挡住）
    try:
        os.replace(p, p.with_name(p.name + ".imported"))
        print(f"[review-tags] tag_candidates_manual.json 已导入候选 {n} 条并归档为 .imported",
              flush=True)
    except OSError as e:
        print(f"[review-tags] {p.name} 归档失败（导入仍生效，下次启动重试归档）: {e}")
    return n


# ---------------- config.json 导出器（tags.registry = 导出产物） ----------------

_EXPORT_LOCK = threading.Lock()


def export_tags_config(review_db, config_path=None) -> bool:
    """标签域变更后同步 config.json 的 tags.registry（DB → 导出产物，原子写）。

    - 进程内锁 + tmp + os.replace：UI 线程池并发不再丢更新、中途失败不留半截文件；
    - 其他段（api/embedding/sources/…）原样保留：读原文件只改 tags.registry 再写回；
    - devices 段保持原样（机型词表仍在 config.tags.devices，加载时并入词典——语义不变）；
    - 失败告警不抛：降级为旧 config 语义（ingest 读旧词典），下次标签域变更自动重放。
    """
    p = Path(config_path) if config_path else _default_config_path()
    try:
        entries = registry_entries(review_db)
        payload = [{"name": e["name"], "tier": e["tier"]} for e in entries]
        with _EXPORT_LOCK:
            if not p.exists():
                print(f"[review-tags] config.json 不存在，跳过导出: {p}")
                return False
            data = json.loads(p.read_text(encoding="utf-8"))
            data.setdefault("tags", {})["registry"] = payload
            tmp = p.with_name(p.name + f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
            os.replace(tmp, p)
        return True
    except Exception as e:  # noqa: BLE001  # 导出失败必须降级不抛（§8 风险：双写过渡期）
        print(f"[review-tags] config.json 导出失败（降级为旧词典语义，下次变更重放）: {e}")
        return False


def _default_config_path() -> Path:
    from .config import PROJECT_ROOT

    return PROJECT_ROOT / "config.json"


# ---------------- doc_query_stats（只读消费，缺表退化） ----------------

def load_query_stats(cfg: "AppConfig", review_db=None) -> dict[str, dict]:
    """查询命中统计：telemetry 库优先（build_feedback 离线聚合产出），review 库退化。

    两处都缺库/缺表 → {}（调用方跳过影响项，队列退化为默认排序）。返回
    {doc_id: {hit_count, miss_count, last_hit}}。
    """
    paths: list[Path] = []
    try:
        paths.append(Path(cfg.resolve(cfg.confidence.telemetry_path)))
    except Exception:  # noqa: BLE001  # cfg 不完整时跳过 telemetry 位置
        pass
    if review_db is not None:
        paths.append(Path(review_db))
    for p in paths:
        if not p.exists():
            continue
        conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT doc_id, hit_count, miss_count, last_hit FROM doc_query_stats").fetchall()
        except sqlite3.OperationalError:
            continue  # 缺表 → 试下一候选位置
        finally:
            conn.close()
        return {r[0]: {"hit_count": int(r[1] or 0), "miss_count": int(r[2] or 0),
                       "last_hit": r[3] or ""} for r in rows}
    return {}


# ---------------- rename 一致性检验（migrate_existing=True 专用） ----------------

def check_rename_consistency(review_db, kb_path, old: str, new: str,
                             old_tier: str = "") -> dict:
    """rename(migrate_existing=True) 后的一致性检验（三查；失败不回滚，只明确报告——
    append-only 原则，迁移幂等可重放，残留下轮重跑 rename 替换即可收敛）。

    (a) 全库 docs.tags 与 doc_tags.manual/auto_snapshot 不再出现旧词面（残留列 source_id）；
    (b) tag_aliases 无环（old→new→…→old）；
    (c) 新名在 tag_registry 存在且 tier 与旧名一致（rename 保留 tier）。
    """
    old = normalize_tag(old)
    new = normalize_tag(new)
    residual: list[str] = []
    if Path(kb_path).exists():
        conn = sqlite3.connect(str(kb_path))
        try:
            for table, col in (("docs", "tags"), ("doc_tags", "manual"),
                               ("doc_tags", "auto_snapshot")):
                try:
                    rows = conn.execute(
                        f"SELECT source_id, {col} FROM {table} WHERE {col} IS NOT NULL").fetchall()
                except sqlite3.OperationalError:
                    continue
                for sid, raw in rows:
                    if not raw:
                        continue
                    try:
                        vals = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(vals, list) and old in vals:
                        residual.append(f"{sid}({table}.{col})")
        finally:
            conn.close()
    # (b) 环检测：从 old 沿别名链行走（old→new→…，回到任一已见节点即环）
    aliases = alias_map(review_db)
    cycles: list[str] = []
    cur, path = old, [old]
    while cur in aliases:
        cur = aliases[cur]
        if cur in path:
            cycles.append("→".join(path + [cur]))
            break
        path.append(cur)
    # (c) 新名在词典且 tier 一致
    entry = registry_entry_by_key(review_db, new)
    registry_ok = entry is not None and (not old_tier or entry["tier"] == old_tier)
    ok = not residual and not cycles and registry_ok
    return {"ok": ok, "residual": residual, "cycles": cycles, "registry_ok": registry_ok,
            "registry_entry": {"name": entry["name"], "tier": entry["tier"]} if entry else None}
