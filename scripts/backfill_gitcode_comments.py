# -*- coding: utf-8 -*-
"""GitCode 评论回填（issue 级批量 + PR 按仓/按需）。

背景：P0 只拉了 metadata（`fetch_comments=false`），raw 里 comments 全为空。
本脚本用 GitCode 仓库级 `/issues/comments` 批量补 issue 评论，PR 评论按
`/pulls/{n}/comments` 逐 PR 补（可选仓库）；默认过滤 robot/CI 评论（可用
`--include-bots` 保留全部），写入与现有 raw 一致的 `comments/{n}.json`。

用法（项目根）：
    python scripts/backfill_gitcode_comments.py --issue-comments
    python scripts/backfill_gitcode_comments.py --pr-comments cann/hccl,cann/hixl,memcache,memfabric
    python scripts/backfill_gitcode_comments.py --dry-run --repos memcache

之后需重跑 build_kb --skip-pull（会 recanonicalize 并只重嵌内容变化的文档）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm_kb.config import AppConfig  # noqa: E402

BOT_RE = re.compile(
    r"(?:^|[-_])(?:robot|bot)(?:$|[-_])"
    r"|^i-am-a-robot$|^atlasaccount\d*$|^cann-ci$|^ascend-ci$|^gitcode-ci$"
    r"|^pipeline$|^codecheck$|^review-robot$",
    re.I,
)


def _is_bot(comment: dict) -> bool:
    login = str(((comment.get("user") or {}).get("login")) or "")
    return bool(login and BOT_RE.search(login))


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _fetch_pages(puller, url: str, params: dict, what: str, max_pages: int = 10000) -> list[dict]:
    out: list[dict] = []
    page = 1
    while page <= max_pages:
        p = dict(params)
        p["page"] = page
        r = puller._get(url, params=p)
        body = r.json()
        if isinstance(body, dict):
            for k in ("items", "comments", "data"):
                if isinstance(body.get(k), list):
                    body = body[k]
                    break
        if not isinstance(body, list):
            raise RuntimeError(f"{what} 响应不是列表: {str(body)[:160]}")
        if not body:
            break
        out.extend(x for x in body if isinstance(x, dict))
        if len(body) < int(p.get("per_page", 100)):
            break
        page += 1
    return out


def backfill_issues(puller, include_bots: bool, dry: bool) -> dict:
    repo = puller.repo
    raw = puller.raw_dir
    issues_dir = raw / "issues"
    comments_dir = raw / "comments"
    if not issues_dir.exists():
        return {"pages": 0, "comments": 0, "docs": 0, "written": 0}
    known = {p.stem for p in issues_dir.glob("*.json")}
    url = f"{puller.base}/repos/{repo}/issues/comments"
    print(f"[comments] {puller.id}: 拉 issue 评论（仓库级批量）...", flush=True)
    all_comments = _fetch_pages(puller, url, {"per_page": 100, "sort": "created", "direction": "asc"},
                                f"{repo} issues/comments")
    grouped: dict[str, list[dict]] = {}
    kept = bots = 0
    for c in all_comments:
        target = (c.get("target") or {}).get("issue") or {}
        n = str(target.get("number") or "")
        if not n or n not in known:
            continue
        if not include_bots and _is_bot(c):
            bots += 1
            continue
        grouped.setdefault(n, []).append(c)
        kept += 1
    written = 0
    for n, cs in grouped.items():
        # 按时间升序（若 API 顺序已升序则保持；缺失时间排前）
        cs.sort(key=lambda c: str(c.get("created_at") or ""))
        if not dry:
            _write_json(comments_dir / f"{n}.json", cs)
        written += 1
    print(f"[comments] {puller.id}: 评论 {len(all_comments)}，保留 {kept}（过滤 bot {bots}），"
          f"写入 issue {written}", flush=True)
    return {"pages": 0, "comments": len(all_comments), "kept": kept, "bots": bots,
            "docs": len(grouped), "written": written}


def backfill_prs(puller, include_bots: bool, dry: bool, min_notes: int = 1) -> dict:
    repo = puller.repo
    raw = puller.raw_dir
    prs_dir = raw / "prs"
    comments_dir = raw / "comments"
    if not prs_dir.exists():
        return {"prs": 0, "comments": 0, "kept": 0, "bots": 0, "written": 0}
    todo = []
    for p in prs_dir.glob("*.json"):
        try:
            x = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if int(x.get("notes") or 0) >= max(1, min_notes):
            todo.append(p.stem)
    todo.sort(key=lambda s: int(s) if s.isdigit() else 0)
    print(f"[comments] {puller.id}: 需补 PR 评论 {len(todo)} 个（notes>={min_notes}）...", flush=True)
    total = kept = bots = written = 0
    t0 = time.time()
    for i, n in enumerate(todo, 1):
        try:
            cs = _fetch_pages(puller, f"{puller.base}/repos/{repo}/pulls/{n}/comments",
                              {"per_page": 100, "sort": "created", "direction": "asc"},
                              f"{repo} pulls/{n}/comments")
        except Exception as e:
            print(f"[comments] {puller.id}: PR #{n} 拉取失败：{type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        total += len(cs)
        keep = [c for c in cs if include_bots or not _is_bot(c)]
        bots += len(cs) - len(keep)
        if keep:
            keep.sort(key=lambda c: str(c.get("created_at") or ""))
            if not dry:
                _write_json(comments_dir / f"{n}.json", keep)
            kept += len(keep)
            written += 1
        if i % 100 == 0:
            print(f"[comments] {puller.id}: PR {i}/{len(todo)}，评论 {total}，保留 {kept}，"
                  f"已写 {written}，{time.time()-t0:.0f}s", flush=True)
    print(f"[comments] {puller.id}: PR {len(todo)} 个，评论 {total}，保留 {kept}（过滤 bot {bots}），"
          f"写入 {written}", flush=True)
    return {"prs": len(todo), "comments": total, "kept": kept, "bots": bots, "written": written}


def main() -> int:
    ap = argparse.ArgumentParser(description="GitCode 评论回填（issue 批量 + PR 可选仓库）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--repos", default="", help="逗号分隔的 source id（默认全部 gitcode 源）")
    ap.add_argument("--issue-comments", action="store_true", default=False)
    ap.add_argument("--no-issue-comments", dest="issue_comments", action="store_false")
    ap.add_argument("--pr-comments", default="", help="逗号分隔的 source id（对这些仓逐 PR 补评论）")
    ap.add_argument("--pr-min-notes", type=int, default=1)
    ap.add_argument("--include-bots", action="store_true", help="不过滤 robot/CI 评论")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = AppConfig.load(args.config, require_keys=False)
    from vllm_kb.sources import build_sources

    srcs = [s for s in build_sources(cfg) if s.type == "gitcode"]
    want = {x.strip() for x in args.repos.split(",") if x.strip()} if args.repos else None
    if want:
        srcs = [s for s in srcs if s.id in want or s.puller.repo in want]
    by_id = {s.id: s for s in srcs}
    pr_want = [x.strip() for x in args.pr_comments.split(",") if x.strip()]
    if args.issue_comments:
        for s in srcs:
            backfill_issues(s.puller, args.include_bots, args.dry_run)
    for rid in pr_want:
        s = by_id.get(rid)
        if s is None:
            print(f"[comments] 未找到 PR 评论目标来源: {rid}", file=sys.stderr)
            continue
        backfill_prs(s.puller, args.include_bots, args.dry_run, args.pr_min_notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
