# -*- coding: utf-8 -*-
"""GitCode issue↔PR 关联回填（issue 侧批量 / 推导 PR 侧）。

GitCode 没有仓库级关联列表；但每个 issue 有
`GET /repos/{o}/{r}/issues/{n}/pull_requests`（返回关联 PR 摘要），
比逐个 PR 调 `/pulls/{n}/issues` 更省（41k issues vs 133k PRs）。
本脚本：
  1. 对每个 issue 调一次关联接口；写 `raw/links/{issue}.json = {"prs":[...],"issues":[]}`；
  2. 用同一份结果反向生成 `raw/links/{pr}.json = {"prs":[],"issues":[...]}`（仅当该 PR
     raw 存在），PR 侧 `fixes` / issue 侧 `fixed_by` / `crossrefs` 都能落到 canonical；
  3. 不写评论；默认全量 GitCode 源，可用 `--repos` 限仓；`--dry-run` 只统计。

之后跑 `build_kb.py --skip-pull`（只改 extra 的关联字段 → meta_refresh，不重嵌）
再 `build_graph.py`，即可产生 FIXES/REFERENCES 边。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm_kb.config import AppConfig  # noqa: E402


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def backfill_source(src, dry: bool = False) -> dict:
    from vllm_kb.gitcode_pull import _link_items

    puller = src.puller
    raw = puller.raw_dir
    issues_dir = raw / "issues"
    prs_dir = raw / "prs"
    links_dir = raw / "links"
    if not issues_dir.exists():
        return {"issues": 0, "linked_issues": 0, "pr_links": 0, "links": 0, "errors": 0}
    nums = sorted((int(p.stem) for p in issues_dir.glob("*.json") if p.stem.isdigit()))
    print(f"[links] {puller.id}: issues {len(nums)}（issue 侧关联）...", flush=True)
    stats = {"issues": len(nums), "linked_issues": 0, "links": 0, "pr_links": 0,
             "pr_files": 0, "errors": 0}
    pr_issues: dict[int, list[dict]] = {}
    t0 = time.time()
    for i, n in enumerate(nums, 1):
        issue = _read_json(issues_dir / f"{n}.json", {})
        issue_summary = puller._link_summary(issue, is_pr=False) or {
            "number": n, "title": issue.get("title") or "", "state": issue.get("state") or "",
            "is_pr": False, "repo": puller.repo, "html_url": issue.get("html_url") or "",
            "user": "", "created_at": issue.get("created_at"), "updated_at": issue.get("updated_at"),
        }
        url = f"{puller.base}/repos/{puller.repo}/issues/{n}/pull_requests"
        try:
            r = puller._get(url)
            items = _link_items(r.json())
        except Exception as e:
            stats["errors"] += 1
            print(f"[links] {puller.id}: issue #{n} 关联拉取失败：{type(e).__name__}: {str(e)[:100]}", flush=True)
            continue
        prs = []
        for obj in items:
            s = puller._link_summary(obj, is_pr=True)
            if not s:
                continue
            prs.append(s)
            pr_num = int(s["number"])
            if pr_num and s.get("repo") == puller.repo:
                pr_issues.setdefault(pr_num, []).append(issue_summary)
        if prs:
            stats["linked_issues"] += 1
            stats["links"] += len(prs)
            if not dry:
                _write_json(links_dir / f"{n}.json", {"prs": prs, "issues": []})
        if i % 100 == 0:
            print(f"[links] {puller.id}: issue {i}/{len(nums)}；有关联 {stats['linked_issues']}，"
                  f"关联数 {stats['links']}，错误 {stats['errors']}，{time.time()-t0:.0f}s", flush=True)
    # 反向写 PR links（合并已有内容，避免覆盖历史 PR 侧证据）
    for pr_num, issue_list in pr_issues.items():
        if not (prs_dir / f"{pr_num}.json").exists():
            continue
        stats["pr_links"] += len(issue_list)
        stats["pr_files"] += 1
        if dry:
            continue
        path = links_dir / f"{pr_num}.json"
        old = _read_json(path, {})
        old_issues = old.get("issues") if isinstance(old, dict) and isinstance(old.get("issues"), list) else []
        seen = {(x.get("repo"), x.get("number")) for x in old_issues if isinstance(x, dict)}
        merged = list(old_issues)
        for iss in issue_list:
            k = (iss.get("repo"), iss.get("number"))
            if k not in seen:
                merged.append(iss)
                seen.add(k)
        old_prs = old.get("prs") if isinstance(old, dict) and isinstance(old.get("prs"), list) else []
        _write_json(path, {"prs": old_prs, "issues": merged})
    print(f"[links] {puller.id}: 有关系 issue {stats['linked_issues']}，关联 {stats['links']}，"
          f"PR 反向 {stats['pr_files']} 文件/{stats['pr_links']} 关联，错误 {stats['errors']}，"
          f"{time.time()-t0:.0f}s", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="GitCode issue↔PR 关联回填（issue 侧）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--repos", default="", help="逗号分隔 source id（默认全部 gitcode 源）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = AppConfig.load(args.config, require_keys=False)
    from vllm_kb.sources import build_sources
    srcs = [s for s in build_sources(cfg) if s.type == "gitcode"]
    want = {x.strip() for x in args.repos.split(",") if x.strip()} if args.repos else None
    if want:
        srcs = [s for s in srcs if s.id in want or s.puller.repo in want]
    total = {"links": 0, "themes": 0}
    for s in srcs:
        st = backfill_source(s, dry=args.dry_run)
        total["links"] += st.get("links", 0)
        total["themes"] += st.get("linked_issues", 0)
    print(f"[links] 全部完成：关联 {total['links']} 条，涉及 {total['themes']} 个 issue；"
          f"sources={[s.id for s in srcs]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
