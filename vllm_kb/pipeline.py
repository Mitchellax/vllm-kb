"""采集入库流水线：多来源 -> 统一 canonical -> 增量入库（逐来源处理）。

设计要点：
- 数据源可配置（github / markdown / excel ...），见 config.json 的 sources 与 vllm_kb/sources.py；
- **逐来源处理**：每个来源 拉取 -> canonical -> 追加统一 canonical -> 入库 完成后才处理下一个，
  这样全量马拉松（vllm 数万条、数十小时）期间，先完成的来源（vllm-ascend）立即可用；
- 每个来源的原始数据独立分目录存储（data/raw/{source_id}/...）；canonical 统一单文件；
- 拉取只落原始数据 + checkpoint（断点续传）；canonical 可再生成（换逻辑无需重拉）；
- 入库双哈希增量（见 ingest）：内容未变跳过、仅元数据变化不重嵌。

用法（在项目根）：
    python -m vllm_kb.pipeline                # 全流程（拉取 + 再生 + 增量入库）
    python -m vllm_kb.pipeline --skip-pull    # 不拉取，只用现有原始数据
    python -m vllm_kb.pipeline --limit 100    # 本次拉取条数上限（作用于 github 来源）
    python -m vllm_kb.pipeline                  # 常规拉取（单入口：水位线自动分派增量/全量）
    python -m vllm_kb.pipeline --pull-missing # 补差拉取：跳过已有（raw/checkpoint），只拉缺失
    python -m vllm_kb.pipeline --numbers 9749,9750  # REST 单条补拉指定编号（隐含 missing）
    python -m vllm_kb.pipeline --numbers 9749,9750 --force-numbers  # 强制重拉（已存在也覆盖）
    python -m vllm_kb.pipeline --rebuild      # 清库后全量重建（换 embedding 模型时）
    python -m vllm_kb.pipeline --strict       # 任一来源失败即退 1（CI/严格流水线）
    只再生 canonical（不入库）：scripts/build_canonical.py（提取逻辑升级后供建图用）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import AppConfig
from .embed import EmbeddingClient
from .ingest import ingest_docs
from .models import KbDocument
from .sources import BaseSource, build_sources
from .vectorstore import build_vector_store


def _attach_rel_dirs(src: BaseSource, docs: list[KbDocument]) -> None:
    """给文件来源文档附加 `extra.rel_src`（来源 id）与 `extra.rel_dir`（imports 第一层子目录）。

    审核台文件夹分组用；组名在 UI 侧组合为 `来源id\\子目录`（如 `pdf\\support官方文档`），
    根级文件显示来源 id（如 `pdf`）——**不同导入来源天然区分**（同子目录名的两个来源
    不会混在一组）。

    - rel_src：**该来源全部文档**都标记（含资产层回退件——分组显示"来源id（资产回退）"，
      不再与网络来源混在"未分组"里）；
    - rel_dir：仅 imports 下的文件有（根级 ""，深层折叠到第一层）；资产回退/网络来源没有；
    - **管理员侧专用元数据**：检索出口 `_sanitize_extra` 白名单不透出（目录名可能含
      客户/项目名，与 source_id 不可读指纹是同一安全约束）；
    - 单点生效（两个汇聚处调用），不侵入各 canonicalize 实现；重扫发现层只是文件枚举
      （微秒级），且**不复用 discover()**——避免重复打印 stray 诊断；
    - 落 canonical 后 meta_hash 变化、embed_hash 不变 → 走 meta_refresh（不重嵌入），
      与标签候选刷新同一安全路径。
    """
    kind = getattr(src, "kind", None)
    import_dir = getattr(src, "import_dir", None)
    # 类型守卫（Mock 来源/网络来源没有真 Path 的 import_dir 或没有 kind.patterns 元组）
    if (not isinstance(import_dir, Path) or not docs
            or not isinstance(getattr(kind, "patterns", None), tuple)):
        return
    from .source_files import DiscoverSpec, rel_dirs_by_sid

    mapping = rel_dirs_by_sid(DiscoverSpec(
        patterns=kind.patterns, import_path=import_dir,
        assets_dir=src.resolve(f"data/assets/{kind.asset_sub}"),
        sid_prefix=kind.sid_prefix))
    n = 0
    for d in docs:
        d.extra["rel_src"] = src.id
        first = mapping.get(d.source_id)
        if first is not None:
            d.extra["rel_dir"] = first
            n += 1
    print(f"[build] 来源 {src.id} ({src.type}) 目录分组 {n}/{len(docs)} 篇（来源标记全量）")


def collect_docs(cfg: AppConfig, pull: bool, limit: int | None) -> list[KbDocument]:
    """遍历生效数据源：pull（可选）+ canonicalize，合并所有来源的文档。

    每个来源独立 try/except：某个来源的网络故障（如 GitHub API 返回非 JSON
    响应/代理错误/限流）不会影响其他来源（如本地 PDF/Markdown），日志中会警告但
    不中断流水线。
    """
    sources = build_sources(cfg)
    # mirror 前提校验：sid 前缀按 kind 划分，同 kind 多来源时首轮存量对账无法区分
    # 文档归属（会误把其他来源的存量文档计入缺席）——mirror 语义要求该 kind 唯一来源
    _mirror_types = [s.cfg.type for s in sources
                     if str(getattr(s.cfg, "deletion_policy", "keep") or "keep") == "mirror"]
    _dup = sorted({t for t in _mirror_types if _mirror_types.count(t) > 1})
    if _dup:
        print(f"[warn] mirror 来源类型重复: {_dup}——mirror 语义要求该类型的导入路径唯一，"
              f"否则存量对账会误计其他来源的文档，请改回 keep 或合并来源", flush=True)
    all_docs: list[KbDocument] = []
    for src in sources:
        try:
            if pull:
                n = src.pull(limit=limit)
                print(f"[build] 来源 {src.id} ({src.type}) 拉取新增 {n} 条")
            docs = src.canonicalize()
            if docs:
                _attach_rel_dirs(src, docs)
            # mirror 来源对账（deletion_policy=mirror，本地原始数据优先，见
            # docs/archive/DESIGN-audited-git-source.md）：缺席→宽限→墓碑删除；复活→解除墓碑。
            # keep 来源（默认）完全不经此路径。
            if str(getattr(src.cfg, "deletion_policy", "keep") or "keep") == "mirror":
                try:
                    from .review import default_review_path
                    from .source_sync import reconcile_mirror_source
                    rr = reconcile_mirror_source(
                        cfg, src.id, [d.source_id for d in docs],
                        cfg.resolve(cfg.storage.sqlite_path), default_review_path(cfg),
                        sid_prefix=src.kind.sid_prefix)
                    print(f"[sync:{src.id}] 对账: 回撤 {len(rr['withdrawn'])} · "
                          f"宽限中 {len(rr['grace'])} · 解除墓碑 {len(rr['untombstoned'])}"
                          + ("（首轮建快照）" if rr["first_round"] else ""), flush=True)
                    if rr["withdrawn"]:
                        print(f"[sync:{src.id}] 已回撤: {rr['withdrawn']}", flush=True)
                except Exception as e:
                    print(f"[warn] 来源 {src.id} 对账失败（不影响入库）: "
                          f"{type(e).__name__}: {e}", flush=True)
            print(f"[build] 来源 {src.id} ({src.type}) canonical {len(docs)} 条")
            all_docs.extend(docs)
        except NotImplementedError as e:
            print(f"[warn] 来源 {src.id} ({src.type}) 未实现，跳过：{e}")
        except Exception as e:
            print(f"[warn] 来源 {src.id} ({src.type}) 异常跳过：{type(e).__name__}: {e}",
                  flush=True)
    return all_docs


def write_unified_canonical(cfg: AppConfig, docs: list[KbDocument]) -> int:
    """把多来源文档合并写入统一 canonical 单文件（按 source_id 去重，覆盖写）。"""
    from .models import doc_to_json

    path = cfg.resolve(cfg.storage.canonical_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            if doc.source_id in seen:
                continue
            seen.add(doc.source_id)
            f.write(doc_to_json(doc) + "\n")
    print(f"[build] 统一 canonical {len(seen)} 条 -> {path}")
    return len(seen)


def upsert_unified_canonical(cfg: AppConfig, docs: list[KbDocument]) -> dict:
    """把单来源文档按 source_id **upsert** 到统一 canonical（逐来源处理时用，不覆盖其他来源）。

    - source_id 不存在 → 追加（新增）；
    - 行内容与旧行相同 → 跳过（幂等，不重写）；
    - 行内容不同（如**修改过的 PDF**）→ 覆盖更新——canonical 是 --rebuild 的唯一事实源，
      修改必须回写，否则全量重建会回退旧内容。
    返回 {"added": int, "updated": int, "skipped": int}。
    """
    from .models import doc_to_json

    # 删除墓碑：审核台删除的文档不再回流 canonical（否则 --rebuild 会从旧行复活）
    from .review import default_review_path, load_tombstones
    tombs = load_tombstones(default_review_path(cfg))
    if tombs:
        before = len(docs)
        docs = [d for d in docs if d.source_id not in tombs]
        if len(docs) < before:
            print(f"[canonical] 跳过 {before - len(docs)} 篇已删除文档（墓碑，不入 canonical）",
                  flush=True)

    path = cfg.resolve(cfg.storage.canonical_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, str] = {}  # source_id -> 行内容（保留原行序，新增追加末尾）
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                sid = json.loads(line).get("source_id", "")
            except Exception:
                sid = ""
            if sid:
                existing[sid] = line
    added = updated = 0
    changed: list[str] = []
    for doc in docs:
        new_line = doc_to_json(doc)
        sid = doc.source_id
        old = existing.get(sid)
        if old is None:
            existing[sid] = new_line
            added += 1
        elif old != new_line:
            existing[sid] = new_line
            updated += 1
            changed.append(sid)
        # 内容相同：跳过（幂等）
    with open(path, "w", encoding="utf-8") as f:
        for line in existing.values():
            f.write(line + "\n")
    skipped = max(0, len(docs) - added - updated)
    note = ""
    if changed:
        shown = ", ".join(changed[:5])
        note = f"（更新 {len(changed)} 条: {shown}{'…' if len(changed) > 5 else ''}）"
    print(f"[build] canonical upsert：新增 {added} / 更新 {updated} / 跳过 {skipped}"
          f"{note}（累计 {len(existing)}）-> {path}")
    return {"added": added, "updated": updated, "skipped": skipped}


def process_source(src: BaseSource, cfg: AppConfig, pull: bool, limit: int | None,
                   missing: bool = False,
                   numbers: list[int] | None = None,
                   force_numbers: bool = False,
                   since: str | None = None,
                   quick: bool = False) -> dict:
    """处理单个来源：拉取(可选) -> canonical -> 追加统一 canonical -> 增量入库。

    since：增量窗口起点显式覆盖（仅 GitHub 来源生效）——水位线修复/历史补采用
    （正常拉取不要传，避免重复翻大窗口）。
    quick：本次窗口走查切大页传输（GitHub 源切 graphql，REST 配额消耗最小）——
    大窗口补采加速用；文件型来源无传输概念，quick 回落常规拉取。
    """
    if pull:
        # 拉取意图按能力方法分派（BaseSource 默认实现兜底，不再 isinstance 分支）：
        # numbers > missing > 常规拉取（单入口：水位线自动分派增量/全量）。
        # quick 是常规拉取的传输修饰（大页加速），不是独立意图。
        if numbers:
            n = src.pull_numbers(numbers, force=force_numbers, limit=limit)
        elif missing:
            n = src.pull_missing(limit=limit)
        elif quick:
            n = src.pull_quick(limit=limit, since=since)
        else:
            n = src.pull(limit=limit, since=since)
        print(f"[build] 来源 {src.id} ({src.type}) 拉取新增 {n} 条")
    docs = src.canonicalize()
    if docs:
        _attach_rel_dirs(src, docs)
    print(f"[build] 来源 {src.id} ({src.type}) canonical {len(docs)} 条")
    if not docs:
        return {"pulled": 0, "docs": 0}
    upsert_unified_canonical(cfg, docs)
    embed_client = EmbeddingClient(cfg.embedding)
    vector_store = build_vector_store(cfg)
    stats = ingest_docs(cfg, docs, embed_client, vector_store)
    stats["chunks_in_store"] = vector_store.count()
    # 后端标识进汇总：回退后端用的是**另一个库**，跑完必须能从汇总里看出来
    stats["vector_backend"] = getattr(vector_store, "backend_name", "?")
    print(f"[build] 来源 {src.id} 入库完成: {stats}")
    return stats


def run_build(cfg: AppConfig, pull: bool = True, limit: int | None = None,
              missing: bool = False,
              numbers: list[int] | None = None,
              force_numbers: bool = False, since: str | None = None,
              quick: bool = False) -> dict:
    """逐来源处理（先配置在前的来源）。全量马拉松期间，先完成的来源立即可用。

    **来源级隔离**（部署韧性）：任一来源失败只打印告警并**继续处理其余来源**，不中止
    整个构建。理由：本地文件来源（PDF/md/Word/Excel）不依赖网络，GitHub 抖动时它们的
    数据与入库不该被一起放弃；而且中止会把"已成功入库的来源成果"也变成一次失败部署。

    失败详情进返回值的 `failed`，由调用方决定退出码（见 `_report_and_exit`）：
    部分失败=降级继续，**全部失败**才算致命。
    """
    grand = {"pulled": 0, "ingested_docs": 0, "sources_ok": 0, "failed": [],
             "vector_backends": set()}
    for src in build_sources(cfg):
        try:
            stats = process_source(src, cfg, pull, limit,
                                   missing=missing, numbers=numbers,
                                   force_numbers=force_numbers, since=since,
                                   quick=quick)
            grand["pulled"] += stats.get("pulled", 0)
            grand["ingested_docs"] += stats.get("docs", 0)
            if stats.get("vector_backend"):
                grand["vector_backends"].add(stats["vector_backend"])
            grand["sources_ok"] += 1
        except NotImplementedError as e:
            print(f"[warn] 来源 {src.id} ({src.type}) 未实现，跳过：{e}")
        except Exception as e:  # noqa: BLE001 —— 来源级隔离：单个来源失败不拖垮整轮
            print(f"\n[warn] ⚠️  来源 {src.id} ({src.type}) 失败，**已降级继续**其余来源："
                  f"{type(e).__name__}: {e}\n", flush=True)
            grand["failed"].append({"id": src.id, "type": src.type,
                                    "error": f"{type(e).__name__}: {e}"})
    grand["vector_backends"] = sorted(grand["vector_backends"])
    # 判重提速：把本次构建积累的 size+mtime→sha 缓存落盘（下次构建免重哈希未变文件）
    from .sources import save_sha_cache

    save_sha_cache()
    return grand


def _report_and_exit(grand: dict, strict: bool) -> None:
    """按来源级隔离的结果决定退出码（部署脚本据此判断要不要人工介入）。

    - 全部来源成功 → 0；
    - **部分来源失败（降级）** → 0：数据可用、失败来源的既有数据未受影响，下次
      update/deploy 从 checkpoint 续传即可补上；`--strict` 时退 1（严格流水线/CI 用）；
    - **所有来源都失败** → 1：真正致命（数据源/密钥/网络问题，本轮没有任何可用产出）。
    """
    failed = grand.get("failed") or []
    if not failed:
        return
    detail = "\n".join(f"  ❌ {f['id']} ({f['type']}): {f['error']}" for f in failed)
    if not grand.get("sources_ok"):
        print("[build] 💥 **所有来源均失败**：本轮没有产出任何可用数据。"
              "请检查数据源/密钥/网络后重跑（断点续传，不会重复劳动）。")
        print(detail)
        sys.exit(1)
    print(f"[build] ⚠️  本轮**降级完成**：{grand['sources_ok']} 个来源成功、"
          f"{len(failed)} 个失败——失败来源的既有数据未受影响（不删文档），"
          f"下次 update/deploy 会从 checkpoint 续传：")
    print(detail)
    if strict:
        print("[build] --strict：有来源失败即视为失败。")
        sys.exit(1)
    print("[build] 提示：本地文件来源不受网络影响；GitHub 类失败多为链路/配额，重跑即可续传。")


def main() -> None:
    ap = argparse.ArgumentParser(description="vllm-kb 采集入库流水线（多数据源，逐来源处理）")
    ap.add_argument("--config", default=None, help="config.json 路径（默认项目根 config.json）")
    ap.add_argument("--skip-pull", action="store_true", help="跳过拉取，用现有原始数据再生并入库")
    ap.add_argument("--limit", type=int, default=None, help="本次拉取条数上限（覆盖 github 来源配置）")
    ap.add_argument("--incremental", action="store_true",
                    help="（兼容别名，无行为差异）2026-12 单入口后增量即默认行为："
                         "水位线存在走时间窗增量，缺失自动全量枚举建立水位线")
    ap.add_argument("--since", default=None, metavar="ISO8601",
                    help="显式覆盖增量窗口起点（如 2026-08-20T00:00:00Z）。"
                         "用途：水位线修复/历史补采——正常拉取不要传，避免重复翻大窗口。"
                         "窗口按 updatedAt 定义，建议比预期缺口起点再早几天以覆盖边界条目")
    ap.add_argument("--quick", action="store_true",
                    help="本次窗口走查切 GraphQL 大页（内联评论，REST 配额消耗最小）——"
                         "大窗口补采（常与 --since 搭配）加速用；不改 incremental_transport "
                         "配置；文件型来源忽略")
    ap.add_argument("--pull-missing", action="store_true",
                    help="对账审计动词：从头枚举，跳过 raw/checkpoint 已有编号，只拉缺失"
                         "（补历史旧条目；与 --incremental 互斥）")
    ap.add_argument("--numbers", default=None, metavar="N1,N2,...",
                    help="REST 单条补拉指定编号（如 9749,9750；隐含 missing 语义，"
                         "不需要 GraphQL token；与 --incremental 互斥）")
    ap.add_argument("--force-numbers", action="store_true",
                    help="与 --numbers 搭配：忽略 raw/checkpoint 已有记录，强制重拉指定编号"
                         "（覆盖 raw 与评论，刷新 checkpoint 时间戳；用于已知状态变化的编号）")
    ap.add_argument("--rebuild", action="store_true",
                    help="高危：清空向量库与 SQLite 后全量重建（需交互确认，或加 --yes）")
    ap.add_argument("--yes", action="store_true",
                    help="跳过 --rebuild 的确认提示（自动化/无人值守用）")
    ap.add_argument("--strict", action="store_true",
                    help="严格模式：任一来源失败即退出码 1（默认只有**所有**来源都失败才退 1；"
                         "部分失败属降级完成，数据仍可用）")
    from .net import DEFAULT_GITHUB_BASE

    ap.add_argument("--insecure", action="store_true",
                    help="跳过 SSL 证书校验（真实业务环境自签证书/SSL 被禁；亦可用环境变量 VLLM_KB_INSECURE=1）")
    ap.add_argument("--github-base", default=None,
                    help=f"GitHub API 镜像前缀（默认 {DEFAULT_GITHUB_BASE}；亦可用环境变量 VLLM_KB_GITHUB_BASE）")
    args = ap.parse_args()
    # 互斥校验：增量（时间窗）与补差（缺失）是两种拉取策略
    if args.incremental and (args.pull_missing or args.numbers):
        ap.error("--incremental 与 --pull-missing / --numbers 互斥（拉取策略二选一）")
    if args.numbers and args.skip_pull:
        ap.error("--numbers 需要拉取，与 --skip-pull 互斥")
    if args.force_numbers and not args.numbers:
        ap.error("--force-numbers 需要 --numbers（强制重拉指定编号）")
    numbers: list[int] | None = None
    if args.numbers:
        try:
            numbers = [int(x.strip()) for x in args.numbers.split(",") if x.strip()]
        except ValueError:
            ap.error(f"--numbers 需为逗号分隔的数字列表: {args.numbers}")
        if not numbers:
            ap.error("--numbers 不能为空")
    # CLI 参数 > 环境变量（与 net 统一入口语义一致）：注入环境变量，让后续构造的
    # GithubPuller（读 insecure_from_env / VLLM_KB_GITHUB_BASE）生效。
    if args.insecure:
        os.environ["VLLM_KB_INSECURE"] = "1"
        print("[build] --insecure：跳过 SSL 证书校验（真实业务环境）")
    if args.github_base:
        os.environ["VLLM_KB_GITHUB_BASE"] = args.github_base

    cfg = AppConfig.load(args.config)
    if args.rebuild:
        from .ingest import rebuild

        _confirm_rebuild(args.yes)
        stats = rebuild(cfg)
        print(f"[build] 全量重建完成: {stats}")
        return
    grand = run_build(cfg, pull=not args.skip_pull, limit=args.limit,
                      missing=args.pull_missing,
                      numbers=numbers, force_numbers=args.force_numbers,
                      since=args.since, quick=args.quick)
    print(f"[build] 本轮汇总: {grand}")
    print("[build] 提示：中途 Ctrl-C 后重跑同一命令即断点续传；逐来源处理，先完成的来源已可用。")
    _report_and_exit(grand, strict=args.strict)


def _confirm_rebuild(yes: bool) -> None:
    """--rebuild 高危确认：清空向量库 + 删除 kb.sqlite3 后全量重嵌。

    - TTY 交互：输入 y/yes 确认，否则中止；
    - 非 TTY（agent/CI/管道）：必须 --yes，否则拒绝执行——避免无人值守时
      误触发几十小时的全量重嵌入。
    """
    print(
        "[告警] --rebuild 是高危操作：将清空向量库（lancedb）并删除 kb.sqlite3，\n"
        "      然后从 canonical.jsonl 全量重新分块 + 嵌入（66K 文档约数小时）。\n"
        "      canonical/raw/图/审核库不受影响；中断后重跑仍会先清空再重建。"
    )
    if yes:
        print("[build] --yes：跳过确认，开始重建 …")
        return
    if not sys.stdin.isatty():
        print("[build] 非交互环境（agent/管道）执行 --rebuild 需要 --yes，已中止。")
        sys.exit(3)
    try:
        ans = input("确认清空并全量重建？输入 y 继续，其余中止: ").strip().lower()
    except EOFError:
        ans = ""
    if ans not in ("y", "yes"):
        print("[build] 已取消（未确认）。")
        sys.exit(3)


if __name__ == "__main__":
    main()
