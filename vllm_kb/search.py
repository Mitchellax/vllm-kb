"""检索：混合召回（向量 + FTS5）-> 组件配套扩展 -> 置信度重排 -> 证据输出。

- 向量召回：语义 top-k（LanceDB / Python 兜底）；
- 全文召回：SQLite FTS5（BM25），覆盖关键词精确匹配；
- 组件查询："vllm-ascend:0.18.0 GLM5.1 PD分离P节点挂死" 解析出 (组件, 版本, 语义词)，
  语义词用于嵌入；按组件配套矩阵反向展开（expand），把其他组件文档（如 vllm）
  按其配套版本参与打分——vllm 知识只记 vllm 自己的版本，通过配套关联到 vllm-ascend 提问；
- 重排：sim^gamma * confidence^(1-gamma)，每个文档按其生效版本参考动态计算置信度；
- 未解决兜底：无强匹配已解决问题时，优先列接近版本的未解决问题（含工程规避方案）。
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .companion import CompanionMatrix, parse_component_query
from .confidence import (
    ConfidenceBreakdown,
    compute_confidence,
    final_score,
    load_release_calendar,
    version_at_date,
    version_weight,
)
from .config import (
    AppConfig,
    lane_confidence_override,
    lane_for_source_type,
    lane_retrieval_cfg,
)
from .embed import EmbeddingClient
from .repos import repo_id_from_source_id, repo_matches
from .vectorstore import BaseVectorStore, ReadOnlyVectorStore, build_vector_store

_FTS_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+")


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    text: str
    title: str
    url: str
    similarity: float
    confidence: ConfidenceBreakdown
    final: float
    source: str  # vector | fts | both
    component: str = ""
    repo: str = ""  # 来源项目/仓库（vllm-ascend/vllm/mooncake/…；doc_* 为空）
    resolved: bool = True  # 是否已解决（closed/merged 且有 resolved_at）
    version_ref: str = ""  # 该文档打分时使用的生效版本参考（查询组件版本或配套版本）
    meta: dict[str, Any] = field(default_factory=dict)


class SearchEngine:
    # 熔断器参数：embedding 服务不可用时的降级节奏
    _EMBED_CIRCUIT_FAIL_THRESHOLD = 3    # 连续失败 N 次打开熔断
    _EMBED_CIRCUIT_OPEN_SECS = 60.0      # 熔断打开时长（期间零等待直接降级）
    _EMBED_QUERY_TIMEOUT = 5.0           # 查询用嵌入超时（入库仍用 config 的 60s）
    _EMBED_QUERY_RETRIES = 1             # 查询用嵌入重试次数

    def __init__(self, cfg: AppConfig, read_only: bool = False):
        """read_only=True：结构只读 —— SQLite mode=ro 连接 + 向量库只读包装，
        任何写路径（INSERT/UPDATE/向量写入）硬失败，供检索 API 使用。"""
        self.cfg = cfg
        self.read_only = read_only
        # 查询用嵌入客户端：快速失败（短超时少重试），避免 embedding 服务不可用时
        # 每次查询都等 config 的 60s×4 次重试——熔断打开期间更是零等待直接降级。
        # 入库路径（ingest）仍用 config.embedding 原值，保证大文本嵌入可靠。
        from .config import EmbeddingCfg

        qcfg = EmbeddingCfg.model_validate({
            **cfg.embedding.model_dump(),
            "timeout_seconds": self._EMBED_QUERY_TIMEOUT,
            "max_retries": self._EMBED_QUERY_RETRIES,
        })
        self.embed = EmbeddingClient(qcfg)
        store = build_vector_store(cfg)
        self.vector_store: BaseVectorStore = ReadOnlyVectorStore(store) if read_only else store
        self.sqlite_path: Path = cfg.resolve(cfg.storage.sqlite_path)
        self.companion: Optional[CompanionMatrix] = CompanionMatrix.load(
            cfg.storage.companion_file
        )
        self._conn: Optional[sqlite3.Connection] = None
        self._warned_no_version = False
        self._calendar_cache: dict[str, Optional[dict]] = {}  # slug -> 分仓日历（查询期现算上界用）
        self.last_context: dict[str, Any] = {}  # 最近一次查询的组件上下文（verify/agent 展示用）
        self._embed_error: Optional[str] = None  # 查询时 embedding 失败原因（降级提示）
        # 熔断状态
        self._embed_fail_streak = 0       # 连续失败次数
        self._embed_circuit_open_until = 0.0  # 熔断打开截止时间戳（0=未打开）
        self._embed_recovered = True      # 最近一次探测是否成功（用于关闭熔断）

    def _embed_available(self) -> bool:
        """熔断判断：打开期间直接返回 False（跳过 embed 调用，零等待降级）。"""
        return time.time() >= self._embed_circuit_open_until

    def _embed_succeeded(self) -> None:
        self._embed_fail_streak = 0
        self._embed_circuit_open_until = 0.0
        self._embed_error = None

    def _embed_failed(self, exc: Exception) -> None:
        self._embed_fail_streak += 1
        self._embed_error = str(exc)[:200]
        if self._embed_fail_streak >= self._EMBED_CIRCUIT_FAIL_THRESHOLD:
            self._embed_circuit_open_until = time.time() + self._EMBED_CIRCUIT_OPEN_SECS
            self._embed_error = (
                f"{self._embed_error} | 已熔断：embedding 服务不可用，"
                f"此后 {int(self._EMBED_CIRCUIT_OPEN_SECS)}s 内查询跳过向量召回（全文检索），"
                f"到期后自动探测恢复"
            )
            print(f"[warn] embedding 连续失败 {self._embed_fail_streak} 次，"
                  f"熔断 {int(self._EMBED_CIRCUIT_OPEN_SECS)}s（期间查询降级为全文检索）")

    @property
    def conn(self) -> sqlite3.Connection:
        if self.read_only:
            raise RuntimeError("只读模式下禁止使用可写连接，请用 _ro_conn()")
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.sqlite_path))
        return self._conn

    def _ro_conn(self) -> sqlite3.Connection:
        """URI 级只读 SQLite 连接：文件缺失或任何写操作都会抛错。"""
        uri = f"file:{self.sqlite_path.as_posix()}?mode=ro"
        return sqlite3.connect(uri, uri=True)

    def _repo_index_ready(self, conn: sqlite3.Connection) -> bool:
        """docs.repo 是否已回填（旧库全空 → 召回侧下推会误伤，需退化为扩容+后过滤）。"""
        try:
            row = conn.execute(
                "SELECT 1 FROM docs WHERE repo IS NOT NULL AND repo != '' LIMIT 1"
            ).fetchone()
            return row is not None
        except sqlite3.OperationalError:
            return False

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ---------------- 检索 ----------------

    def search(
        self,
        query: str,
        target_version: Optional[str] = None,
        now: Optional[datetime] = None,
        top_k: Optional[int] = None,
        filters: Optional[dict] = None,  # 如 {"status": "closed", "component": "vllm-ascend", "min_created": "..."}
        component: Optional[str] = None,
        version: Optional[str] = None,
        lane: Optional[str] = None,
        repo: Optional[str | list[str]] = None,
    ) -> list[SearchResult]:
        """检索。

        - 组件查询：query 形如 "vllm-ascend:0.18.0 GLM5.1 PD分离P节点挂死"，
          或显式传 component/version（优先于 query 前缀解析）；
        - target_version：普通（无组件）查询的版本参数，沿用旧语义。
        - lane：检索分道（"case" 案例 lane / "reference" 参考 lane / None 不过滤）。
          lane 是查询意图分组：手册与 issue 各自独立召回、打分、截断，互不挤占；
          分道派生规则与参数见 config.lane_for_source_type / lane_*_cfg。
          过滤词支持 device（机型，经设备词表归一）。
        """
        parsed_comp, parsed_ver, semantic = parse_component_query(query)
        comp = component or parsed_comp
        ver = version or parsed_ver
        semantic = semantic or query

        # repo 分面：逗号字符串/列表；"all" 在引擎层视为不过滤（API 层按配置决定是否允许）。
        repos: list[str] = []
        if repo:
            if isinstance(repo, str):
                raw = repo.strip()
                if raw.lower() != "all":
                    repos = [x.strip() for x in raw.split(",") if x.strip()]
            else:
                repos = [str(x).strip() for x in repo if str(x).strip()]
        # reference lane（手册/文档）不按 repo 过滤：doc_* 没有仓库归属
        repo_filter = repos if (repos and lane != "reference") else None

        # 生效的目标版本：组件查询用组件版本（每个文档按配套关系取自己的参考版本）；
        # 普通查询沿用 target_version 参数或配置默认。
        if comp is None:
            target_version = target_version or self.cfg.retrieval.default_target_version or None
            if target_version is None and not self._warned_no_version:
                self._warned_no_version = True
                print(
                    "[warn] 未指定目标版本/组件版本（w_ver 取默认值）："
                    "建议用 'vllm-ascend:0.18.0 问题描述' 或 target_version='0.26.0' 查询"
                )
        final_top_k = top_k or self.cfg.retrieval.final_top_k

        # 组件配套反向展开（"组件:版本" -> 其他组件 -> 配套版本列表）
        companion_ctx: dict[str, list[str]] = {}
        if comp and ver and self.companion:
            companion_ctx = self.companion.expand(comp, ver)
            if companion_ctx:
                detail = ", ".join(f"{k} {v}" for k, v in companion_ctx.items())
                print(f"[companion] {comp}:{ver} -> {detail}")
        self.last_context = {
            "component": comp,
            "version": ver,
            "semantic_query": semantic,
            "companions": companion_ctx,
            "repos": repo_filter or [],
        }

        # 查询向量：embedding 失败（无 key/网络/服务不可用）时优雅降级为 FTS-only 检索。
        # 熔断器：连续失败后短暂打开，期间跳过 embed 调用零等待降级；到期自动探测恢复。
        embed_ok = False
        if self._embed_available():
            try:
                q_vec = self.embed.embed(semantic)
                self._embed_succeeded()
                embed_ok = True
            except Exception as e:
                self._embed_failed(e)
                print(f"[warn] embedding 不可用（{type(e).__name__}: {str(e)[:80]}），降级为全文检索")

        # 分道参数：lane 生效时取该道的检索行为参数（互串/召回扩容/FTS 上限）与
        # 置信度覆盖；向量库无 lane 结构化列（旧库未回填）时按倍数扩容召回，
        # 再靠合并后的 lane 过滤补偿（召回池缩水由扩容抵消）。
        lcfg = lane_retrieval_cfg(self.cfg.retrieval, lane) if lane in ("case", "reference") else None
        recall_top_k = self.cfg.retrieval.vector_top_k
        if lcfg is not None and not getattr(self.vector_store, "has_lane_column", True):
            recall_top_k = max(top_k or self.cfg.retrieval.final_top_k,
                               int(self.cfg.retrieval.vector_top_k * lcfg.recall_multiplier))

        # 只读模式：本次查询用独立的只读 SQLite 连接（线程安全 + 写必败）
        conn = self._ro_conn() if self.read_only else self.conn

        # 多仓隔离：repo 过滤必须召回侧下推，否则 top-50 被其他仓占满会"误伤为空"。
        # 旧库尚未回填 repo 列（docs.repo 全空）时退化为扩容召回 + 后过滤。
        repo_ready = bool(repo_filter) and self._repo_index_ready(conn)
        push_repos = repo_filter if repo_ready else None
        if repo_filter and not repo_ready:
            recall_top_k = max(recall_top_k * 3, recall_top_k)

        # 1) 向量召回（embedding 可用时）
        vector_hits = {}
        if embed_ok:
            vector_hits = {
                h.id: h
                for h in self.vector_store.search(q_vec, recall_top_k, lane=lane,
                                                  repos=push_repos)
            }
        # 2) 全文召回（BM25），并与向量结果合并（只读连接仅在 FTS 阶段使用，用后即关）
        try:
            fts_hits = self._fts_search(semantic, self.cfg.retrieval.fts_top_k, conn=conn,
                                        lane=lane, sim_cap=lcfg.fts_sim_cap if lcfg else 0.5,
                                        repos=push_repos)
            merged: dict[str, dict] = {}
            for hid, hit in vector_hits.items():
                m = dict(hit.meta or {})
                # 旧向量 meta 可能无 repo（回填前）：按 doc_id 推导，保证后过滤/返回可用
                if not m.get("repo"):
                    m["repo"] = repo_id_from_source_id(
                        m.get("doc_id") or m.get("source_id") or "", self.cfg)
                # 向量路径的 chunk meta（入库时嵌入）不含 docs.extra 的验证状态——
                # 用 SQLite 补全 verification（expert/tested/unverified 参与置信度）
                try:
                    fm = self._doc_meta_from_fts(hit.text, hid, conn=conn)
                    if fm:
                        if fm.get("verification"):
                            m["verification"] = fm["verification"]
                        for _k in ("created_at", "updated_at", "resolved_at", "repo"):
                            if not m.get(_k) and fm.get(_k):
                                m[_k] = fm[_k]
                except Exception:
                    pass
                merged[hid] = {"sim": hit.score, "meta": m, "text": hit.text, "src": "vector"}
            for hid, (sim, text) in fts_hits.items():
                if hid in merged:
                    merged[hid]["src"] = "both"
                    merged[hid]["sim"] = max(merged[hid]["sim"], sim)
                else:
                    merged[hid] = {"sim": sim, "meta": self._doc_meta_from_fts(text, hid, conn=conn), "text": text, "src": "fts"}
        finally:
            if self.read_only:
                conn.close()

        # 3) 过滤
        # 3a) 分道兜底：召回侧下推失效（旧向量库无 lane 列）时，这里保证不串道
        if lane:
            merged = {
                hid: m for hid, m in merged.items()
                if lane_for_source_type(m["meta"].get("source_type", "")) == lane
            }
        # 3a-2) repo 兜底：旧库未回填 repo 列时召回侧未下推，这里按推导 repo 后过滤；
        # doc_* 手册没有仓库归属，不参与 repo 隔离。
        if repo_filter:
            merged = {
                hid: m for hid, m in merged.items()
                if (str(m["meta"].get("source_type", "")).startswith("doc_")
                    or repo_matches(m["meta"].get("repo", ""),
                                    m["meta"].get("doc_id", ""),
                                    repo_filter, self.cfg))
            }
        # 3b) 机型过滤（参考 lane 的结构化检索；经设备词表别名归一）
        if filters and "device" in filters:
            merged = {hid: m for hid, m in merged.items()
                      if self._device_match(m["meta"], filters["device"])}
        # 3c) 通用过滤（status/source_type/component/created/tags…）
        if filters:
            merged = {
                hid: m for hid, m in merged.items() if self._pass_filters(m["meta"], filters)
            }

        # 4) 置信度重排（每个文档按其生效版本参考计算）
        c_cfg = self.cfg.confidence
        lane_over = lane_confidence_override(c_cfg, lane) if lane else None
        if lane_over is not None:
            upd = {k: v for k, v in (
                ("gamma", lane_over.gamma),
                ("half_life_days", lane_over.half_life_days),
                ("time_floor", lane_over.time_floor),
            ) if v is not None}
            if upd:
                c_cfg = c_cfg.model_copy(update=upd)
        results = []
        for hid, m in merged.items():
            if m["sim"] < self.cfg.retrieval.min_similarity:
                continue
            meta = m["meta"]
            doc_comp = meta.get("component", "")
            span_min = meta.get("version_span_min")
            # version_span_max：**不读取库值**（历史列——旧版入库期日历推导的派生值曾造成
            # 跨仓库版本错配，如 vllm-ascend 文档出现 vllm 主仓版本号；该值不应再以数据属性
            # 形式出现）。"修复落地版本"上界一律查询期按文档仓库的分仓日历现算，仅参与打分。
            span_max = self._derive_span_max(meta)
            version_ref, w_ver = self._resolve_version_ref(
                doc_comp, span_min, span_max,
                comp, ver, companion_ctx,
            )
            if version_ref is None:
                version_ref = target_version
            conf = compute_confidence(
                created_at=meta.get("created_at"),
                resolved_at=meta.get("resolved_at"),
                status=meta.get("status", "open"),
                source_type=meta.get("source_type", "github_issue"),
                span_min=span_min,
                span_max=span_max,
                target_version=version_ref,
                now=now,
                cfg=c_cfg,
                # 不信任入库时存储的 reliability（可能早于 kind 规则生成）：
                # 查询时按字段 + kind 现场重算，保证 kind 降权始终生效
                kind=meta.get("kind"),
                # 验证状态（维度 B）：expert/tested/unverified 作为可靠度下限提升。
                # reference lane 不进排序分（手册的"权威"不是"相关"，verification 只作
                # 展示与平票裁决），案例 lane 维持现状。
                verification=(meta.get("verification")
                              if (lane_over is None or lane_over.verification_in_score)
                              else None),
                # 行为遥测反馈（历史可靠度 w_hist）：按 doc_id 查反馈表
                doc_id=meta.get("doc_id"),
            )
            resolved = meta.get("status") in ("closed", "merged") and bool(meta.get("resolved_at"))
            results.append(
                SearchResult(
                    chunk_id=hid,
                    doc_id=meta.get("doc_id", ""),
                    text=m["text"],
                    title=meta.get("title", ""),
                    url=meta.get("url", ""),
                    similarity=round(m["sim"], 4),
                    confidence=conf,
                    final=round(final_score(m["sim"], conf.score, c_cfg.gamma,
                                            w_hist=conf.w_hist, sigma=conf.sigma), 4),
                    source=m["src"],
                    component=doc_comp,
                    repo=str(meta.get("repo") or ""),
                    resolved=resolved,
                    version_ref=version_ref or "",
                    meta=meta,
                )
            )

        results.sort(key=lambda r: r.final, reverse=True)
        # 未解决兜底：没有强匹配的已解决问题时，优先列接近版本的未解决问题（含规避方案）
        if self.cfg.retrieval.prefer_unresolved_without_resolved:
            resolved_list = [r for r in results if r.resolved]
            unresolved_list = [r for r in results if not r.resolved]
            if resolved_list:
                best_resolved_sim = max(r.similarity for r in resolved_list)
                if best_resolved_sim < self.cfg.retrieval.resolved_min_similarity:
                    results = (
                        sorted(unresolved_list, key=lambda r: r.final, reverse=True)
                        + sorted(resolved_list, key=lambda r: r.final, reverse=True)
                    )
        if self.cfg.retrieval.dedupe_by_doc:
            # 同一文档的多个 chunk 只保留最高分的一条，避免占满结果位（长 issue 可能切出多块）
            seen: set[str] = set()
            deduped: list[SearchResult] = []
            for r in results:
                if r.doc_id in seen:
                    continue
                seen.add(r.doc_id)
                deduped.append(r)
            results = deduped
        return results[:final_top_k]

    # ---------------- 查询期版本上界（修复落地版本，仅打分用，不落库不返回） ----------------

    def _derive_span_max(self, meta: dict) -> Optional[str]:
        """resolved_at -> 该文档仓库日历的最近发布版（查询期现算，仅用于 w_ver）。

        不写入 meta、不随 API 返回：派生值是推断（resolved_at 对应最近发布版），
        不是文档声称的事实——入库期持久化曾导致跨仓库错配（vllm-ascend 文档
        出现 vllm 主仓版本号），故改为查询期按仓库选日历实时计算。
        """
        resolved = meta.get("resolved_at")
        if not resolved:
            return None
        cal = self._calendar_for(meta.get("doc_id") or "")
        if not cal:
            return None
        try:
            dt = datetime.fromisoformat(resolved.replace("Z", "+00:00"))
        except ValueError:
            return None
        return version_at_date(cal, dt)

    def _calendar_for(self, source_id: str) -> Optional[dict]:
        """按文档仓库选日历（分仓文件 release_calendar.{repo_slug}.json，--all-repos 生成）。

        仓库判定用 source_id 的 repo 段（github:vllm-project-xxx:...）；无法判定
        或文件缺失 -> None（不推导，w_ver 退化为无上界）。
        """
        if ":vllm-project-vllm-ascend:" in source_id:
            slug = "vllm-project-vllm-ascend"
        elif ":vllm-project-vllm:" in source_id:
            slug = "vllm-project-vllm"
        else:
            return None
        if slug not in self._calendar_cache:
            self._calendar_cache[slug] = load_release_calendar(
                self.cfg.resolve(f"data/compatibility/release_calendar.{slug}.json")
            )
        return self._calendar_cache[slug]

    def _resolve_version_ref(
        self,
        doc_component: str,
        span_min: Optional[str],
        span_max: Optional[str],
        query_component: Optional[str],
        query_version: Optional[str],
        companion_ctx: dict[str, list[str]],
    ) -> tuple[Optional[str], Optional[float]]:
        """确定该文档打分时的生效版本参考，返回 (version_ref, w_ver)。

        - 文档组件 == 查询组件：参考版本 = 查询版本；
        - 文档组件在配套矩阵中：参考版本 = 使 w_ver 最大的配套版本（反向配套关联）；
        - 否则：无参考（w_ver 取默认值）。
        """
        c = self.cfg.confidence
        if not query_component or not query_version:
            return None, None
        if doc_component == query_component:
            return query_version, version_weight(
                span_min, span_max, query_version, c.version_sigma, c.unknown_version_weight
            )
        candidates = companion_ctx.get(doc_component, [])
        if candidates:
            best = max(
                candidates,
                key=lambda cv: version_weight(
                    span_min, span_max, cv, c.version_sigma, c.unknown_version_weight
                ),
            )
            return best, version_weight(
                span_min, span_max, best, c.version_sigma, c.unknown_version_weight
            )
        return None, None

    # ---------------- FTS ----------------

    def _fts_search(self, query: str, limit: int, conn: Optional[sqlite3.Connection] = None,
                    lane: Optional[str] = None, sim_cap: float = 0.5,
                    repos: Optional[list[str]] = None) -> dict[str, tuple[float, str]]:
        """FTS5 短语匹配（查询侧 jieba 分词）；失败则退化为单 token 前缀。

        分词只作用于查询串与索引列（indexed_text），返回文本为原文（snippet 展示）。
        lane 生效时在 SQL 内 JOIN docs 下推分道过滤（过滤在 LIMIT 之前——先截断再过滤
        会让候选池系统性偏斜）；sim_cap 是 BM25 相似度饱和上限（reference lane 提高，
        让术语精确命中参与排序）。
        """
        from .fts_tokenizer import query_tokens

        conn = conn or self.conn
        toks = query_tokens(query)
        if not toks:
            return {}
        phrase = '"' + " ".join(toks) + '"'
        rows = self._fts_query(phrase, limit, conn=conn, lane=lane, sim_cap=sim_cap,
                               repos=repos)
        if not rows:
            # 退化为 token 前缀 OR 匹配
            fallback = " OR ".join(f'"{t}"*' for t in toks[:8])
            rows = self._fts_query(fallback, limit, conn=conn, lane=lane, sim_cap=sim_cap,
                                   repos=repos)
        return {r[0]: (r[1], r[2]) for r in rows}

    def _fts_query(self, match_expr: str, limit: int, conn: Optional[sqlite3.Connection] = None,
                   lane: Optional[str] = None, sim_cap: float = 0.5,
                   repos: Optional[list[str]] = None) -> list[tuple[str, float, str]]:
        conn = conn or self.conn
        # 分道下推：JOIN docs 按 source_type 过滤，且在 LIMIT 之前。
        # INNER JOIN 要求 docs 行存在——真实数据恒有（chunks 由文档派生）。
        lane_cond = ""
        if lane == "reference":
            lane_cond = " AND docs.source_type LIKE 'doc_%'"
        elif lane == "case":
            lane_cond = " AND docs.source_type NOT LIKE 'doc_%'"
        repo_cond = ""
        repo_params: list[str] = []
        if repos:
            # repo 召回侧下推（docs.repo 已回填时生效）；doc_* 手册无仓库归属，保持可见
            marks = ",".join("?" for _ in repos)
            repo_cond = f" AND (docs.repo IN ({marks}) OR docs.source_type LIKE 'doc_%')"
            repo_params = list(repos)
        try:
            cur = conn.execute(
                f"""SELECT chunks_fts.chunk_id, bm25(chunks_fts) AS s, chunks_fts.text
                    FROM chunks_fts JOIN docs ON docs.source_id = chunks_fts.doc_id
                    WHERE chunks_fts MATCH ?{lane_cond}{repo_cond} ORDER BY s LIMIT ?""",
                (match_expr, *repo_params, limit),
            )
            out = []
            for chunk_id, s, text in cur.fetchall():
                # FTS5 bm25() 返回负值，越负（|s| 越大）匹配越好（ORDER BY s ASC）。
                # 映射为 0..1 相似度：随 |s| 单调递增的饱和函数；
                # 上限（case lane 0.5）：FTS 仅是兜底信号，不应压过真实的向量语义命中。
                b = abs(float(s))
                sim = min(sim_cap, b / (b + 3.0))
                out.append((chunk_id, sim, text))
            return out
        except sqlite3.OperationalError:
            return []

    def _doc_meta_from_fts(self, text: str, chunk_id: str, conn: Optional[sqlite3.Connection] = None) -> dict[str, Any]:
        conn = conn or self.conn
        doc_id = conn.execute(
            "SELECT doc_id FROM chunks_meta WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if not doc_id:
            return {}
        # 兼容精简测试库/旧库：按 docs 实际列选择（缺 updated_at/repo 等新列时不报错）
        try:
            doc_cols = {r[1] for r in conn.execute("PRAGMA table_info(docs)").fetchall()}
        except sqlite3.OperationalError:
            doc_cols = set()
        cols = ["source_type", "url", "title", "created_at"]
        if "updated_at" in doc_cols:
            cols.append("updated_at")
        cols += ["resolved_at", "status", "labels", "version_span_min",
                 "reliability", "component", "extra", "tags"]
        if "repo" in doc_cols:
            cols.append("repo")
        row = conn.execute(
            f"SELECT {', '.join(cols)} FROM docs WHERE source_id = ?",
            (doc_id[0],),
        ).fetchone()
        if not row:
            return {}
        import json as _json

        r = dict(zip(cols, row))
        extra = _json.loads(r.get("extra") or "{}")
        meta = {
            "doc_id": doc_id[0],
            "source_type": r.get("source_type", ""),
            # lane 派生（分道兜底过滤用）：FTS-only 命中的 meta 没有向量库的 lane 列
            "lane": lane_for_source_type(r.get("source_type", "")),
            "url": r.get("url"),
            "title": r.get("title"),
            "created_at": r.get("created_at"),
            "updated_at": r.get("updated_at", ""),
            "resolved_at": r.get("resolved_at"),
            "status": r.get("status"),
            "labels": _json.loads(r.get("labels") or "[]"),
            # version_span_max 不读库（历史列含旧版日历推导的跨仓库错配值，见 _derive_span_max）
            "version_span_min": r.get("version_span_min"),
            "reliability": r.get("reliability"),
            "component": r.get("component") or "",
            # repo 分面：优先 docs.repo；旧数据为空时从 source_id 推导
            "repo": (r.get("repo") or repo_id_from_source_id(doc_id[0], self.cfg)),
            "kind": extra.get("kind", ""),
            "verification": extra.get("verification", ""),  # unverified | tested | expert（质量分级维度 B）
            "tags": _json.loads(r.get("tags") or "[]"),  # 文档最终标签（两级分类）
        }
        # FTS 路径补 section（chunks_meta.section，PDF 手册章节标题）
        sec = conn.execute(
            "SELECT section FROM chunks_meta WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if sec and sec[0]:
            meta["section"] = sec[0]
        return meta

    @staticmethod
    def _pass_filters(meta: dict, filters: dict) -> bool:
        if not meta:
            return False
        if "status" in filters and meta.get("status") != filters["status"]:
            return False
        if "source_type" in filters and meta.get("source_type") != filters["source_type"]:
            return False
        if "component" in filters and meta.get("component") != filters["component"]:
            return False
        # repo 过滤（filters.repo / filters.repos）：doc_* 手册无仓库归属，不参与
        if not str(meta.get("source_type", "")).startswith("doc_"):
            if "repo" in filters and filters["repo"]:
                if meta.get("repo") != filters["repo"]:
                    return False
            if "repos" in filters and filters["repos"]:
                if meta.get("repo") not in set(filters["repos"]):
                    return False
        if "min_created" in filters:
            mc = filters["min_created"]
            c = meta.get("created_at") or ""
            if c < mc:
                return False
        if "max_created" in filters:
            c = meta.get("created_at") or ""
            if c > filters["max_created"]:
                return False
        if "tags" in filters and isinstance(filters["tags"], list):
            # 文档最终标签（meta.tags）必须包含过滤要求的所有标签（精确匹配）
            want = set(filters["tags"])
            have = set(meta.get("tags") or [])
            if not want.issubset(have):
                return False
        return True

    def _device_match(self, meta: dict, device: str) -> bool:
        """机型过滤（参考 lane 结构化检索）：查询词经设备词表归一（别名→canonical），
        与文档 devices 列表（入库期从标题/标签提取，见 ingest.chunk_meta）求交；
        旧数据无 devices 时退化为标题/标签/labels 的别名子串匹配。词表为空按字面量。"""
        from .tagging import DeviceGlossary

        q = str(device or "").strip()
        if not q:
            return True
        names = {q.lower()}
        for e in DeviceGlossary.load(self.cfg).match(q):
            names.update(a.lower() for a in [e.name] + e.aliases)
        doc_devices = {str(d).lower() for d in (meta.get("devices") or [])}
        if doc_devices and (doc_devices & names):
            return True
        hay = " ".join([str(meta.get("title") or ""),
                        " ".join(meta.get("labels") or []),
                        " ".join(meta.get("tags") or [])]).lower()
        return any(n in hay for n in names)

    def search_layered(
        self,
        query: str,
        target_version: Optional[str] = None,
        now: Optional[datetime] = None,
        top_k: Optional[int] = None,
        filters: Optional[dict] = None,
        component: Optional[str] = None,
        version: Optional[str] = None,
        lane: str = "case",
        repo: Optional[str | list[str]] = None,
    ) -> tuple[list[SearchResult], list[SearchResult], str]:
        """分道检索 + 有界互串（crossover）。

        返回 (主 lane 结果, 相关 lane 结果, lane)。互串：主 lane 结果尾部附另一道
        的少量高相似命中（阈值/配额/召回量见 retrieval.lanes.<lane>.crossover_*），
        在响应里独立分组、不占主列表席位——手册与 issue 各回各家，又不完全失联。
        """
        lane = lane if lane in ("case", "reference") else "case"
        main = self.search(query, target_version=target_version, now=now, top_k=top_k,
                           filters=filters, component=component, version=version, lane=lane,
                           repo=repo)
        lcfg = lane_retrieval_cfg(self.cfg.retrieval, lane)
        related: list[SearchResult] = []
        if lcfg.crossover_enabled and main:
            ctx = self.last_context
            other = "reference" if lane == "case" else "case"
            rel = self.search(query, target_version=target_version, now=now,
                              top_k=lcfg.crossover_recall, filters=filters,
                              component=component, version=version, lane=other,
                              repo=repo)
            main_doc_ids = {r.doc_id for r in main}
            related = [r for r in rel
                       if r.similarity >= lcfg.crossover_threshold
                       and r.doc_id not in main_doc_ids][:lcfg.crossover_top_n]
            self.last_context = ctx  # 互串查询不改写主查询上下文
        return main, related, lane


# ---------------- 标题精确检索（能力2） ----------------

@dataclass
class TitleHit:
    doc_id: str
    title: str
    url: str
    component: str
    resolved: bool
    resolved_at: Optional[str] = None
    repo: str = ""


def title_search(
    conn: sqlite3.Connection,
    keyword: str,
    component: Optional[str] = None,
    limit: int = 20,
    match: str = "contains",
    repos: Optional[list[str]] = None,
) -> list[TitleHit]:
    """标题/文档名子串精确检索（SQL LIKE，title 或 source_id 匹配）。

    用于"已知现象找 issue"：报错里出现专有名词（vector core / rtDeviceSynchronize 等）
    时，标题含该词的 issue 是最直接的线索——语义检索对英文描述正文的召回常不足。

    对业务文档（PDF/MD）：title 只含首页首行（如 "Atlas A3 中心推理和训练硬件"），
    主题词（npu-smi、命令参考）在**文件名**里——故同时匹配 source_id（`pdf:<stem>` /
    `md:<stem>`，含完整文件名）避免主题词 0 命中。

    match: contains（默认，子串）| prefix（标题前缀；source_id 始终子串匹配，
    "pdf:" 前缀对用户无意义）。返回 TitleHit 不含文件名形态（title/url/component/resolved，
    doc_id 为不透明检索标识，与其他端点一致）。
    """
    kw = keyword.strip()
    if not kw:
        return []
    # 双变体（原样 + CJK↔拉丁边界空格剥离）：查询 "芯片MAC 地址" 与标题 "芯片MAC地址"
    # 等价——LIKE 是字面子串匹配，必须变体补查；纯拉丁词归一前后相同不重复。
    from .fts_tokenizer import strip_cjk_latin_spaces

    variants = [kw]
    stripped = strip_cjk_latin_spaces(kw)
    if stripped != kw:
        variants.append(stripped)
    seen: set[str] = set()
    hits: list[TitleHit] = []
    for variant in variants:
        # title 按 match 语义；source_id（文件名）始终子串匹配
        title_pat = f"%{variant}%" if match == "contains" else f"{variant}%"
        sid_pat = f"%{variant}%"
        sql = "SELECT source_id, title, url, component, resolved_at, repo FROM docs " \
              "WHERE (title LIKE ? OR source_id LIKE ?)"
        params: list = [title_pat, sid_pat]
        if component:
            sql += " AND component = ?"
            params.append(component)
        if repos:
            marks = ",".join("?" for _ in repos)
            sql += f" AND (repo IN ({marks}) OR source_type LIKE 'doc_%')"
            params.extend(repos)
        sql += " ORDER BY length(title) LIMIT ?"
        params.append(limit)
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            # 精简测试库/旧库无 repo/source_type 列：按旧列查（repo 过滤不生效）
            old_sql = "SELECT source_id, title, url, component, resolved_at FROM docs " \
                      "WHERE (title LIKE ? OR source_id LIKE ?)"
            old_params: list = [title_pat, sid_pat]
            if component:
                old_sql += " AND component = ?"
                old_params.append(component)
            old_sql += " ORDER BY length(title) LIMIT ?"
            old_params.append(limit)
            rows = [(r[0], r[1], r[2], r[3], r[4], "") for r in
                    conn.execute(old_sql, old_params).fetchall()]
        for sid, title, url, comp, resolved_at, repo in rows:
            if sid in seen:
                continue
            seen.add(sid)
            hits.append(
                TitleHit(
                    doc_id=sid,
                    title=title or "",
                    url=url or "",
                    component=comp or "",
                    repo=repo or "",
                    resolved=bool(resolved_at),
                    resolved_at=resolved_at,
                )
            )
    return hits
