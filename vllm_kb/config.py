"""统一配置入口：唯一 config.json 加载与校验。

数据源（sources）是多来源可配置的：github（REST）、markdown、excel 等。
- 每个来源有独立 id、type 与来源特有字段（extra 透传）；
- 旧版单 github 配置（顶层 "github" 段）自动折叠为等效的 sources[0]，保持向后兼容；
- 原始数据按来源分目录存储；canonical 保持统一单文件（storage.canonical_file）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ensure_url_scheme(url: str, what: str = "url") -> str:
    """URL 缺 scheme（裸 ip:port）时补全 http://，避免 requests/urllib 报
    'no connection adapters were found' / 'unknown url type' 且请求从未发出。

    业务侧 vLLM/OCR 服务常见裸地址配置；https 应显式写全（本函数只补 http://）。
    """
    if url and "://" not in url:
        fixed = "http://" + url
        print(f"[warn] {what} 缺少 http(s):// 前缀，已自动补全为 {fixed}（https 请显式写全）")
        return fixed
    return url


class ProjectCfg(BaseModel):
    name: str = "vllm-kb"
    data_root: str = "data"


class GithubCfg(BaseModel):
    """旧版单 github 源的配置（仅用于向后兼容折叠，新配置请用 sources）。"""

    repo: str = "vllm-project/vllm"
    token: str = ""
    token_env: str = "GITHUB_TOKEN"
    api_base: str = "https://api.github.com"
    per_page: int = 100
    max_issues: int = 0  # 0 = 全量历史（issue + PR + 评论）
    issue_state: str = "all"  # open | closed | all
    include_prs: bool = True
    sort: str = "created"
    direction: str = "desc"
    fetch_comments: bool = True
    request_timeout_seconds: int = 30
    max_retries: int = 3
    retry_backoff_seconds: int = 5
    checkpoint_file: str = "data/checkpoints/github_issues.json"
    raw_dir: str = "data/raw/github"

    @property
    def effective_token(self) -> str:
        return self.token or os.environ.get(self.token_env, "")


class SourceCfg(BaseModel):
    """数据源配置。

    - id/type/enabled 为通用字段；其余字段按 type 由对应 Source 实现读取（extra 透传）。
    - 新增来源类型时无需改这里：配置里写 type + 来源特有字段即可。
    """

    model_config = ConfigDict(extra="allow")

    id: str
    type: str  # github | markdown | excel | ...
    enabled: bool = True
    # keep（默认）= 现有增量语义：发现层只增改不删，文件消失=静默偏离+stray 告警；
    # mirror = 本地原始数据优先（审计驱动可信路径）：快照对账，连续 2 次构建缺席 →
    # 自动 mark_deleted（备份 doc_row+四层删+墓碑+待实际删除审核项，可撤回）。
    # 见 docs/archive/DESIGN-audited-git-source.md。
    deletion_policy: str = "keep"

    @model_validator(mode="after")
    def _check_deletion_policy(self):
        if self.deletion_policy not in ("keep", "mirror"):
            print(f"[warn] 来源 {self.id} deletion_policy={self.deletion_policy!r} 非法"
                  f"（keep|mirror），按 keep 处理")
            self.deletion_policy = "keep"
        return self

    def get(self, key: str, default=None):
        return getattr(self, key, default)


class EmbeddingCfg(BaseModel):
    provider: str = "openai_compatible"  # openai_compatible | echo
    base_url: str = ""
    api_key: str = ""
    api_key_env: str = "EMBEDDING_API_KEY"
    model: str = "BAAI/bge-m3"
    dimensions: int = 1024
    batch_size: int = 32
    # 并发请求数（OpenAI 兼容端点；bge-m3 单请求约 6~7s，串行吞吐低）。
    # 与 max_requests_per_minute / max_tokens_per_minute 配合，避免打穿 provider 限流。
    concurrency: int = 4
    # 主动限流（0=不启用；按 provider 控制台填，留余量）：如 SiliconFlow L0
    # BAAI/bge-m3 为 2000 RPM / 500k TPM，建议 1800 / 450000。
    max_requests_per_minute: int = 0
    max_tokens_per_minute: int = 0
    max_input_chars: int = 12000
    timeout_seconds: int = 60
    max_retries: int = 3

    @property
    def effective_api_key(self) -> str:
        return self.api_key or os.environ.get(self.api_key_env, "")


class ChunkingCfg(BaseModel):
    max_chunk_chars: int = 4000
    overlap_chars: int = 200


class StorageCfg(BaseModel):
    vector_backend: str = "lancedb"  # lancedb | python
    lancedb_path: str = "data/lancedb"
    sqlite_path: str = "data/kb.sqlite3"
    canonical_file: str = "data/raw/canonical.jsonl"  # 统一单文件，不按来源拆分
    companion_file: str = "data/compatibility/vllm-ascend.json"  # 组件配套矩阵（vllm-ascend 主键）
    release_calendar: str = ""  # Phase 1：tag->日期 JSON；空则版本置信度退化为默认值
    code_root: str = "data/code"  # 版本化代码仓：zips/{version}.zip + snapshots/{version}/ + index.sqlite3
    graph_path: str = "data/graph"  # Phase 2：Kùzu 图存储目录（scripts/build_graph.py）
    review_path: str = "data/review.sqlite3"  # Phase 2：审核工作台队列（独立于只读 kb.sqlite3）


class CodeRepoCfg(BaseModel):
    """多仓代码缓存 profile（v4：最早版本 + main 分支 + 日期）。

    - id：检索/API 的 repo 名（vllm-ascend / mooncake / Ascend/pytorch / cann/hccl…）；
    - host：github | gitcode；repo：owner/name；
    - min_version：最早版本（含）；空 = 不设下限；include_rc=True 时同 core 的 rc 也纳入；
    - main_ref：常驻 main 分支（空=自动探测默认分支）；每次更新刷新 HEAD；
    - index_dirs/exclude_dirs/extensions：索引扫描范围与文件类型（空=代码级默认）。
    """

    id: str
    host: str = "github"
    repo: str = ""
    component: str = ""
    min_version: str = ""
    include_rc: bool = False
    main_ref: str = ""
    versions: list[str] = Field(default_factory=list)  # 显式版本清单（覆盖自动选择）
    index_dirs: list[str] = Field(default_factory=list)
    exclude_dirs: list[str] = Field(default_factory=list)
    extensions: list[str] = Field(default_factory=list)
    max_total_mb: int = 0
    enabled: bool = True


class CodeCfg(BaseModel):
    """版本化代码仓配置（预存主要镜像版本源码快照）。"""

    repo: str = "vllm-project/vllm-ascend"  # 快照来源仓库（旧单仓字段，兼容）
    # 预存版本列表：留空 = 构建脚本默认取全部 tag；填列表则只预存这些（旧单仓）
    versions: list[str] = Field(default_factory=list)
    # zip 下载临时目录（构建时用，与存储无关）
    download_workers: int = 2
    # 多仓 profile（2026-12 多项目扩展）：每仓最早版本 + main 分支 + 日期
    repos: list[CodeRepoCfg] = Field(default_factory=list)


class CodeGraphCfg(BaseModel):
    """代码图谱检索配置（接入 gh-puller 的代码知识图谱：调用链/数据流/影响面/架构）。

    与 code（本地版本化符号快照）互补不重叠：本地强在版本化定位与报错字面量索引、
    离线；图谱强在跨函数/跨仓关系推理。enabled=False（默认）时 api 不注册 /code-graph/*，
    端点不存在（比 503 更干净）；gh-puller 不可达时该组端点直接 503 + 引导用 code 命令，
    不回退本地（本地无等价图谱能力，回退无意义）。
    """

    enabled: bool = False  # 未配置即不注册端点
    base_url: str = ""  # gh-puller Streamable HTTP 地址（如 http://localhost:8787）
    path: str = "/gh-puller/graph"  # MCP 单端点路径（stateless，免 initialize 握手）
    timeout_seconds: int = 30
    max_retries: int = 1
    # vllm-kb 内部简名 → gh-puller project 标识（index_repository 时的 repo_url）
    repo_project_map: dict[str, str] = Field(default_factory=lambda: {
        "vllm-ascend": "vllm-project/vllm-ascend",
        "vllm": "vllm-project/vllm",
    })


class LaneConfidenceOverride(BaseModel):
    """单 lane 的置信度参数覆盖（检索分道，见 docs/analysis/design-retrieval-layering.md）。

    None/缺省 = 沿用全局 confidence 参数。reference lane 的代码级默认在
    lane_confidence_override() 中给出（精确命中主导：gamma 提高、时间衰退弱化、
    verification 只作展示不进排序分）。
    """

    gamma: Optional[float] = None
    half_life_days: Optional[float] = None
    time_floor: Optional[float] = None
    verification_in_score: bool = True


class LaneRetrievalCfg(BaseModel):
    """单 lane 的检索行为参数（召回扩容、互串配额、FTS 相似度上限）。

    recall_multiplier：向量库无 lane 结构化列时（旧库未回填），召回按此倍数扩容
    再后过滤，补偿"非目标 lane 占据召回席位"的池缩水；列存在时下推 where，不扩容。
    fts_sim_cap：BM25 命中相似度饱和上限（case lane 保持 0.5——FTS 仅兜底信号；
    reference lane 提高让"术语精确命中"能参与排序）。
    """

    crossover_enabled: bool = True
    crossover_top_n: int = 2
    crossover_threshold: float = 0.75
    crossover_recall: int = 30
    recall_multiplier: float = 3.0
    fts_sim_cap: float = 0.5


class ConfidenceCfg(BaseModel):
    alpha: float = 0.6
    beta: float = 0.4
    gamma: float = 0.6
    half_life_days: float = 365.0
    time_floor: float = 0.15
    version_sigma: float = 1.5  # 版本距离衰减，单位：小版本数
    unknown_version_weight: float = 0.5
    reliability: dict[str, float] = Field(default_factory=lambda: {
        "merged_fix": 0.9, "closed": 0.6, "open": 0.4,
        "official_doc": 0.85, "wiki": 0.7, "discussion": 0.5,
    })
    # 验证状态因子（维度 B）：expert 官方认证 / tested 已测试有效 / unverified 未验证。
    # 融合公式（V1）：w_rel = max(规则可靠度, verification_factor)——验证状态作为
    # 可靠度下限提升（如官方手册 status=open→0.4，但 verification=expert→0.95）。
    # 具体融合公式留待 Phase 5 用真实故障案例标定（可改乘法/加权）。
    verification_weights: dict[str, float] = Field(default_factory=lambda: {
        "unverified": 0.5, "tested": 0.85, "expert": 0.95,
    })
    # 行为遥测反馈（后验历史可靠度 w_hist）：见 feedback_model.py / scripts/build_feedback.py。
    # 反馈数据独立链（telemetry 库 → 离线推断 → confidence_feedback.json → 查询期 w_hist），
    # 不碰只读 kb.sqlite3，不改 compute_confidence 的确定性部分（审计可逆）。
    feedback_enabled: bool = False  # 总开关：False 时 w_hist=1.0（中性），不影响打分
    # 遥测采集开关（独立于 feedback_enabled）：True + feedback_enabled=False =
    # **shadow 模式**——只积累行为数据供离线分析/审核队列影响排序，不影响检索打分；
    # 灰度验证后再开 feedback_enabled（分道设计的 T1→T3 路径，
    # 见 docs/analysis/design-retrieval-layering.md §3.5）。
    telemetry_enabled: bool = False
    feedback_half_life_days: float = 365.0  # 后验指数遗忘半衰期（复用 half_life_days 语义，可独立调）
    feedback_z: float = 1.0  # 后验下界 z（单侧置信分位数；冷启动保护强度，n_eff 大时 sd→0 无意义）
    feedback_n_min: float = 5.0  # n_eff 充分阈值（加权观察非次数；seed=1+1=2，数据部分≥3 超先验 1.5 倍才主导）
    history_sigma: float = 0.5  # final 中 lb 的指数权重（n_eff≥n_min 时的稳态值；n_eff< n_min 时线性插值 sigma_min→history_sigma）
    history_sigma_min: float = 0.2  # 冷启动期 lb 的最小指数权重（n_eff→0 时；弱干预避免少量反馈文档被压过低）
    feedback_seed_success: float = 1.0  # 先验 seed a（弱先验，随遗忘衰减，HL 决定失效）
    feedback_seed_fail: float = 1.0  # 先验 seed b
    telemetry_path: str = "data/telemetry.sqlite3"  # 行为遥测库（mode=rw，独立于只读 kb.sqlite3）
    feedback_path: str = "data/confidence_feedback.json"  # 离线产出的后验表（serve_api 启动加载）
    # 强签名判定：kind 白名单（可配）+ weight 阈值（后继从反馈数据学，先搁置）+ 结构性排除
    strong_sig_kinds: list[str] = Field(default_factory=lambda: ["kernel", "op", "errcode", "acl_code"])
    strong_sig_weight_min: float = 2.5  # 强签名 weight 阈值（过滤短码如 drvRetCode=6 weight=1.0 根因太泛）
    # 检索分道的 lane 级覆盖（key: case|reference）。空 = 代码级默认
    # （reference：gamma=0.75 / half_life 3650 天 / time_floor 0.4 / verification 不进排序分）。
    lanes: dict[str, LaneConfidenceOverride] = Field(default_factory=dict)


class RetrievalCfg(BaseModel):
    vector_top_k: int = 50
    fts_top_k: int = 50
    final_top_k: int = 10
    min_similarity: float = 0.0
    dedupe_by_doc: bool = True  # 同一 issue/doc 的多个 chunk 只保留最高分的一条
    default_target_version: str = ""  # 查询未传版本时的兜底；建议查询时显式传版本
    prefer_unresolved_without_resolved: bool = True  # 无强匹配已解决问题时，优先列未解决（含规避方案）
    resolved_min_similarity: float = 0.5  # 已解决问题相似度低于此值时触发未解决优先
    # 检索分道的 lane 级行为参数（key: case|reference）。空 = 代码级默认：
    # case（互串：附 2 条 sim≥0.75 的参考）；reference（互串：附 3 条 sim≥0.55 的
    # 案例、fts_sim_cap 0.75、召回扩容 3 倍）。见 LaneRetrievalCfg 注释。
    lanes: dict[str, LaneRetrievalCfg] = Field(default_factory=dict)
    # 多仓检索：repo 未指定时的默认仓集合（不默认全量；all 需显式允许）。
    default_repos: list[str] = Field(default_factory=lambda: ["vllm-ascend"])
    allow_all_repos: bool = False


class ApiCfg(BaseModel):
    """只读检索 API 配置。read_only 恒为 True（结构只读，不提供关闭入口）。"""

    host: str = "127.0.0.1"
    port: int = 8000


# ---------------- 检索分道（lane）的代码级默认 ----------------
# lane 是"查询意图"的分组：case=故障案例（issue/PR/讨论），reference=参考文档
# （内网手册：doc_pdf/doc_markdown/doc_word/doc_excel/doc_html）。派生规则唯一，
# 以 doc_kinds 的 source_type 前缀为准；两条 lane 各自独立召回、打分、截断，
# 有界互串（crossover）。设计见 docs/analysis/design-retrieval-layering.md。

_LANE_CONFIDENCE_DEFAULTS: dict[str, LaneConfidenceOverride] = {
    # reference：精确命中主导（gamma 提高=相似度权重升），手册不过时（时间衰退
    # 弱化），verification 只作可信度展示不进排序分（案例 lane 维持现状）。
    "reference": LaneConfidenceOverride(gamma=0.75, half_life_days=3650.0,
                                        time_floor=0.4, verification_in_score=False),
}

_LANE_RETRIEVAL_DEFAULTS: dict[str, LaneRetrievalCfg] = {
    "case": LaneRetrievalCfg(crossover_top_n=2, crossover_threshold=0.75, crossover_recall=30),
    "reference": LaneRetrievalCfg(crossover_top_n=3, crossover_threshold=0.55,
                                  crossover_recall=30, fts_sim_cap=0.75),
}


def lane_for_source_type(source_type: str) -> str:
    """source_type → lane：doc_* 是参考文档，其余是案例。"""
    return "reference" if str(source_type or "").startswith("doc_") else "case"


def lane_confidence_override(cfg: "ConfidenceCfg", lane: str) -> LaneConfidenceOverride:
    """lane 生效的置信度覆盖（config 显式值 > 代码级默认）。"""
    base = _LANE_CONFIDENCE_DEFAULTS.get(lane, LaneConfidenceOverride())
    over = cfg.lanes.get(lane) if cfg is not None else None
    if over is None:
        return base
    return LaneConfidenceOverride(
        gamma=over.gamma if over.gamma is not None else base.gamma,
        half_life_days=over.half_life_days if over.half_life_days is not None else base.half_life_days,
        time_floor=over.time_floor if over.time_floor is not None else base.time_floor,
        verification_in_score=over.verification_in_score,
    )


def lane_retrieval_cfg(cfg: "RetrievalCfg", lane: str) -> LaneRetrievalCfg:
    """lane 生效的检索行为参数（config 显式值 > 代码级默认）。"""
    base = _LANE_RETRIEVAL_DEFAULTS.get(lane, LaneRetrievalCfg())
    over = cfg.lanes.get(lane) if cfg is not None else None
    if over is None:
        return base
    return LaneRetrievalCfg(
        crossover_enabled=over.crossover_enabled,
        crossover_top_n=over.crossover_top_n,
        crossover_threshold=over.crossover_threshold,
        crossover_recall=over.crossover_recall,
        recall_multiplier=over.recall_multiplier,
        fts_sim_cap=over.fts_sim_cap,
    )


class VerifyCfg(BaseModel):
    queries: list[str] = Field(default_factory=list)


class SanitizeCfg(BaseModel):
    """内部数据脱敏配置（IP / 路径，业务来源入库时应用）。

    - keep_paths: 保留的**默认路径前缀**（白名单内绝对路径保留——昇腾默认安装/系统日志/
      配置目录诊断价值高；白名单外内部路径 → <PATH>）。空列表 = 全部绝对路径脱敏；
    - keep_ips: 保留的 IP（默认回环/通配）；其余 IPv4（私有网段/公网）→ <IP>。
      空列表 = 全部 IP 脱敏；
    - sources: **启用脱敏的源 type 列表**（excel/markdown/pdf...；github 公开数据不脱敏）。
      None = 默认业务来源 ["excel", "markdown"]（PDF 手册默认不脱敏，加 "pdf" 即启用）；
      显式列表 = 仅列出的源启用；空列表 [] = 全部关闭。
    **None 与显式值语义不同**：keep_paths/keep_ips/sources 的 None = 用默认，
    显式空数组 = 清空（全部脱敏 / 全部不启用）。
    """
    keep_paths: Optional[list[str]] = None
    keep_ips: Optional[list[str]] = None
    sources: Optional[list[str]] = None


class TagCfg(BaseModel):
    """文档级标签（两级分类）配置。

    - registry: 标签词典（全局唯一事实源），条目形态 {"name": "...", "tier": "domain|purpose"}
      （兼容裸字符串，tier 走启发式判定）；审核页新增/改名/改 tier 后同步回本段；
    - devices: 设备词表：机型/芯片别名归一 + uses_chips 单向关系
    - stopwords: 拉丁词 token 过滤（如 guide/manual/doc 等文档形态词）；
    - min_len: token 成为标签候选的最小长度；
    - heading_max_chars: 标题直接作为候选的最大字符数（超长标题只参与词典子串匹配）。
    """

    registry: list[Any] = Field(default_factory=list)  # {"name","tier"} 或裸字符串（tier 启发式）
    devices: list[Any] = Field(default_factory=list)  # 设备词表：机型/芯片别名归一 + uses_chips 单向关系
    stopwords: list[str] = Field(default_factory=list)
    min_len: int = 2
    heading_max_chars: int = 12


class LoggingCfg(BaseModel):
    """总日志：打屏（默认）+ 可选落盘分卷（RotatingFileHandler）。"""

    console: bool = True
    file: bool = False  # 默认不落盘；配置开启后写 file_path（按 max_bytes 分卷）
    file_path: str = "logs/vllm-kb.log"
    max_bytes: int = 10485760  # 10MB/卷
    backup_count: int = 5  # 保留 5 个历史卷


class AppConfig(BaseModel):
    project: ProjectCfg = Field(default_factory=ProjectCfg)
    github: Optional[GithubCfg] = None  # 旧版单源（向后兼容）；优先使用 sources
    sources: list[SourceCfg] = Field(default_factory=list)
    embedding: EmbeddingCfg = Field(default_factory=EmbeddingCfg)
    chunking: ChunkingCfg = Field(default_factory=ChunkingCfg)
    storage: StorageCfg = Field(default_factory=StorageCfg)
    confidence: ConfidenceCfg = Field(default_factory=ConfidenceCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    api: ApiCfg = Field(default_factory=ApiCfg)
    verify: VerifyCfg = Field(default_factory=VerifyCfg)
    code: CodeCfg = Field(default_factory=CodeCfg)
    code_graph: CodeGraphCfg = Field(default_factory=CodeGraphCfg)
    logging: LoggingCfg = Field(default_factory=LoggingCfg)
    tags: TagCfg = Field(default_factory=TagCfg)
    sanitize: SanitizeCfg = Field(default_factory=SanitizeCfg)

    @classmethod
    def load(cls, path: Optional[str | os.PathLike] = None, require_keys: bool = True) -> "AppConfig":
        p = Path(path) if path else PROJECT_ROOT / "config.json"
        if not p.exists():
            raise FileNotFoundError(
                f"未找到配置文件: {p}\n请复制 config.example.json 为 config.json 并填写参数。"
            )
        # utf-8-sig：容忍 Windows 记事本/PowerShell 生成的 BOM（用户手改 config 的常见坑）
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        cfg = cls.model_validate(data)
        # 先注入本地 secrets（data/secrets.local.json）到环境变量，再校验——
        # 否则写入路径（require_keys=True）校验时看不到工作台配置的 key
        cfg._load_local_secrets()
        cfg._apply_env_overrides()
        cfg.validate_runtime(require_keys=require_keys)
        cfg._warn_synced_data_paths()
        return cfg

    def _load_local_secrets(self) -> None:
        """自动加载本地密钥文件（data/secrets.local.json，审核工作台写入）。

        覆盖**所有入口**（build_kb 采集/嵌入、serve_api、review_ui、build_* 等）：
        config 一经加载即把文件中未设置的环境变量注入 os.environ，
        之后 effective_api_key / OCR 读取 / GITHUB_TOKEN 全部自动生效。
        """
        try:
            from .secrets import load_secrets

            load_secrets(self)
        except Exception:
            pass  # 密钥文件缺失/损坏不影响启动（缺 key 时各自降级）

    def _apply_env_overrides(self) -> None:
        """部署期环境变量覆盖（容器编排用）。

        动机：容器部署时服务地址随编排拓扑变化（kb 单独跑用外部 embedding 端点、
        全栈跑指向 compose 内网服务名）——这类"随部署走"的 URL/模型名不必改 config.json，
        在 compose 的 .env 里设置即可，同一份 config.json 通吃两种形态。

        只覆盖**显式设置**了环境变量的字段；未设置 = 完全不干预（config.json 仍是
        唯一事实源）。密钥不在此处覆盖（embedding api_key_env / OCR_API_KEY /
        GITHUB_TOKEN 已是环境变量语义，.env 直接生效）：

        - ``VLLM_KB_EMBEDDING_BASE_URL`` → embedding.base_url（全栈部署指向 vllm-embedding）；
        - ``VLLM_KB_OCR_API_BASE`` / ``VLLM_KB_OCR_API_MODE`` / ``VLLM_KB_OCR_API_MODEL``
          → image 源 ocr_api_base / ocr_api_mode / ocr_api_model（主 OCR 服务）；
        - ``VLLM_KB_OCR_PP_BASE`` → image 源 ocr_pp_base（PP-OCR 独立服务第二意见）。
        """
        env_url = os.environ.get("VLLM_KB_EMBEDDING_BASE_URL", "").strip()
        if env_url:
            self.embedding.base_url = env_url
        img = next((s for s in self.effective_sources() if s.type == "image"), None)
        if img is None:
            return
        for env_key, field in (
            ("VLLM_KB_OCR_API_BASE", "ocr_api_base"),
            ("VLLM_KB_OCR_API_MODE", "ocr_api_mode"),
            ("VLLM_KB_OCR_API_MODEL", "ocr_api_model"),
            ("VLLM_KB_OCR_PP_BASE", "ocr_pp_base"),
        ):
            v = os.environ.get(env_key, "").strip()
            if v:
                setattr(img, field, v)

    # 数据根目录覆盖：存算分离时，API 服务端可通过环境变量指向远程数据目录，
    # 所有 data/* 相对路径都重定向到该目录（config.json 本身仍从项目根读取）。
    @property
    def effective_data_root(self) -> Optional[Path]:
        env = os.environ.get("VLLM_KB_DATA_ROOT", "").strip()
        return Path(env) if env else None

    def resolve(self, p: str | os.PathLike) -> Path:
        """相对路径一律基于数据根解析，保证任何 cwd 下运行一致。

        存算分离：设了 VLLM_KB_DATA_ROOT 时，data/ 前缀剥掉后重定向到该目录
        （VLLM_KB_DATA_ROOT 指向 data/ 目录本身：data/lancedb -> {root}/lancedb）；
        config.json 等项目文件仍按项目根解析（绝对路径不受影响）。
        """
        path = Path(p)
        if path.is_absolute():
            return path
        root = self.effective_data_root
        if root is not None:
            parts = list(path.parts)
            if parts and parts[0] == "data":
                parts = parts[1:]
            return root.joinpath(*parts) if parts else root
        return PROJECT_ROOT / path

    def effective_sources(self) -> list[SourceCfg]:
        """生效的数据源列表：优先 sources；无则把旧版 github 单源折叠为等效 source。"""
        if self.sources:
            return self.sources
        if self.github:
            return [SourceCfg(id="vllm", type="github", **self.github.model_dump())]
        return []

    def _warn_synced_data_paths(self) -> None:
        """Windows 常见坑：数据目录位于 OneDrive/Documents 同步目录下时，
        文件可能被同步/杀软短暂锁定，导致 LanceDB 版本提示文件写入失败
        （LanceError IO: 拒绝访问, os error 5）。数据不受影响，但建议移出同步目录。"""
        candidates = [
            self.project.data_root,
            self.storage.lancedb_path,
            self.storage.sqlite_path,
            self.storage.canonical_file,
        ]
        for src in self.effective_sources():
            candidates.append(src.get("raw_dir", f"data/raw/{src.id}"))
            candidates.append(src.get("checkpoint_file", f"data/checkpoints/{src.id}.json"))
        synced = False
        for c in candidates:
            p = str(self.resolve(c)).lower()
            if "onedrive" in p:
                synced = True
            elif "documents" in p and os.environ.get("OneDrive"):
                synced = True
        if synced:
            print(
                "[warn] 数据目录疑似位于 OneDrive/Documents 同步目录下：可能引发文件锁，"
                "导致 LanceDB 报 '拒绝访问 (os error 5)' 写入失败（数据不受影响，仅提示）。"
                "建议把 storage 路径移到非同步磁盘（如 D:\\vllm-kb-data），或对数据目录添加杀软排除。"
            )

    def validate_runtime(self, require_keys: bool = True) -> None:
        """配置校验。

        require_keys=True（默认）：写操作（采集/入库）前调用，强制要求密钥；
        require_keys=False：只读检索（API/skill）启动用，密钥缺失仅警告——
        检索不依赖密钥，embedding 不可用时自动降级为全文检索。
        """
        if self.embedding.provider not in ("openai_compatible", "echo"):
            raise ValueError(f"embedding.provider 不合法: {self.embedding.provider}（支持 openai_compatible | echo）")
        if self.embedding.provider == "openai_compatible":
            if not self.embedding.base_url:
                raise ValueError("embedding.base_url 为空：OpenAI 兼容端点必填（如 https://api.siliconflow.cn/v1）")
            self.embedding.base_url = ensure_url_scheme(
                self.embedding.base_url, "embedding.base_url"
            )
            if not self.embedding.effective_api_key:
                msg = (
                    "embedding.api_key 为空且环境变量 "
                    f"{self.embedding.api_key_env} 未设置"
                )
                if require_keys:
                    raise ValueError(f"{msg}：请在 config.json 填写或设置环境变量")
                print(f"[warn] {msg}——检索将降级为全文检索（向量召回不可用）；更新数据前请先设置")
        for src in self.effective_sources():
            if src.type == "github":
                st = src.get("issue_state", "all")
                if st not in ("open", "closed", "all"):
                    raise ValueError(f"来源 {src.id}: github.issue_state 不合法: {st}")
            if src.type == "image":
                base = src.get("ocr_api_base", "")
                if base:
                    src.ocr_api_base = ensure_url_scheme(base, f"来源 {src.id} 的 ocr_api_base")
                mc = src.get("ocr_min_confidence", "")
                if mc not in ("", None):
                    try:
                        f = float(mc)
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"来源 {src.id} 的 ocr_min_confidence 不合法: {mc!r}（应为 0~1 小数）")
                    if not 0.0 <= f <= 1.0:
                        raise ValueError(
                            f"来源 {src.id} 的 ocr_min_confidence 应在 [0,1]: {f}")
        if self.storage.vector_backend not in ("lancedb", "python"):
            raise ValueError(f"storage.vector_backend 不合法: {self.storage.vector_backend}")
        if not (0 < self.confidence.alpha + self.confidence.beta <= 1.0 + 1e-9):
            raise ValueError("confidence.alpha + beta 应约等于 1")
