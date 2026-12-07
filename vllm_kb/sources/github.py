"""GitHub 来源适配器（薄壳）：增量/补差/单条补拉与 canonical 再生实现在 github_pull。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..config import PROJECT_ROOT, SourceCfg
from ..models import KbDocument
from .base import BaseSource

if TYPE_CHECKING:  # 仅类型标注用，避免循环导入
    from ..config import AppConfig


class GithubSource(BaseSource):
    """GitHub REST/GraphQL 来源：issue + PR + 评论（见 github_pull.GithubPuller）。

    拉取能力（增量/补差/单条）是本来源的**显式能力方法**——pipeline 按调用意图
    直接调用，不再 isinstance 分支；其余来源继承 BaseSource 的默认实现
    （全量重扫 / 明确不支持）。
    """

    type = "github"
    CONFIG_KEYS = {
        "repo": "仓库（owner/name）",
        "token": "GitHub token（明文；推荐 token_env 指向环境变量）",
        "token_env": "读取 token 的环境变量名（默认 GITHUB_TOKEN）",
        "component": "主组件覆盖（默认按仓库推断）",
        "api_base": "GitHub API 镜像前缀（内网；默认 api.github.com）",
        "insecure": "跳过 SSL 证书校验（自签环境）",
        "per_page": "REST 分页大小",
        "max_issues": "拉取条数上限（0=全量）",
        "issue_state": "issue 状态过滤（open/closed/all）",
        "include_prs": "是否同时采集 PR",
        "sort": "REST 排序字段",
        "direction": "REST 排序方向",
        "fetch_comments": "是否采集评论",
        "fetch_timeline": "是否采集 timeline 事件（建图 REFERENCES 边）",
        "request_timeout_seconds": "单请求超时秒",
        "max_retries": "服务端错误重试次数",
        "retry_backoff_seconds": "重试退避基数秒",
        "transport_retries": "传输类错误独立重试预算（连接/超时/TLS）",
        "transport_backoff_max_seconds": "传输退避上限秒",
        "graphql_page_size": "GraphQL 单页条数（弱网可调小）",
        "comments_page_size": "评论单页条数（弱网可调小）",
        "incremental_transport": "增量窗口传输（rest 默认 | graphql：大页加速）；运行时可用 --quick / pull_quick 临时切 graphql 不改配置",
        "raw_dir": "原始数据目录（默认 data/raw/{id}）",
        "checkpoint_file": "断点文件（默认 data/checkpoints/{id}.json）",
    }

    def __init__(self, cfg: SourceCfg, project_root: Path = PROJECT_ROOT,
                 app_cfg: Optional["AppConfig"] = None):
        super().__init__(cfg, project_root, app_cfg=app_cfg)
        from ..github_pull import GithubPuller, recanonicalize

        # app_cfg 透传：raw/checkpoint 经 AppConfig.resolve（VLLM_KB_DATA_ROOT
        # 数据根重定向对 github 源同样生效，与文件型来源语义一致）
        self.puller = GithubPuller(cfg, project_root, app_cfg=app_cfg)
        self._recanonicalize = recanonicalize

    def pull(self, limit: Optional[int] = None,
             since: Optional[str] = None) -> int:
        """统一拉取口子：水位线存在 → 时间窗增量；缺失 → 全量枚举建立水位线。
        limit = 本次条数上限；since = 窗口起点显式覆盖（水位线修复/历史补采）。"""
        return self._pull_with_limit(limit, since=since)

    def pull_incremental(self, limit: Optional[int] = None,
                         since: Optional[str] = None) -> int:
        """增量拉取。since 显式覆盖窗口起点（水位线修复/历史补采）；不传 = 常规
        增量（水位线存在即增量，缺失自动全量初始化）。"""
        return self._pull_with_limit(limit, since=since)

    def pull_quick(self, limit: Optional[int] = None,
                   since: Optional[str] = None) -> int:
        """快速补采：本次窗口走查切 GraphQL 大页（内联评论，REST 配额消耗最小），
        不改 incremental_transport 配置。大窗口补采/历史修复用；稳态增量走 rest。"""
        return self._pull_with_limit(limit, since=since, transport="graphql")

    def pull_missing(self, limit: Optional[int] = None) -> int:
        """对账审计：从头枚举全历史，跳过 raw∪checkpoint 已有，只拉缺失。"""
        return self._pull_with_limit(limit, missing=True)

    def pull_numbers(self, numbers: list[int], force: bool = False,
                     limit: Optional[int] = None) -> int:
        """REST 定向补拉指定编号；force=True 强制重拉已有（覆盖 raw 与评论）。"""
        return self._pull_with_limit(limit, numbers=list(numbers), force_numbers=force)

    def _pull_with_limit(self, limit: Optional[int] = None, **pull_kwargs) -> int:
        if limit is not None:
            self.puller.max_issues = limit
        return self.puller.pull(**pull_kwargs)

    def canonicalize(self) -> list[KbDocument]:
        return self._recanonicalize(self.cfg, self.project_root, app_cfg=self.app_cfg)
