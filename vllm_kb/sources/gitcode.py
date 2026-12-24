"""GitCode 来源适配器（薄壳）：增量/补差/单条补拉与 canonical 再生实现在 gitcode_pull。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..config import PROJECT_ROOT, SourceCfg
from ..models import KbDocument
from .base import BaseSource

if TYPE_CHECKING:  # 仅类型标注用，避免循环导入
    from ..config import AppConfig


class GitcodeSource(BaseSource):
    """GitCode（api.gitcode.com v5 / AtomGit 同源）来源：issue + PR + 评论 + 关联。

    拉取能力（增量/补差/单条）是本来源的显式能力方法——pipeline 按调用意图直接
    调用；其余来源继承 BaseSource 的默认实现。
    """

    type = "gitcode"
    CONFIG_KEYS = {
        "repo": "仓库（owner/name，如 Ascend/memcache）",
        "api_base": "GitCode API 前缀（默认 https://api.gitcode.com/api/v5；api.atomgit.com 同源）",
        "token": "GitCode PAT（明文；推荐 token_env 指向环境变量）",
        "token_env": "读取 token 的环境变量名（默认 GITCODE_TOKEN）",
        "component": "主组件覆盖（默认按仓库推断）",
        "per_page": "分页大小（1~100）",
        "max_issues": "拉取条数上限（0=全量；issues+PRs 合计）",
        "issue_state": "issue 状态过滤（open/closed/all）",
        "include_prs": "是否同时采集 PR",
        "fetch_comments": "是否采集评论（issue → /issues/{n}/comments；PR → /pulls/{n}/comments）",
        "fetch_associations": "是否采集 issue↔PR 关联（/issues/{n}/pull_requests、/pulls/{n}/issues；失败记空）",
        "request_timeout_seconds": "单请求超时秒",
        "max_retries": "服务端错误/限流/传输错误重试次数",
        "retry_backoff_seconds": "重试退避基数秒（指数退避）",
        "max_requests_per_minute": "主动限速：每分钟最多请求数（默认 180；官方默认上限 400/分；0=不启用）",
        "max_requests_per_hour": "主动限速：每小时最多请求数（默认 2400；官方默认上限 4000/时；0=不启用）",
        "raw_dir": "原始数据目录（默认 data/raw/{id}）",
        "checkpoint_file": "断点文件（默认 data/checkpoints/{id}.json）",
        "insecure": "跳过 SSL 证书校验（自签环境）",
    }

    def __init__(self, cfg: SourceCfg, project_root: Path = PROJECT_ROOT,
                 app_cfg: Optional["AppConfig"] = None):
        super().__init__(cfg, project_root, app_cfg=app_cfg)
        from ..gitcode_pull import GitcodePuller, recanonicalize

        # app_cfg 透传：raw/checkpoint 经 AppConfig.resolve（VLLM_KB_DATA_ROOT
        # 数据根重定向对 gitcode 源同样生效，与文件型来源语义一致）
        self.puller = GitcodePuller(cfg, project_root, app_cfg=app_cfg)
        self._recanonicalize = recanonicalize

    def pull(self, limit: Optional[int] = None,
             since: Optional[str] = None) -> int:
        """统一拉取口子：水位线存在 → 时间窗增量；缺失 → 全量枚举建立水位线。
        limit = 本次条数上限；since = 窗口起点显式覆盖（水位线修复/历史补采）。"""
        return self._pull_with_limit(limit, since=since)

    def pull_incremental(self, limit: Optional[int] = None,
                         since: Optional[str] = None) -> int:
        """增量拉取。since 显式覆盖窗口起点；不传 = 常规增量（水位线存在即增量，
        缺失自动全量初始化）。"""
        return self._pull_with_limit(limit, since=since)

    def pull_missing(self, limit: Optional[int] = None) -> int:
        """补缺失：从头枚举全历史，跳过 raw/checkpoint 已有，只拉缺失（含评论/links）。"""
        return self._pull_with_limit(limit, missing=True)

    def pull_numbers(self, numbers: list[int], force: bool = False,
                     limit: Optional[int] = None) -> int:
        """定向补拉指定编号；force=True 强制重拉已有（覆盖 raw/评论/links）。"""
        return self._pull_with_limit(limit, numbers=list(numbers), force_numbers=force)

    def _pull_with_limit(self, limit: Optional[int] = None, **pull_kwargs) -> int:
        if limit is not None:
            self.puller.max_issues = limit
        return self.puller.pull(**pull_kwargs)

    def canonicalize(self) -> list[KbDocument]:
        return self._recanonicalize(self.cfg, self.project_root, app_cfg=self.app_cfg)
