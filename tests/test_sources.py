"""数据源抽象层测试：注册表、构建、禁用、未实现来源、旧配置折叠、标题策略、拉取能力契约。"""
import unittest
from pathlib import Path
from unittest import mock

from vllm_kb.config import AppConfig, PROJECT_ROOT, SourceCfg
from vllm_kb.sources import (
    BaseSource,
    ExcelSource,
    GithubSource,
    MarkdownSource,
    _stem_title,
    build_sources,
    create_source,
    register_source,
)
from vllm_kb.models import KbDocument


class TestStemTitle(unittest.TestCase):
    """标题策略（2026 定版）：原始文件名 stem 优先，无意义名回退解析提取标题。"""

    def test_meaningful_stem_wins(self):
        # 华为手册：封面/元数据只有产品名，文件名含版本线+手册名+期号——信息量严格更高
        self.assertEqual(
            _stem_title("Atlas A3 中心推理和训练硬件 26.1.x npu-smi 命令参考 02",
                        "Atlas A3 中心推理和训练硬件"),
            "Atlas A3 中心推理和训练硬件 26.1.x npu-smi 命令参考 02")

    def test_numeric_stem_falls_back(self):
        self.assertEqual(_stem_title("12345", "封面产品名"), "封面产品名")

    def test_hex_hash_stem_falls_back(self):
        self.assertEqual(_stem_title("0f8fad5bd988", "Extracted Title"), "Extracted Title")
        self.assertEqual(_stem_title("0f8fad5b-d988-4099", "Extracted Title"), "Extracted Title")

    def test_short_or_empty_stem_falls_back(self):
        self.assertEqual(_stem_title("ab", "Extracted"), "Extracted")
        self.assertEqual(_stem_title("", "Extracted"), "Extracted")
        self.assertEqual(_stem_title("  ", ""), "")

    def test_fallback_chain_ends_at_stem(self):
        self.assertEqual(_stem_title("12345", ""), "12345")
        self.assertEqual(_stem_title("", ""), "")
        # 提取标题为空白字符串时同样回退
        self.assertEqual(_stem_title("安装指南", "   "), "安装指南")


class TestSources(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)  # 所有构造统一临时 root，路径解析不落真实仓库

    def tearDown(self):
        self._tmp.cleanup()

    def test_registry_types(self):
        self.assertIsInstance(create_source(SourceCfg(id="a", type="github"), self.root), GithubSource)
        self.assertIsInstance(create_source(SourceCfg(id="a", type="markdown"), self.root), MarkdownSource)
        self.assertIsInstance(create_source(SourceCfg(id="a", type="excel"), self.root), ExcelSource)

    def test_unknown_type_raises(self):
        with self.assertRaises(ValueError):
            create_source(SourceCfg(id="a", type="nope"), self.root)

    def test_custom_registration(self):
        class MySource(BaseSource):
            type = "custom"

            def pull(self, limit=None) -> int:
                return 0

            def canonicalize(self) -> list[KbDocument]:
                return []

        register_source("custom", MySource)
        try:
            self.assertIsInstance(create_source(SourceCfg(id="c", type="custom"), self.root), MySource)
        finally:
            from vllm_kb import sources as _s

            _s._REGISTRY.pop("custom")

    def test_config_keys_declaration(self):
        """配置键契约：CONFIG_KEYS 声明的键不告警；extra 里的未知键打警告（不报错）。"""
        import tempfile
        from contextlib import redirect_stdout
        from io import StringIO

        tmp = tempfile.TemporaryDirectory()
        try:
            src = GithubSource(SourceCfg(id="gh", type="github", repo="x/y", token="t",
                                         unknown_typo_key="1"), Path(tmp.name))
            out = StringIO()
            with redirect_stdout(out):
                pass  # 告警发生在 __init__（上面已执行），此处重新构造捕获
            src2_io = StringIO()
            with redirect_stdout(src2_io):
                GithubSource(SourceCfg(id="gh", type="github", repo="x/y", token="t",
                                       unknown_typo_key="1"), Path(tmp.name))
            self.assertIn("unknown_typo_key", src2_io.getvalue(), "未知键应告警")
            self.assertIn("已知", src2_io.getvalue())
            # 已知键：无告警
            ok_io = StringIO()
            with redirect_stdout(ok_io):
                GithubSource(SourceCfg(id="gh", type="github", repo="x/y", token="t",
                                       fetch_comments=True), Path(tmp.name))
            self.assertNotIn("⚠️", ok_io.getvalue(), "声明过的键不应告警")
            # 未声明路径键的文件型来源：CONFIG_KEYS 沿用 FileSource（只认 path）
            md_io = StringIO()
            with redirect_stdout(md_io):
                MarkdownSource(SourceCfg(id="md", type="markdown",
                                         path=str(Path(tmp.name) / "i")), Path(tmp.name))
            self.assertNotIn("⚠️", md_io.getvalue())
        finally:
            tmp.cleanup()

    def test_pull_capability_defaults(self):
        """拉取能力契约：文件型/自定义来源的增量/补差/单条默认 = 全量重扫（self.pull）。

        pipeline 据此按调用意图直接分派，不再 isinstance 分支；这是 2026-12 适配器
        重构的核心契约（能力显式化）。"""
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        try:
            root = Path(tmp.name)
            src = create_source(SourceCfg(id="md", type="markdown", path=str(root / "imp")), root)
            calls: list = []
            with mock.patch.object(src, "pull",
                                   side_effect=lambda limit=None, since=None:
                                       calls.append((limit, since)) or 7):
                self.assertEqual(src.pull_incremental(limit=5), 7)
                self.assertEqual(src.pull_incremental(limit=5, since="2026-01-01T00:00:00Z"), 7)
                self.assertEqual(src.pull_missing(limit=5), 7)
                self.assertEqual(src.pull_numbers([1, 2], force=True, limit=5), 7)
            self.assertEqual(calls, [(5, None), (5, "2026-01-01T00:00:00Z"),
                                     (5, None), (5, None)])  # 默认实现统一回落到 self.pull(limit, since)
        finally:
            tmp.cleanup()

    def test_pull_accepts_since_on_all_source_types(self):
        """回归（2026-12-07 部署事故）：pipeline 常规路径统一传 since= 给 src.pull——
        基类契约必须接受它，否则所有来源 TypeError、maintain update 全灭。

        文件型来源显式收下不使用；GitHub 来源透传给 GithubPuller。"""
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        try:
            root = Path(tmp.name)
            md = create_source(SourceCfg(id="md", type="markdown", path=str(root / "i")), root)
            self.assertEqual(md.pull(limit=50, since="2026-08-20T00:00:00Z"), 0)  # 目录不存在 → 0，不抛
            img = create_source(SourceCfg(id="img", type="image"), root)
            self.assertEqual(img.pull(limit=50, since="2026-08-20T00:00:00Z"), 0)
        finally:
            tmp.cleanup()

    def test_pull_quick_capability(self):
        """pull_quick 能力：GithubSource 覆写为切 graphql 传输；默认实现回落常规拉取。"""
        import tempfile

        from unittest import mock

        tmp = tempfile.TemporaryDirectory()
        try:
            src = GithubSource(SourceCfg(id="gh", type="github", repo="vllm-project/vllm-ascend",
                                         token="fake"), Path(tmp.name))
            seen: list[dict] = []
            with mock.patch.object(src.puller, "pull",
                                   side_effect=lambda **kw: seen.append(kw) or 1):
                src.pull_quick(limit=99, since="2026-08-20T00:00:00Z")
            self.assertEqual(seen, [{"since": "2026-08-20T00:00:00Z",
                                     "transport": "graphql"}])
            self.assertEqual(src.puller.max_issues, 99)
        finally:
            tmp.cleanup()

    def test_process_source_passes_since_to_pull(self):
        """回归（同上）：pipeline.process_source 的 since 透传到 src.pull（端到端契约）。"""
        import contextlib
        import io
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        try:
            root = Path(tmp.name)
            seen: list[dict] = []

            class RecordingSource(BaseSource):
                type = "recording"

                def pull(self, limit=None, since=None) -> int:
                    seen.append({"limit": limit, "since": since})
                    return 0

                def canonicalize(self) -> list[KbDocument]:
                    return []

            register_source("recording", RecordingSource)
            try:
                from vllm_kb import pipeline

                cfg = AppConfig.model_validate({
                    "sources": [{"id": "rec", "type": "recording",
                                 "path": str(root / "i")}],
                    "embedding": {"provider": "echo", "dimensions": 8},
                })
                src = build_sources(cfg)[0]
                with contextlib.redirect_stdout(io.StringIO()):
                    pipeline.process_source(src, cfg, pull=True, limit=50,
                                            since="2026-08-20T00:00:00Z")
            finally:
                from vllm_kb import sources as _s

                _s._REGISTRY.pop("recording")
            self.assertEqual(seen, [{"limit": 50, "since": "2026-08-20T00:00:00Z"}])
        finally:
            tmp.cleanup()

    def test_process_source_quick_passthrough(self):
        """quick=True → src.pull_quick（默认实现回落 self.pull(limit, since)）。"""
        import contextlib
        import io
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        try:
            root = Path(tmp.name)
            src = create_source(SourceCfg(id="md2", type="markdown", path=str(root / "i2")), root)
            calls: list = []
            with mock.patch.object(src, "pull",
                                   side_effect=lambda limit=None, since=None:
                                       calls.append((limit, since)) or 0):
                from vllm_kb import pipeline

                pipeline.process_source(src, cfg=None, pull=True, limit=10,
                                        since="2026-01-01T00:00:00Z", quick=True)
            self.assertEqual(calls, [(10, "2026-01-01T00:00:00Z")])
        finally:
            tmp.cleanup()

    def test_github_pull_capability_delegates(self):
        """GitHub 来源的能力方法委托 GithubPuller.pull（参数透传正确）。"""
        import tempfile

        from unittest import mock

        tmp = tempfile.TemporaryDirectory()
        try:
            src = GithubSource(SourceCfg(id="gh", type="github", repo="vllm-project/vllm-ascend",
                                         token="fake"), Path(tmp.name))
            seen: list[dict] = []
            with mock.patch.object(src.puller, "pull",
                                   side_effect=lambda **kw: seen.append(
                                       {**kw, "max_issues": src.puller.max_issues}) or 1):
                src.pull(limit=10)
                src.pull_incremental(limit=20, since="2026-08-20T00:00:00Z")
                src.pull_missing(limit=30)
                src.pull_numbers([20115], force=True, limit=40)
            self.assertEqual(seen[0], {"since": None, "max_issues": 10})
            self.assertEqual(seen[1], {"since": "2026-08-20T00:00:00Z",
                                       "max_issues": 20})
            self.assertEqual(seen[2], {"missing": True, "max_issues": 30})
            self.assertEqual(seen[3], {"numbers": [20115], "force_numbers": True,
                                       "max_issues": 40})
        finally:
            tmp.cleanup()


    def test_unimplemented_source_raises_not_implemented(self):
        # markdown/pdf/excel 已实现；导入目录不存在时返回 0/空（schema-free，不抛错）
        # 临时目录作 project_root：导入路径与资产层（data/assets/*）都不落真实仓库
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        try:
            root = Path(tmp.name)
            nonexistent = str(root / "nonexist")
            src = create_source(SourceCfg(id="xlsx", type="excel", path=nonexistent), root)
            self.assertEqual(src.pull(), 0)
            self.assertEqual(src.canonicalize(), [])
            md = create_source(SourceCfg(id="md", type="markdown", path=nonexistent), root)
            self.assertEqual(md.pull(), 0)
            self.assertEqual(md.canonicalize(), [])
        finally:
            tmp.cleanup()

    def test_github_source_defaults_raw_dir_per_source(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        try:
            root = Path(tmp.name)
            src = create_source(SourceCfg(id="vllm-ascend", type="github"), root)
            self.assertEqual(src.raw_dir.name, "vllm-ascend")
            self.assertEqual(src.raw_dir.parent.name, "raw")
            self.assertEqual(src.puller.repo, "vllm-project/vllm")
        finally:
            tmp.cleanup()

    def test_build_sources_skips_disabled_and_unknown(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        try:
            cfg = AppConfig.model_validate(
                {
                    "sources": [
                        {"id": "a", "type": "github", "enabled": False},
                        {"id": "b", "type": "markdown"},
                        {"id": "c", "type": "ghost-type"},
                    ],
                    "embedding": {"provider": "echo"},
                }
            )
            sources = build_sources(cfg, Path(tmp.name))
            self.assertEqual([s.id for s in sources], ["b"])
        finally:
            tmp.cleanup()

    def test_legacy_github_folding(self):
        """旧版顶层 github 段自动折叠为等效 source（向后兼容）。"""
        cfg = AppConfig.model_validate(
            {
                "github": {"repo": "vllm-project/vllm", "max_issues": 123},
                "embedding": {"provider": "echo"},
            }
        )
        eff = cfg.effective_sources()
        self.assertEqual(len(eff), 1)
        self.assertEqual(eff[0].type, "github")
        self.assertEqual(eff[0].id, "vllm")
        self.assertEqual(eff[0].get("repo"), "vllm-project/vllm")
        self.assertEqual(eff[0].get("max_issues"), 123)

    def test_sources_prefer_over_legacy(self):
        cfg = AppConfig.model_validate(
            {
                "github": {"repo": "old/repo"},
                "sources": [{"id": "new", "type": "github", "repo": "new/repo"}],
                "embedding": {"provider": "echo"},
            }
        )
        eff = cfg.effective_sources()
        self.assertEqual(len(eff), 1)
        self.assertEqual(eff[0].get("repo"), "new/repo")

    def test_collect_docs_empty_when_import_dir_missing(self):
        """流水线 collect_docs：导入目录不存在（markdown/pdf）应返回空而不中断。"""
        import os
        import tempfile
        from vllm_kb.pipeline import collect_docs

        tmp = tempfile.TemporaryDirectory()
        old_root = os.environ.get("VLLM_KB_DATA_ROOT")
        os.environ["VLLM_KB_DATA_ROOT"] = tmp.name
        try:
            cfg = AppConfig.model_validate(
                {
                    "sources": [{"id": "md", "type": "markdown", "path": "x"}],
                    "embedding": {"provider": "echo"},
                }
            )
            docs = collect_docs(cfg, pull=False, limit=None)
            self.assertEqual(docs, [])
        finally:
            if old_root is None:
                os.environ.pop("VLLM_KB_DATA_ROOT", None)
            else:
                os.environ["VLLM_KB_DATA_ROOT"] = old_root
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
