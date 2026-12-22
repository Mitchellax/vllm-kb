"""多仓代码缓存测试（不触网）：版本选择 / 日期 meta / main 分支 / profile 索引与 grep / 构建脚本 mock。

覆盖 v4 §4：
- select_versions：min_version（核心比较）、include_rc（同 core rc）、release-only、.post、
  npu-v* / memcache_release_* 前缀、非法/空、排序；
- VersionedCode：profile 根目录（data/code/repos/{safe_slug}）、index_dirs/exclude_dirs/
  extensions、grep 补 .h/.hpp/.cc/.cxx/.c/.rs、main 快照与 version_info/snapshot_date/branches；
- scripts/build_repo_snapshots.py：GitHub codeload zip（tag/分支）+ GitCode 浅克隆（mock）、
  幂等、网络失败不破坏已有快照/meta、--main-only。
"""
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_repo_snapshots as brs  # noqa: E402

from vllm_kb.code_index import (  # noqa: E402
    CodeIndexError,
    VersionedCode,
    derive_date,
    normalize_iso_datetime,
    parse_version_key,
    safe_repo_slug,
    version_sort_key,
)
from vllm_kb.config import AppConfig  # noqa: E402


def make_cfg(tmp: Path, repos=None) -> AppConfig:
    return AppConfig.model_validate(
        {
            "project": {"name": "test", "data_root": "data"},
            "embedding": {"provider": "echo", "dimensions": 64},
            "storage": {
                "vector_backend": "python",
                "lancedb_path": str(tmp / "vec.json"),
                "sqlite_path": str(tmp / "kb.sqlite3"),
                "canonical_file": str(tmp / "canonical.jsonl"),
                "code_root": str(tmp / "code"),
            },
            "code": {"repo": "vllm-project/vllm-ascend", "versions": [], "repos": repos or []},
        }
    )


def mooncake_profile(**over) -> dict:
    base = {
        "id": "mooncake",
        "host": "github",
        "repo": "kvcache-ai/Mooncake",
        "component": "mooncake",
        "min_version": "v0.3.8.post1",
        "include_rc": False,
        "index_dirs": ["mooncake"],
        "exclude_dirs": ["tests"],
        "extensions": [".py", ".cpp", ".h", ".rs"],
    }
    base.update(over)
    return base


# ---------------- 版本解析/选择（纯函数） ----------------

class TestVersionParsing(unittest.TestCase):
    def test_parse_version_key_shapes(self):
        self.assertEqual(parse_version_key("v0.18.0rc1"), ((0, 18, 0), "rc", 1))
        self.assertEqual(parse_version_key("v0.18.0"), ((0, 18, 0), "release", 0))
        self.assertEqual(parse_version_key("v0.3.8.post1"), ((0, 3, 8), "post", 1))
        self.assertEqual(parse_version_key("v0.3.14.post1"), ((0, 3, 14), "post", 1))
        self.assertEqual(parse_version_key("v0.4.0-beta.1"), ((0, 4, 0), "beta", 1))
        self.assertEqual(parse_version_key("v0.4.0-alpha1"), ((0, 4, 0), "alpha", 1))
        self.assertEqual(parse_version_key("v0.4.0-dev1"), ((0, 4, 0), "dev", 1))
        self.assertEqual(parse_version_key("v0.4.0-pre1"), ((0, 4, 0), "pre", 1))

    def test_prefixed_tags_parse_core(self):
        self.assertEqual(parse_version_key("npu-v0.3.9"), ((0, 3, 9), "release", 0))
        self.assertEqual(parse_version_key("npu-v0.3.9rc1"), ((0, 3, 9), "rc", 1))
        self.assertEqual(parse_version_key("memcache_release_0.1.0"), ((0, 1, 0), "release", 0))
        self.assertEqual(parse_version_key("v0.9.0-dsv3.2"), ((0, 9, 0), "release", 0))

    def test_invalid_tags_return_none(self):
        for bad in ("", "latest", "main", "v1", "release-2026", None):
            self.assertIsNone(parse_version_key(bad), msg=repr(bad))

    def test_version_sort_key_orders_rc_release_post(self):
        versions = ["v0.18.0", "v0.18.0rc1", "v0.18.0.post1", "v0.17.0", "v0.18.1"]
        self.assertEqual(
            sorted(versions, key=version_sort_key),
            ["v0.17.0", "v0.18.0rc1", "v0.18.0", "v0.18.0.post1", "v0.18.1"],
        )
        # 非版本键（main / fork SHA / img tag）排最后，不抛异常
        out = sorted(["main", "v0.18.0", "latest"], key=version_sort_key)
        self.assertEqual(out[0], "v0.18.0")
        self.assertEqual(set(out[1:]), {"main", "latest"})

    def test_date_helpers(self):
        self.assertEqual(normalize_iso_datetime("2026-01-02T01:30:00+08:00"),
                         "2026-01-01T17:30:00Z")
        self.assertEqual(derive_date("2026-05-01T00:00:00Z"), "2026-05-01")
        self.assertEqual(derive_date("", "2026-04-01T10:00:00Z", "2026-03-01T00:00:00Z"),
                         "2026-04-01")
        self.assertEqual(derive_date("bad", "2026-03-01"), "2026-03-01")
        self.assertEqual(derive_date(), "")


class TestSelectVersions(unittest.TestCase):
    TAGS = [
        "v0.3.8", "v0.3.8.post1", "v0.3.8.post2", "v0.3.9", "v0.3.9rc1",
        "v0.3.9.post1", "v0.3.10", "npu-v0.3.9", "v0.4.0-beta.1",
        "v0.4.0-alpha1", "v0.4.0-dev1", "v0.2.9", "latest", "",
    ]

    def test_min_version_core_and_release_only(self):
        got = brs.select_versions(self.TAGS, "v0.3.8.post1", include_rc=False)
        # min 核心 0.3.8：v0.3.8 也纳入；rc/beta/alpha/dev 排除；.post 保留
        self.assertEqual(got, [
            "v0.3.8", "v0.3.8.post1", "v0.3.8.post2",
            "npu-v0.3.9", "v0.3.9", "v0.3.9.post1", "v0.3.10",
        ])

    def test_include_rc_includes_same_core_rc(self):
        got = brs.select_versions(self.TAGS, "v0.3.9", include_rc=True)
        # v0.3.9rc1 与 min 同 core → 纳入；alpha/beta/dev 仍排除
        self.assertEqual(got, [
            "v0.3.9rc1", "npu-v0.3.9", "v0.3.9", "v0.3.9.post1", "v0.3.10",
        ])

    def test_min_version_lower_bound(self):
        got = brs.select_versions(["v0.17.0", "v0.18.0rc1", "v0.18.0", "v0.18.1"],
                                  "v0.18.0", include_rc=True)
        self.assertEqual(got, ["v0.18.0rc1", "v0.18.0", "v0.18.1"])
        got2 = brs.select_versions(["v0.17.0", "v0.18.0rc1", "v0.18.0", "v0.18.1"],
                                   "v0.18.0", include_rc=False)
        self.assertEqual(got2, ["v0.18.0", "v0.18.1"])

    def test_release_only_excludes_all_prerelease_but_keeps_post(self):
        tags = ["v0.4.0", "v0.4.0rc1", "v0.4.0-beta.1", "v0.4.0-alpha.1",
                "v0.4.0-pre1", "v0.4.0.dev1", "v0.4.0.post1"]
        self.assertEqual(brs.select_versions(tags, "v0.4.0", include_rc=False),
                         ["v0.4.0", "v0.4.0.post1"])
        # include_rc 只纳入 rc（同 core）；pre/alpha/beta/dev 仍排除
        self.assertEqual(brs.select_versions(tags, "v0.4.0", include_rc=True),
                         ["v0.4.0rc1", "v0.4.0", "v0.4.0.post1"])

    def test_npu_and_memcache_prefixes(self):
        tags = ["npu-v0.3.9", "v0.3.9", "v1.0.1"]
        got = brs.select_versions(tags, "v0.3.8", include_rc=False)
        self.assertIn("npu-v0.3.9", got)
        self.assertIn("v1.0.1", got)
        # memcache 前缀 tag 可解析；min 按核心比较（0.1.0 < 1.0.4 → 排除）
        self.assertIn("memcache_release_0.1.0",
                      brs.select_versions(["memcache_release_0.1.0", "v1.0.1"], "v0.1.0"))
        self.assertNotIn("memcache_release_0.1.0",
                         brs.select_versions(["memcache_release_0.1.0", "v1.0.1"], "v1.0.4"))

    def test_invalid_and_empty(self):
        self.assertEqual(brs.select_versions([], "v0.18.0"), [])
        self.assertEqual(brs.select_versions(None, "v0.18.0"), [])
        self.assertEqual(brs.select_versions(["latest", "", "v0.18.0"], "v0.18.0"),
                         ["v0.18.0"])
        # min_version 非法：告警但忽略下限，不抛异常
        self.assertEqual(brs.select_versions(["v0.1.0"], "not-a-version"), ["v0.1.0"])

    def test_duplicates_deduped(self):
        self.assertEqual(brs.select_versions(["v0.3.9", "v0.3.9"], "v0.3.8"), ["v0.3.9"])


# ---------------- profile / 根目录 / 索引 / grep ----------------

class TestProfileCodeIndex(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root, repos=[
            mooncake_profile(),
            {"id": "cann/hccl", "host": "gitcode", "repo": "cann/hccl",
             "min_version": "v1.0.0", "index_dirs": ["src"], "extensions": [".cpp", ".h"]},
        ])
        self.code = VersionedCode(self.cfg, repo="mooncake")

    def tearDown(self):
        self.tmp.cleanup()

    def _write_snapshot(self, code: VersionedCode, version: str = "v0.3.9") -> Path:
        snap = code.snapshots_dir / version
        (snap / "mooncake").mkdir(parents=True, exist_ok=True)
        (snap / "mooncake" / "foo.py").write_text(
            "def mooncake_fn():\n"
            "    return 'MOONCAKE_MAGIC'\n", encoding="utf-8")
        (snap / "mooncake" / "bar.h").write_text(
            "#define MOONCAKE_H_MAGIC 1\n"
            "int mooncake_helper() { return 1; }\n", encoding="utf-8")
        (snap / "mooncake" / "baz.rs").write_text(
            "pub fn mooncake_rs() { let _ = \"MOONCAKE_RS_MAGIC\"; }\n",
            encoding="utf-8")
        (snap / "other").mkdir(parents=True, exist_ok=True)
        (snap / "other" / "ignored.py").write_text(
            "def other_fn():\n    return 'MOONCAKE_MAGIC'\n", encoding="utf-8")
        (snap / "mooncake" / "tests").mkdir(parents=True, exist_ok=True)
        (snap / "mooncake" / "tests" / "test_x.py").write_text(
            "def test_should_not_index():\n    return 'MOONCAKE_MAGIC'\n",
            encoding="utf-8")
        (snap / "mooncake" / "README.md").write_text("MOONCAKE_MAGIC\n", encoding="utf-8")
        return snap

    def test_profile_root_mapping_and_legacy(self):
        base = self.cfg.resolve(self.cfg.storage.code_root)
        self.assertEqual(self.code.root, base / "repos" / "mooncake")
        self.assertEqual(VersionedCode(self.cfg, repo="cann/hccl").root,
                         base / "repos" / "cann__hccl")
        # legacy vllm-ascend 根 / vllm 旧目录保持兼容（即使配置了同名 profile）
        self.assertEqual(VersionedCode(self.cfg, repo="vllm-ascend").root, base)
        self.assertEqual(VersionedCode(self.cfg, repo="vllm").root, base / "vllm")
        # 未配置的未知 repo 仍走 data/code/{repo} 兼容；路径穿越拒绝
        self.assertEqual(VersionedCode(self.cfg, repo="bogus").root, base / "bogus")
        cfg_no = make_cfg(self.root)
        self.assertEqual(VersionedCode(cfg_no, repo="cann/hccl").root,
                         base / "cann" / "hccl")
        for bad in ("../evil", "a/../../b", "a\\b", "C:evil", "/abs"):
            with self.assertRaises(CodeIndexError, msg=bad):
                VersionedCode(self.cfg, repo=bad)

    def test_safe_slug(self):
        self.assertEqual(safe_repo_slug("cann/hccl"), "cann__hccl")
        self.assertEqual(safe_repo_slug("Ascend/pytorch"), "Ascend__pytorch")
        self.assertEqual(safe_repo_slug("mooncake"), "mooncake")
        for bad in ("", "../evil", "a\\b", "a:b"):
            with self.assertRaises(CodeIndexError, msg=bad):
                safe_repo_slug(bad)

    def test_profile_index_dirs_exclude_and_extensions(self):
        self._write_snapshot(self.code)
        n = self.code.build_index_for_version("v0.3.9")
        self.assertGreater(n, 0)
        # index_dirs=mooncake：other/ 不索引；exclude_dirs=tests：tests 不索引
        self.assertTrue(self.code.search_symbols("mooncake_fn", "v0.3.9"))
        self.assertTrue(self.code.search_symbols("mooncake_helper", "v0.3.9"))
        self.assertFalse(self.code.search_symbols("other_fn", "v0.3.9"))
        self.assertFalse(self.code.search_symbols("test_should_not_index", "v0.3.9"))
        # grep：不按 index_dirs 收敛（旧的全仓全文检索），extensions 含 .h/.rs；
        # tests/ 仍被 exclude_dirs 排除
        hits = self.code.grep("MOONCAKE_MAGIC", "v0.3.9")
        self.assertTrue(hits)
        self.assertTrue(any(h["file"] == "mooncake/foo.py" for h in hits))
        self.assertTrue(any(h["file"] == "other/ignored.py" for h in hits))
        self.assertFalse(any("tests/" in h["file"] for h in hits))
        self.assertTrue(any(h["file"].endswith("bar.h") for h in self.code.grep("MOONCAKE_H_MAGIC", "v0.3.9")))
        self.assertTrue(any(h["file"].endswith("baz.rs") for h in self.code.grep("MOONCAKE_RS_MAGIC", "v0.3.9")))
        self.assertTrue(any(h["file"] == "other/ignored.py"
                            for h in self.code.grep("MOONCAKE_MAGIC", "v0.3.9", path_sub="other/")))
        self.assertEqual(self.code.read_file("v0.3.9", "mooncake/bar.h").splitlines()[0],
                         "#define MOONCAKE_H_MAGIC 1")

    def test_profile_empty_index_dirs_defaults(self):
        # 新 profile 空 index_dirs → 全仓索引（沿用 exclude_dirs 过滤）；旧两仓保持旧默认
        cfg = make_cfg(self.root, repos=[
            mooncake_profile(index_dirs=[], extensions=[]),
            {"id": "vllm-ascend", "host": "github", "repo": "vllm-project/vllm-ascend"},
            {"id": "vllm", "host": "github", "repo": "vllm-project/vllm"},
        ])
        moon = VersionedCode(cfg, repo="mooncake")
        self.assertEqual(moon.index_dirs, ("",))
        self.assertIn(".h", moon.extensions)
        self.assertIn(".rs", moon.extensions)
        # 新 profile 空 index_dirs：mooncake/ 与 other/ 都索引，tests/ 仍排除
        snap = moon.snapshots_dir / "v0.3.9"
        (snap / "mooncake").mkdir(parents=True)
        (snap / "other").mkdir(parents=True)
        (snap / "tests").mkdir(parents=True)
        (snap / "mooncake" / "foo.py").write_text("def mooncake_fn():\n    pass\n", encoding="utf-8")
        (snap / "other" / "bar.py").write_text("def other_fn():\n    pass\n", encoding="utf-8")
        (snap / "tests" / "test_x.py").write_text("def test_fn():\n    pass\n", encoding="utf-8")
        moon.build_index_for_version("v0.3.9")
        self.assertTrue(moon.search_symbols("mooncake_fn", "v0.3.9"))
        self.assertTrue(moon.search_symbols("other_fn", "v0.3.9"))
        self.assertFalse(moon.search_symbols("test_fn", "v0.3.9"))
        # 旧两仓（即使配了同名 profile 且 index_dirs 空）保持旧默认
        asc = VersionedCode(cfg, repo="vllm-ascend")
        self.assertEqual(asc.index_dirs, ("csrc", "vllm_ascend"))
        vllm = VersionedCode(cfg, repo="vllm")
        self.assertEqual(vllm.index_dirs, ("vllm",))
        # 无 profile 的未知 repo 仍走旧默认
        self.assertEqual(VersionedCode(cfg, repo="bogus").index_dirs, ("csrc", "vllm_ascend"))

    def test_profile_root_marker_indexes_whole_repo(self):
        cfg = make_cfg(self.root, repos=[mooncake_profile(index_dirs=["."])])
        code = VersionedCode(cfg, repo="mooncake")
        snap = code.snapshots_dir / "v0.3.9"
        (snap / "other").mkdir(parents=True)
        (snap / "other" / "ignored.py").write_text("def other_fn():\n    pass\n", encoding="utf-8")
        code.build_index_for_version("v0.3.9")
        self.assertTrue(code.search_symbols("other_fn", "v0.3.9"))
        self.assertTrue(code.grep("other_fn", "v0.3.9", path_sub="ignored.py"))

    def test_legacy_grep_and_index_extensions(self):
        cfg = make_cfg(self.root)
        code = VersionedCode(cfg)
        snap = code.snapshots_dir / "v0.23.0"
        (snap / "csrc").mkdir(parents=True)
        (snap / "vllm_ascend").mkdir(parents=True)
        (snap / "csrc" / "a.h").write_text("int a_helper() { return 1; } // LEGACY_H_MAGIC\n",
                                           encoding="utf-8")
        (snap / "csrc" / "b.c").write_text("int b_helper(void) { return 2; } // LEGACY_C_MAGIC\n",
                                           encoding="utf-8")
        (snap / "csrc" / "c.rs").write_text("pub fn c_helper() {} // LEGACY_RS_MAGIC\n",
                                            encoding="utf-8")
        (snap / "vllm_ascend" / "d.py").write_text("def d_helper():\n    pass\n",
                                                   encoding="utf-8")
        code.build_index_for_version("v0.23.0")
        for marker, suffix in (("LEGACY_H_MAGIC", "a.h"), ("LEGACY_C_MAGIC", "b.c"),
                               ("LEGACY_RS_MAGIC", "c.rs")):
            hits = code.grep(marker, "v0.23.0")
            self.assertTrue(any(h["file"].endswith(suffix) for h in hits), msg=suffix)
        self.assertTrue(code.search_symbols("d_helper", "v0.23.0"))
        self.assertTrue(code.search_symbols("a_helper", "v0.23.0"))

    def test_available_versions_sorted_with_main_last(self):
        for v in ("v0.3.10", "v0.3.9", "v0.18.0rc1", "main"):
            (self.code.snapshots_dir / v).mkdir(parents=True, exist_ok=True)
            (self.code.snapshots_dir / v / "mooncake").mkdir(exist_ok=True)
            (self.code.snapshots_dir / v / "mooncake" / "x.py").write_text("x = 1\n", encoding="utf-8")
        self.assertEqual(self.code.available_versions,
                         ["v0.3.9", "v0.3.10", "v0.18.0rc1", "main"])

    def test_main_snapshot_meta_date_and_branches(self):
        # 造 main 快照 + meta（通过 build_repo_snapshots 的 meta 写入逻辑）
        # 真实 codeload zip 带顶层目录 Mooncake-main/（_repo_root 下钻一层）
        snap = self.code.snapshots_dir / "main"
        (snap / "Mooncake-main" / "mooncake").mkdir(parents=True)
        (snap / "Mooncake-main" / "mooncake" / "foo.py").write_text(
            "def main_fn():\n    return 'MAIN'\n", encoding="utf-8")
        profile = self.cfg.code.repos[0]
        brs.write_version_meta(self.code, profile, "main", {
            "version": "main", "repo": "mooncake", "repo_slug": "kvcache-ai/Mooncake",
            "host": "github", "ref": "main", "branch": "main", "ref_type": "branch",
            "is_default": True, "commit": "m" * 40,
            "commit_date": "2026-06-01T12:00:00Z", "tag_date": "", "release_date": "",
            "date": "2026-06-01", "fetched_at": "2026-06-02T00:00:00Z", "snapshot": "main",
        })
        self.assertIn("main", self.code.available_versions)
        self.assertEqual(self.code.available_versions[-1], "main")
        self.assertTrue(self.code.has_version("main"))
        self.assertTrue(self.code.snapshot_exists("main"))
        self.assertEqual(self.code.ensure_snapshot("main"), snap)
        info = self.code.version_info("main")
        self.assertEqual(info["date"], "2026-06-01")
        self.assertEqual(info["commit"], "m" * 40)
        self.assertEqual(info["ref"], "main")
        self.assertEqual(info["commit_date"], "2026-06-01T12:00:00Z")
        self.assertEqual(info["fetched_at"], "2026-06-02T00:00:00Z")
        self.assertEqual(self.code.snapshot_date("main"), "2026-06-01")
        self.assertEqual(self.code.branches, [{
            "name": "main", "commit": "m" * 40,
            "commit_date": "2026-06-01T12:00:00Z", "is_default": True,
        }])
        self.assertIn("main_fn", self.code.read_file("main", "mooncake/foo.py"))
        self.code.build_index_for_version("main")
        self.assertTrue(self.code.search_symbols("main_fn", "main"))

    def test_main_meta_can_point_to_other_snapshot_dir(self):
        snap = self.code.snapshots_dir / "main-v1"
        (snap / "Mooncake-main-v1" / "mooncake").mkdir(parents=True)
        (snap / "Mooncake-main-v1" / "mooncake" / "foo.py").write_text(
            "def main_v1_fn():\n    pass\n", encoding="utf-8")
        profile = self.cfg.code.repos[0]
        brs.write_version_meta(self.code, profile, "main", {
            "version": "main", "ref": "main", "commit": "a" * 40,
            "commit_date": "2026-06-03T00:00:00Z", "snapshot": "main-v1",
        })
        self.assertIn("main", self.code.available_versions)
        self.assertEqual(self.code.ensure_snapshot("main"), snap)
        self.assertIn("main_v1_fn", self.code.read_file("main", "mooncake/foo.py"))

    def test_version_meta_dates_and_fallback(self):
        # 直接写 meta/{version}.json，验证 version_info/snapshot_date 的日期优先级
        self.code.meta_dir.mkdir(parents=True, exist_ok=True)
        self.code.meta_dir.joinpath("v0.3.9.json").write_text(json.dumps({
            "version": "v0.3.9", "commit": "c" * 40,
            "commit_date": "2026-01-01T00:00:00Z",
            "tag_date": "2026-02-01T00:00:00Z",
            "release_date": "2026-03-01T00:00:00Z",
            "fetched_at": "2026-06-01T00:00:00Z",
        }), encoding="utf-8")
        info = self.code.version_info("v0.3.9")
        self.assertEqual(info["date"], "2026-03-01")  # release > tag > commit
        self.assertEqual(self.code.snapshot_date("v0.3.9"), "2026-03-01")
        self.assertEqual(info["commit"], "c" * 40)
        self.assertEqual(info["ref"], "")

        self.code.meta_dir.joinpath("v0.3.10.json").write_text(json.dumps({
            "version": "v0.3.10", "commit": "d" * 40,
            "commit_date": "2026-04-01T01:30:00+08:00",
        }), encoding="utf-8")
        # 只有 commit_date（带时区）→ UTC 归一后 date = 2026-03-31
        self.assertEqual(self.code.version_info("v0.3.10")["date"], "2026-03-31")
        self.assertEqual(self.code.snapshot_date("v0.3.10"), "2026-03-31")

        # 根 meta 的 versions 兜底（无每版本文件时）
        self.code.meta_dir.joinpath("v0.3.11.json").unlink(missing_ok=True)
        self.code.meta_path.write_text(json.dumps({
            "repo": "mooncake",
            "versions": {"v0.3.11": {"commit": "e" * 40, "tag_date": "2026-05-05T00:00:00Z"}},
        }), encoding="utf-8")
        self.assertEqual(self.code.version_info("v0.3.11")["date"], "2026-05-05")
        self.assertEqual(self.code.version_info("v9.9.9"), {})

    def test_meta_unknown_version_empty(self):
        self.assertEqual(self.code.version_info("v9.9.9"), {})
        self.assertEqual(self.code.snapshot_date("v9.9.9"), "")


# ---------------- 构建脚本：GitHub / GitCode（全 mock，不触网） ----------------

TAGS = [
    "v0.3.8", "v0.3.8.post1", "v0.3.9", "v0.3.9rc1",
    "v0.4.0-beta.1", "v0.3.10", "npu-v0.3.9",
]


def _github_zip_bytes(ref: str) -> dict:
    """codeload zip 形态：顶层 {repo}-{ref}/，仓库根下 mooncake/ + tests/。"""
    top = f"Mooncake-{ref}"
    if ref == "main":
        foo = "def mooncake_fn():\n    return 'MOONCAKE_MAIN_MAGIC'\n"
    else:
        foo = "def mooncake_fn():\n    return 'MOONCAKE_MAGIC'\n"
    return {
        f"{top}/mooncake/foo.py": foo,
        f"{top}/mooncake/bar.h": "#define MOONCAKE_H_MAGIC 1\nint mooncake_helper() { return 1; }\n",
        f"{top}/tests/test_x.py": "def test_should_not_index():\n    pass\n",
        f"{top}/README.md": "MOONCAKE_MAGIC\n",
    }


def _fake_download_github(repo, ref, dest, insecure=False, base_url="", ref_type="tag",
                          force=False, max_retries=3):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w") as zf:
        for name, content in _github_zip_bytes(ref).items():
            zf.writestr(name, content)
    return True


def _fake_commit_github(repo, ref, insecure=False, api_base=""):
    if ref in ("main", "master"):
        return {"commit": "m" * 40, "commit_date": "2026-06-01T12:00:00Z"}
    date = {
        "v0.3.8": "2026-03-01T00:00:00Z",
        "v0.3.8.post1": "2026-03-15T00:00:00Z",
        "v0.3.9": "2026-04-01T00:00:00Z",
        "npu-v0.3.9": "2026-04-02T00:00:00Z",
        "v0.3.10": "2026-05-01T00:00:00Z",
    }.get(ref, "2026-01-01T00:00:00Z")
    return {"commit": hashlib.sha1(str(ref).encode()).hexdigest(), "commit_date": date}


def _fake_releases_github(repo, insecure=False, api_base=""):
    return {
        "v0.3.8": {"release_date": "2026-03-02T00:00:00Z", "prerelease": False},
        "v0.3.8.post1": {"release_date": "2026-03-16T00:00:00Z", "prerelease": False},
        "v0.3.9": {"release_date": "2026-04-05T00:00:00Z", "prerelease": False},
    }


class TestBuildGitHub(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root, repos=[mooncake_profile()])
        self.profile = self.cfg.code.repos[0]
        self.patches = [
            mock.patch.object(brs, "github_list_tags", return_value=list(TAGS)),
            mock.patch.object(brs, "github_list_releases", side_effect=_fake_releases_github),
            mock.patch.object(brs, "github_commit_info", side_effect=_fake_commit_github),
            mock.patch.object(brs, "github_default_branch", return_value="main"),
            mock.patch.object(brs, "download_zip", side_effect=_fake_download_github),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_build_github_profile(self):
        summary = brs.build_profile(self.cfg, self.profile)
        self.assertEqual(summary["errors"], [])
        self.assertEqual(summary["versions"], [
            "v0.3.8", "v0.3.8.post1", "npu-v0.3.9", "v0.3.9", "v0.3.10",
        ])
        self.assertEqual(summary["main"]["ref"], "main")

        code = VersionedCode(self.cfg, repo="mooncake")
        self.assertEqual(code.root, self.root / "code" / "repos" / "mooncake")
        self.assertEqual(code.available_versions, [
            "v0.3.8", "v0.3.8.post1", "npu-v0.3.9", "v0.3.9", "v0.3.10", "main",
        ])
        # 每个版本 zip + 快照 + meta
        for v in ("v0.3.8", "v0.3.8.post1", "npu-v0.3.9", "v0.3.9", "v0.3.10", "main"):
            self.assertTrue((code.zips_dir / f"{v}.zip").exists(), msg=v)
            self.assertTrue((code.snapshots_dir / v).is_dir(), msg=v)
            self.assertTrue((code.meta_dir / f"{v}.json").exists(), msg=v)
        # tag 日期：release 发布日优先；无 release 的用 commit 日
        self.assertEqual(code.snapshot_date("v0.3.9"), "2026-04-05")
        self.assertEqual(code.version_info("v0.3.9")["release_date"], "2026-04-05T00:00:00Z")
        self.assertEqual(code.version_info("v0.3.9")["commit_date"], "2026-04-01T00:00:00Z")
        self.assertEqual(code.snapshot_date("v0.3.10"), "2026-05-01")
        self.assertEqual(code.snapshot_date("npu-v0.3.9"), "2026-04-02")
        # main：HEAD commit 日 + 实际分支 + branches
        self.assertEqual(code.snapshot_date("main"), "2026-06-01")
        self.assertEqual(code.version_info("main")["ref"], "main")
        self.assertEqual(code.version_info("main")["commit"], "m" * 40)
        self.assertEqual(code.branches, [{
            "name": "main", "commit": "m" * 40,
            "commit_date": "2026-06-01T12:00:00Z", "is_default": True,
        }])
        # 仓级 meta 清单
        root_meta = json.loads((code.root / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(root_meta["repo"], "mooncake")
        self.assertIn("v0.3.9", root_meta["versions"])
        self.assertEqual(root_meta["main"]["commit"], "m" * 40)
        self.assertEqual(root_meta["branches"][0]["name"], "main")
        # 索引/检索：profile 的 index_dirs/extensions/exclude_dirs 生效
        self.assertTrue(code.search_symbols("mooncake_fn", "v0.3.9"))
        self.assertFalse(code.search_symbols("test_should_not_index", "v0.3.9"))
        self.assertTrue(code.grep("MOONCAKE_H_MAGIC", "v0.3.9"))
        self.assertIn("MOONCAKE_MAGIC", code.read_file("v0.3.9", "mooncake/foo.py"))
        self.assertIn("MOONCAKE_MAIN_MAGIC", code.read_file("main", "mooncake/foo.py"))
        self.assertTrue(code.search_symbols("mooncake_fn", "main"))

    def test_second_run_is_idempotent_no_download(self):
        brs.build_profile(self.cfg, self.profile)
        with mock.patch.object(brs, "download_zip",
                               side_effect=AssertionError("幂等轮不应重新下载")), \
                mock.patch.object(brs, "github_commit_info",
                                  side_effect=_fake_commit_github) as m_commit:
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertEqual(summary["errors"], [])
        # main 仍需查 HEAD（1 次），tag 旧 meta 有 commit_date 不再查 commit API
        self.assertEqual(m_commit.call_count, 1)
        self.assertEqual(m_commit.call_args[0][1], "main")

    def test_main_only_skips_tag_listing(self):
        with mock.patch.object(brs, "github_list_tags",
                               side_effect=AssertionError("--main-only 不应列 tag")), \
                mock.patch.object(brs, "download_zip", side_effect=_fake_download_github):
            summary = brs.build_profile(self.cfg, self.profile, main_only=True)
        self.assertEqual(summary["versions"], [])
        self.assertEqual(summary["main"]["ref"], "main")
        code = VersionedCode(self.cfg, repo="mooncake")
        self.assertEqual(code.available_versions, ["main"])
        self.assertTrue(code.snapshot_exists("main"))

    def test_network_failure_preserves_existing_main(self):
        brs.build_profile(self.cfg, self.profile)
        code = VersionedCode(self.cfg, repo="mooncake")
        old_meta = json.loads((code.meta_dir / "main.json").read_text(encoding="utf-8"))
        old_content = code.read_file("main", "mooncake/foo.py")

        # HEAD 变了，但下载失败 → 旧 main 快照/meta 原样保留
        def new_commit(repo, ref, **kwargs):
            if ref == "main":
                return {"commit": "n" * 40, "commit_date": "2026-07-01T00:00:00Z"}
            return _fake_commit_github(repo, ref)

        with mock.patch.object(brs, "github_commit_info", side_effect=new_commit), \
                mock.patch.object(brs, "download_zip", return_value=False), \
                mock.patch.object(brs, "github_list_tags", return_value=[]):
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertIn("main", summary["errors"])
        self.assertEqual(code.version_info("main")["commit"], old_meta["commit"])
        self.assertEqual(code.snapshot_date("main"), "2026-06-01")
        self.assertEqual(code.read_file("main", "mooncake/foo.py"), old_content)

    def test_tag_download_failure_keeps_existing_and_adds_nothing(self):
        # 首轮 min=v0.3.9 只建 v0.3.9；次轮放宽到 v0.3.8.post1 但 v0.3.8 下载失败
        self.profile.min_version = "v0.3.9"
        brs.build_profile(self.cfg, self.profile)
        code = VersionedCode(self.cfg, repo="mooncake")
        before = code.version_info("v0.3.9")
        self.profile.min_version = "v0.3.8.post1"
        with mock.patch.object(brs, "download_zip", return_value=False):
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertIn("v0.3.8", summary["errors"])
        self.assertNotIn("v0.3.8", code.available_versions)
        self.assertFalse((code.snapshots_dir / "v0.3.8").exists())
        self.assertEqual(code.version_info("v0.3.9"), before)

    def test_main_new_commit_without_date_does_not_keep_old_date(self):
        """HEAD 变了但新 commit 日期取不到：宁可 date 为空，也不写旧 commit 的日期。"""
        brs.build_profile(self.cfg, self.profile)
        code = VersionedCode(self.cfg, repo="mooncake")
        old = code.version_info("main")
        self.assertEqual(old["commit"], "m" * 40)
        self.assertEqual(code.snapshot_date("main"), "2026-06-01")

        def new_commit(repo, ref, **kwargs):
            if ref == "main":
                return {"commit": "n" * 40, "commit_date": ""}
            return _fake_commit_github(repo, ref)

        with mock.patch.object(brs, "github_commit_info", side_effect=new_commit), \
                mock.patch.object(brs, "download_zip", side_effect=_fake_download_github), \
                mock.patch.object(brs, "github_list_tags", return_value=[]):
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertEqual(summary["errors"], [])
        info = code.version_info("main")
        self.assertEqual(info["commit"], "n" * 40)
        self.assertEqual(info["commit_date"], "")
        self.assertEqual(info["date"], "")
        self.assertEqual(code.snapshot_date("main"), "")

    def test_main_refresh_replaces_snapshot_on_new_head(self):
        """HEAD 变化且下载成功：main 快照内容/meta 刷新，索引重建。"""
        brs.build_profile(self.cfg, self.profile)
        code = VersionedCode(self.cfg, repo="mooncake")
        self.assertIn("MOONCAKE_MAIN_MAGIC", code.read_file("main", "mooncake/foo.py"))

        def download_v2(repo, ref, dest, **kwargs):
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest, "w") as zf:
                top = f"Mooncake-{ref}"
                zf.writestr(f"{top}/mooncake/foo.py",
                            "def mooncake_fn():\n    return 'MOONCAKE_MAIN_V2_MAGIC'\n")
            return True

        def commit_v2(repo, ref, **kwargs):
            if ref == "main":
                return {"commit": "v" * 40, "commit_date": "2026-07-01T00:00:00Z"}
            return _fake_commit_github(repo, ref)

        with mock.patch.object(brs, "github_commit_info", side_effect=commit_v2), \
                mock.patch.object(brs, "download_zip", side_effect=download_v2), \
                mock.patch.object(brs, "github_list_tags", return_value=[]):
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertEqual(summary["errors"], [])
        info = code.version_info("main")
        self.assertEqual(info["commit"], "v" * 40)
        self.assertEqual(info["date"], "2026-07-01")
        self.assertEqual(code.snapshot_date("main"), "2026-07-01")
        text = code.read_file("main", "mooncake/foo.py")
        self.assertIn("MOONCAKE_MAIN_V2_MAGIC", text)
        self.assertNotIn("MOONCAKE_MAIN_MAGIC", text)


class TestBuildGitCode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root, repos=[{
            "id": "cann/hccl", "host": "gitcode", "repo": "cann/hccl",
            "component": "hccl", "min_version": "v1.0.0", "include_rc": False,
            "index_dirs": ["src"], "exclude_dirs": ["tests"],
            "extensions": [".cpp", ".h"],
        }])
        self.profile = self.cfg.code.repos[0]
        self.fetch_calls = []

        def fake_fetch(repo, ref, target_dir, wrapper, insecure=False, git_base="",
                       is_branch=False):
            self.fetch_calls.append((repo, ref, wrapper, is_branch))
            target_dir = Path(target_dir)
            if is_branch:
                commit, date = "a" * 40, "2026-06-02T00:00:00Z"
                content = "void hccl_main() { /* HCCL_MAIN_MAGIC */ }\n"
            else:
                commit = hashlib.sha1(str(ref).encode()).hexdigest()
                date = "2026-05-02T00:00:00Z"
                content = f"void hccl_tag() {{ /* HCCL_TAG_MAGIC {ref} */ }}\n"
            wdir = target_dir / wrapper
            (wdir / "src").mkdir(parents=True, exist_ok=True)
            (wdir / "src" / "foo.cpp").write_text(content, encoding="utf-8")
            (wdir / "src" / "bar.h").write_text(
                "#define HCCL_H_MAGIC 1\nint hccl_helper() { return 1; }\n",
                encoding="utf-8")
            (wdir / "tests").mkdir(parents=True, exist_ok=True)
            (wdir / "tests" / "test_x.cpp").write_text(
                "void test_should_not_index() { /* HCCL_TAG_MAGIC */ }\n",
                encoding="utf-8")
            return {"commit": commit, "commit_date": date,
                    "tag_date": "" if is_branch else date}

        self.patches = [
            mock.patch.object(brs, "gitcode_list_tags",
                              return_value=["v0.9.0", "v1.0.0", "v1.1.0", "v1.2.0-rc1"]),
            mock.patch.object(brs, "gitcode_default_branch",
                              return_value=("master", "a" * 40)),
            mock.patch.object(brs, "gitcode_fetch_snapshot", side_effect=fake_fetch),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_build_gitcode_profile(self):
        summary = brs.build_profile(self.cfg, self.profile)
        self.assertEqual(summary["errors"], [])
        self.assertEqual(summary["versions"], ["v1.0.0", "v1.1.0"])
        self.assertEqual(summary["main"]["ref"], "master")

        code = VersionedCode(self.cfg, repo="cann/hccl")
        self.assertEqual(code.root, self.root / "code" / "repos" / "cann__hccl")
        self.assertEqual(code.available_versions, ["v1.0.0", "v1.1.0", "main"])
        self.assertEqual(code.snapshot_date("v1.0.0"), "2026-05-02")
        self.assertEqual(code.snapshot_date("main"), "2026-06-02")
        self.assertEqual(code.version_info("main")["ref"], "master")
        self.assertEqual(code.branches, [{
            "name": "master", "commit": "a" * 40,
            "commit_date": "2026-06-02T00:00:00Z", "is_default": True,
        }])
        # GitCode 浅克隆工作树包一层 wrapper：read_file 相对仓库根仍正确
        self.assertIn("HCCL_TAG_MAGIC v1.0.0", code.read_file("v1.0.0", "src/foo.cpp"))
        self.assertIn("HCCL_MAIN_MAGIC", code.read_file("main", "src/foo.cpp"))
        # 索引/检索：src/ 内 .cpp/.h，tests/ 排除
        self.assertTrue(code.search_symbols("hccl_tag", "v1.0.0"))
        self.assertTrue(code.search_symbols("hccl_helper", "v1.0.0"))
        self.assertFalse(code.search_symbols("test_should_not_index", "v1.0.0"))
        self.assertTrue(code.grep("HCCL_H_MAGIC", "v1.0.0"))
        self.assertFalse(any("tests/" in h["file"] for h in code.grep("HCCL_TAG_MAGIC", "v1.0.0")))
        # wrapper 与分支参数
        self.assertTrue(any(c[2] == "cann__hccl" for c in self.fetch_calls))
        self.assertTrue(any(c[3] is True and c[1] == "master" for c in self.fetch_calls))

    def test_second_run_skips_clone_for_unchanged(self):
        brs.build_profile(self.cfg, self.profile)
        self.fetch_calls.clear()
        with mock.patch.object(brs, "gitcode_list_tags",
                               return_value=["v1.0.0", "v1.1.0"]), \
                mock.patch.object(brs, "gitcode_default_branch",
                                  return_value=("master", "a" * 40)):
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertEqual(summary["errors"], [])
        # HEAD 未变、tag 已有 meta → 全部跳过 clone
        self.assertEqual(self.fetch_calls, [])

    def test_network_failure_preserves_existing(self):
        brs.build_profile(self.cfg, self.profile)
        code = VersionedCode(self.cfg, repo="cann/hccl")
        old_main = code.version_info("main")
        old_v1 = code.version_info("v1.0.0")
        with mock.patch.object(brs, "gitcode_list_tags",
                               return_value=["v1.0.0", "v1.1.0"]), \
                mock.patch.object(brs, "gitcode_default_branch",
                                  return_value=("master", "z" * 40)), \
                mock.patch.object(brs, "gitcode_fetch_snapshot", return_value=None):
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertIn("main", summary["errors"])
        self.assertEqual(code.version_info("main"), old_main)
        self.assertEqual(code.version_info("v1.0.0"), old_v1)
        self.assertTrue(code.snapshot_exists("main"))


def _vllm_zip_bytes(ref: str) -> dict:
    top = f"vllm-{ref}"
    return {
        f"{top}/vllm/utils.py": "def get_ip():\n    return '127.0.0.1'\n",
        f"{top}/vllm/__init__.py": "__version__ = '0'\n",
    }


def _fake_download_vllm(repo, ref, dest, insecure=False, base_url="", ref_type="tag",
                        force=False, max_retries=3):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w") as zf:
        for name, content in _vllm_zip_bytes(ref).items():
            zf.writestr(name, content)
    return True


def _fake_commit_vllm(repo, ref, insecure=False, api_base=""):
    if ref in ("main", "master"):
        return {"commit": "m" * 40, "commit_date": "2026-06-01T00:00:00Z"}
    return {"commit": hashlib.sha1(str(ref).encode()).hexdigest(),
            "commit_date": "2026-04-01T00:00:00Z"}


class TestVllmVersionKeys(unittest.TestCase):
    """vllm profile：版本键去前导 v（旧约定 0.22.1），目录仍 data/code/vllm；main 键统一 main。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root, repos=[{
            "id": "vllm", "host": "github", "repo": "vllm-project/vllm",
            "component": "vllm", "min_version": "v0.18.0",
        }])
        self.profile = self.cfg.code.repos[0]

    def tearDown(self):
        self.tmp.cleanup()

    def test_version_key_for_tag(self):
        self.assertEqual(brs.version_key_for_tag(self.profile, "v0.22.1"), "0.22.1")
        self.assertEqual(brs.version_key_for_tag(self.profile, "0.22.1"), "0.22.1")
        self.assertEqual(brs.version_key_for_tag(self.profile, "v0.22.1rc1"), "0.22.1rc1")
        asc = brs.CodeRepoCfg(id="vllm-ascend", repo="vllm-project/vllm-ascend")
        self.assertEqual(brs.version_key_for_tag(asc, "v0.23.0"), "v0.23.0")
        moon = brs.CodeRepoCfg(id="mooncake", repo="kvcache-ai/Mooncake")
        self.assertEqual(brs.version_key_for_tag(moon, "v0.3.9"), "v0.3.9")

    def test_build_vllm_strips_v_and_reuses_old_dir(self):
        # 预置旧约定快照（0.22.1，无 v、无 meta）：应被复用而不是生成 v0.22.1 重复版本
        code = VersionedCode(self.cfg, repo="vllm")
        self.assertEqual(code.root, self.root / "code" / "vllm")
        old_zip = code.zips_dir / "0.22.1.zip"
        old_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(old_zip, "w") as zf:
            for name, content in _vllm_zip_bytes("v0.22.1").items():
                zf.writestr(name, content)
        old_snap = code.snapshots_dir / "0.22.1"
        (old_snap / "vllm-v0.22.1" / "vllm").mkdir(parents=True)
        (old_snap / "vllm-v0.22.1" / "vllm" / "utils.py").write_text(
            "def get_ip():\n    return '127.0.0.1'\n", encoding="utf-8")

        with mock.patch.object(brs, "github_list_tags",
                               return_value=["v0.17.0", "v0.18.0", "v0.22.1"]), \
                mock.patch.object(brs, "github_list_releases", return_value={}), \
                mock.patch.object(brs, "github_commit_info", side_effect=_fake_commit_vllm), \
                mock.patch.object(brs, "github_default_branch", return_value="main"), \
                mock.patch.object(brs, "download_zip",
                                  side_effect=_fake_download_vllm) as m_dl:
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertEqual(summary["errors"], [])
        self.assertEqual(summary["versions"], ["0.18.0", "0.22.1"])
        self.assertEqual(summary["main"]["ref"], "main")
        # 旧目录 data/code/vllm；版本键去 v，旧 0.22.1 不重复
        self.assertEqual(code.available_versions, ["0.18.0", "0.22.1", "main"])
        for v in ("0.18.0", "0.22.1", "main"):
            self.assertTrue((code.snapshots_dir / v).is_dir(), msg=v)
            self.assertTrue((code.meta_dir / f"{v}.json").exists(), msg=v)
        self.assertEqual(code.version_info("0.18.0")["ref"], "v0.18.0")
        self.assertEqual(code.version_info("0.18.0")["version"], "0.18.0")
        self.assertEqual(code.version_info("0.22.1")["ref"], "v0.22.1")
        self.assertEqual(code.snapshot_date("0.18.0"), "2026-04-01")
        self.assertEqual(code.snapshot_date("main"), "2026-06-01")
        self.assertIn("get_ip", code.read_file("0.22.1", "vllm/utils.py"))
        self.assertTrue(code.search_symbols("get_ip", "0.18.0"))
        self.assertTrue(code.search_symbols("get_ip", "main"))
        # 旧 0.22.1 zip 已存在 → 不重新下载；只下 0.18.0 与 main
        dl_refs = [c.args[1] for c in m_dl.call_args_list]
        self.assertNotIn("v0.22.1", dl_refs)
        self.assertIn("v0.18.0", dl_refs)
        self.assertIn("main", dl_refs)

    def test_build_vllm_explicit_old_key_downloads_v_tag(self):
        # 显式 versions 写成旧键 0.22.1：下载时回退尝试 v0.22.1；存储键仍 0.22.1
        self.profile.versions = ["0.22.1"]
        with mock.patch.object(brs, "github_list_tags", return_value=[]), \
                mock.patch.object(brs, "github_list_releases", return_value={}), \
                mock.patch.object(brs, "github_commit_info", side_effect=_fake_commit_vllm), \
                mock.patch.object(brs, "github_default_branch", return_value="main"), \
                mock.patch.object(brs, "download_zip",
                                  side_effect=_fake_download_vllm) as m_dl:
            summary = brs.build_profile(self.cfg, self.profile)
        self.assertEqual(summary["versions"], ["0.22.1"])
        code = VersionedCode(self.cfg, repo="vllm")
        self.assertIn("0.22.1", code.available_versions)
        self.assertNotIn("v0.22.1", code.available_versions)
        self.assertEqual(code.version_info("0.22.1")["ref"], "v0.22.1")
        dl_refs = [c.args[1] for c in m_dl.call_args_list]
        self.assertIn("v0.22.1", dl_refs)


class TestProfileFilter(unittest.TestCase):
    def test_enabled_and_repo_id_filter(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td), repos=[
                mooncake_profile(),
                {"id": "memcache", "host": "gitcode", "repo": "Ascend/memcache",
                 "min_version": "v1.0.4", "enabled": False},
            ])
            self.assertEqual([p.id for p in brs._filter_profiles(cfg, None)], ["mooncake"])
            self.assertEqual([p.id for p in brs._filter_profiles(cfg, ["mooncake"])],
                             ["mooncake"])
            # disabled profile 不参与构建（即使 --repo-id 点名）
            self.assertEqual(brs._filter_profiles(cfg, ["memcache"]), [])


class TestGitHelpers(unittest.TestCase):
    def test_parse_ls_remote_tags_prefers_peeled(self):
        out = (
            "1111111111111111111111111111111111111111\trefs/tags/v1.0.0\n"
            "2222222222222222222222222222222222222222\trefs/tags/v1.0.0^{}\n"
            "3333333333333333333333333333333333333333\trefs/tags/npu-v0.3.9\n"
            "4444444444444444444444444444444444444444\trefs/heads/main\n"
        )
        self.assertEqual(brs.parse_ls_remote_tags(out), {
            "v1.0.0": "2" * 40,
            "npu-v0.3.9": "3" * 40,
        })

    def test_parse_ls_remote_heads_and_symref(self):
        out = ("ref: refs/heads/master\tHEAD\n"
               "abcdef1234567890abcdef1234567890abcdef12\tHEAD\n"
               "1111111111111111111111111111111111111111\trefs/heads/master\n")
        self.assertEqual(brs.parse_ls_remote_symref(out),
                         ("master", "abcdef1234567890abcdef1234567890abcdef12"))
        self.assertEqual(brs.parse_ls_remote_heads(out), {
            "master": "1" * 40,
        })

    def test_gitcode_default_branch_auto(self):
        symref = ("ref: refs/heads/main\tHEAD\n"
                  "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\tHEAD\n")
        with mock.patch.object(brs, "_git_output", return_value=symref):
            self.assertEqual(brs.gitcode_default_branch("cann/hccl"), ("main", "a" * 40))
        # 显式 main_ref 优先（不探测 HEAD）
        heads = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/heads/release/0.18\n"
        with mock.patch.object(brs, "_git_output", return_value=heads) as m:
            self.assertEqual(brs.gitcode_default_branch("cann/hccl", main_ref="release/0.18"),
                             ("release/0.18", "b" * 40))
        self.assertIn("--heads", m.call_args[0][0])

    def test_download_zip_urls_and_failure_preserves_old(self):
        import urllib.error

        class _Resp:
            def __init__(self, data=b"PK\x03\x04" + b"x" * 2000):
                self._data = data
                self._done = False

            def read(self, n=-1):
                if self._done:
                    return b""
                self._done = True
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "zips" / "v0.3.9.zip"
            with mock.patch.object(brs, "_opener") as mo:
                mo.return_value.open.return_value = _Resp()
                self.assertTrue(brs.download_zip("kvcache-ai/Mooncake", "v0.3.9", dest))
            req = mo.return_value.open.call_args[0][0]
            self.assertEqual(
                req.full_url,
                "https://codeload.github.com/kvcache-ai/Mooncake/zip/refs/tags/v0.3.9")
            self.assertGreater(dest.stat().st_size, 1000)

            # 分支 URL（main 刷新）
            dest_main = Path(td) / "zips" / "main.zip"
            with mock.patch.object(brs, "_opener") as mo:
                mo.return_value.open.return_value = _Resp()
                self.assertTrue(brs.download_zip("kvcache-ai/Mooncake", "main", dest_main,
                                                 ref_type="branch", force=True))
            self.assertEqual(
                mo.return_value.open.call_args[0][0].full_url,
                "https://codeload.github.com/kvcache-ai/Mooncake/zip/refs/heads/main")

            # force=True 下载失败：旧 dest 原样保留
            old = dest.read_bytes()
            with mock.patch.object(brs, "_opener") as mo, \
                    mock.patch.object(brs.time, "sleep"):
                mo.return_value.open.side_effect = urllib.error.URLError("net down")
                ok = brs.download_zip("kvcache-ai/Mooncake", "v0.3.9", dest,
                                      force=True, max_retries=1)
            self.assertFalse(ok)
            self.assertEqual(dest.read_bytes(), old)
            self.assertFalse(dest.with_name(dest.name + ".part").exists())


if __name__ == "__main__":
    unittest.main()
