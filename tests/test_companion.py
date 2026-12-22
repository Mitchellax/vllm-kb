"""组件配套矩阵与组件查询解析测试。"""
import json
import tempfile
import unittest
from pathlib import Path

from vllm_kb.companion import CompanionMatrix, parse_component_query

MATRIX = {
    "rows": [
        {
            "vllm-ascend": "0.18.0",
            "vllm": "0.12.1",
            "cann": "8.1.RC2",
            "pytorch": "2.6.0",
            "pytorch-ascend": "2.6.0.post1",
            "npu-driver": "",
            "notes": "",
        },
        {
            "vllm-ascend": "0.17.0",
            "vllm": "0.11.3",
            "cann": "8.0.RC3",
            "pytorch": "2.5.1",
            "pytorch-ascend": "2.5.1.post1",
            "npu-driver": "",
            "notes": "",
        },
        {
            "vllm-ascend": "0.16.0",
            "vllm": "0.10.1",
            "cann": "8.0.RC2",
            "pytorch": "2.5.1",
            "pytorch-ascend": "2.5.1.post1",
            "npu-driver": "",
            "notes": "",
        },
    ]
}


def make_matrix(tmp: Path) -> CompanionMatrix:
    p = tmp / "matrix.json"
    p.write_text(json.dumps(MATRIX), encoding="utf-8")
    return CompanionMatrix.load(p)


class TestParseComponentQuery(unittest.TestCase):
    def test_parse_component_prefix(self):
        comp, ver, rest = parse_component_query("vllm-ascend:0.18.0 GLM5.1 PD分离P节点挂死")
        self.assertEqual(comp, "vllm-ascend")
        self.assertEqual(ver, "0.18.0")
        self.assertEqual(rest, "GLM5.1 PD分离P节点挂死")

    def test_parse_plain_query(self):
        comp, ver, rest = parse_component_query("CUDA illegal memory access")
        self.assertIsNone(comp)
        self.assertIsNone(ver)
        self.assertEqual(rest, "CUDA illegal memory access")

    def test_parse_vllm_component(self):
        comp, ver, rest = parse_component_query("vllm:0.26.0 openai server 500")
        self.assertEqual(comp, "vllm")
        self.assertEqual(ver, "0.26.0")

    def test_parse_model_image_as_version(self):
        """模型专属镜像名也可作为版本（0day 适配镜像的查询）。"""
        comp, ver, rest = parse_component_query("vllm-ascend:glm5 GLM5 长稳压测挂死")
        self.assertEqual(comp, "vllm-ascend")
        self.assertEqual(ver, "glm5")
        self.assertEqual(rest, "GLM5 长稳压测挂死")

    def test_parse_plain_query_with_colon_unaffected(self):
        """普通查询里含冒号（如错误码）不应误解析为组件查询。"""
        comp, ver, rest = parse_component_query("PD分离: 挂死 如何处理")
        self.assertIsNone(comp)
        self.assertIsNone(ver)


class TestCompanionMatrix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.matrix = make_matrix(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_get_exact(self):
        rows = self.matrix.get("vllm-ascend", "0.18.0")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].vllm, "0.12.1")

    def test_get_v_prefix_tolerant(self):
        self.assertEqual(len(self.matrix.get("vllm-ascend", "v0.18.0")), 1)

    def test_nearest(self):
        rows = self.matrix.nearest("vllm-ascend", "0.17.5", k=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].vllm_ascend, "0.17.0")  # 距离最近

    def test_expand_reverse(self):
        out = self.matrix.expand("vllm-ascend", "0.18.0")
        self.assertEqual(out.get("vllm"), ["0.12.1"])
        self.assertEqual(out.get("cann"), ["8.1.RC2"])
        self.assertEqual(out.get("pytorch"), ["2.6.0"])
        self.assertNotIn("vllm-ascend", out)  # 自身不出现在配套里

    def test_expand_nearest_when_no_exact(self):
        out = self.matrix.expand("vllm-ascend", "0.17.5")
        self.assertIn("vllm", out)
        self.assertIn("0.11.3", out["vllm"])  # 最近版本 0.17.0 的配套

    def test_expand_by_other_component(self):
        """反向：从 vllm 版本出发也能查到（多组件多版本存储支持）。"""
        out = self.matrix.expand("vllm", "0.12.1")
        self.assertEqual(out.get("vllm-ascend"), ["0.18.0"])

    def test_missing_file_returns_none(self):
        self.assertIsNone(CompanionMatrix.load(Path("no/such/file.json")))
        self.assertIsNone(CompanionMatrix.load(""))


class TestCommitTraceFields(unittest.TestCase):
    """commit 溯源字段（image_created / vllm_commit / fork 字段）随 /matrix 暴露给 agent。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, rows, generated_at="2026-09-09T00:00:00+00:00"):
        p = self.dir / "m.json"
        p.write_text(json.dumps({"generated_at": generated_at, "rows": rows}), encoding="utf-8")
        return CompanionMatrix.load(p)

    def test_official_row_commit_fields_survive(self):
        m = self._write([{
            "vllm-ascend": "kimi-k3", "vllm": "0.23.0", "cann": "9.0.1",
            "pytorch": "2.10.0", "pytorch-ascend": "2.10.0.post4", "npu-driver": "",
            "image_created": "2026-07-27T15:39:42Z",
            "vllm_commit": "0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665",
            "vllm_commit_date": "2026-06-15T03:35:17Z",
            "notes": "", "source": "自动",
        }])
        row = m.rows[0]
        self.assertEqual(row.image_created, "2026-07-27T15:39:42Z")
        self.assertEqual(row.vllm_commit[:12], "0fc695fc6d1d")
        self.assertEqual(row.vllm_commit_date, "2026-06-15T03:35:17Z")
        dump = row.model_dump(by_alias=True)   # /matrix 端点用的就是它
        for k in ("image_created", "vllm_commit", "vllm_commit_date"):
            self.assertIn(k, dump)
            self.assertTrue(dump[k])

    def test_fork_row_fields_survive(self):
        m = self._write([{
            "vllm-ascend": "glm5.2", "vllm": "0.23.0", "cann": "9.0.0",
            "pytorch": "", "pytorch-ascend": "", "npu-driver": "",
            "vllm_repo": "ZYang6263/vllm", "vllm_ref": "glm52", "vllm_base": "0.23.0",
            "vllm_sha": "1" * 40, "image_digest": "sha256:" + "a" * 64,
            "image_created": "2026-07-27T15:39:42Z",
            "vllm_commit_date": "2026-07-20T01:02:03Z",
            "notes": "", "source": "自动",
        }])
        row = m.rows[0]
        self.assertEqual(row.vllm_repo, "ZYang6263/vllm")
        self.assertEqual(row.vllm_sha, "1" * 40)
        self.assertEqual(row.image_digest, "sha256:" + "a" * 64)
        self.assertEqual(row.vllm_commit_date, "2026-07-20T01:02:03Z")

    def test_generated_at_exposed(self):
        m = self._write([{"vllm-ascend": "0.18.0", "vllm": "0.12.1", "cann": "8.1.RC2",
                          "pytorch": "2.6.0", "pytorch-ascend": "2.6.0.post1"}],
                        generated_at="2026-09-09T12:34:56+00:00")
        self.assertEqual(m.generated_at, "2026-09-09T12:34:56+00:00")

    def test_old_matrix_without_new_fields_ok(self):
        m = self._write([{"vllm-ascend": "0.18.0", "vllm": "0.12.1", "cann": "8.1.RC2",
                          "pytorch": "2.6.0", "pytorch-ascend": "2.6.0.post1"}])
        row = m.rows[0]
        self.assertEqual(row.image_created, "")
        self.assertEqual(row.vllm_commit, "")
        self.assertEqual(row.vllm_commit_date, "")


BUILD_INFO_MATRIX = {
    "rows": [
        {
            "vllm-ascend": "v0.35.0rc1",
            "vllm": "0.35.0",
            "cann": "9.3.0.P253",
            "pytorch": "2.13.0",
            "pytorch-ascend": "2.13.0.post1",
            "npu-driver": "",
            "notes": "",
            "source": "自动(build-info)",
            "evidence": ["build-info"],
            "platform": "a2",
            "tag": "v0.35.0rc1",
            "components": {
                "cann": {"version": "9.3.0.P253", "raw_version": "9.3.0.P253",
                         "commit_sha": ""},
                "vllm": {"version": "0.35.0", "raw_version": "0.35.0+empty",
                         "commit_sha": "a" * 40},
                "vllm_ascend": {"version": "0.35.0rc1", "raw_version": "0.35.0rc1",
                                "commit_sha": ""},
                "torch": {"version": "2.13.0", "raw_version": "2.13.0+cpu",
                          "commit_sha": ""},
                "torch_npu": {"version": "2.13.0.post1",
                              "raw_version": "2.13.0.post1+dev20261216",
                              "commit_sha": ""},
                "mooncake": {"version": "0.3.14.post1",
                             "raw_version": "0.3.14.post1", "commit_sha": ""},
                "memfabric": {"version": "1.3.1", "raw_version": "1.3.1",
                              "commit_sha": ""},
                "flash_linear_attention_npu": {
                    "version": "26.11.0.dev1", "raw_version": "26.11.0.dev1",
                    "commit_sha": ""},
            },
            "platforms": {
                "a2": {"tag": "v0.35.0rc1", "dockerfile": "Dockerfile",
                       "image_created": "2026-07-27T15:39:42Z", "components": {}},
                "a3": {"tag": "v0.35.0rc1-a3", "dockerfile": "Dockerfile.a3",
                       "image_created": "2026-07-27T15:40:42Z", "components": {},
                       "missing": ["flash_attn_npu"]},
                "a5": {"tag": "v0.35.0rc1-a5", "dockerfile": "Dockerfile.a5",
                       "image_created": "2026-07-27T15:41:42Z",
                       "components": {"deep_gemm_ascend": {"version": "1.2.3"}}},
            },
        },
        {
            "vllm-ascend": "v0.18.0",
            "vllm": "0.18.0",
            "cann": "8.5.1",
            "pytorch": "2.6.0",
            "pytorch-ascend": "2.6.0.post1",
            "npu-driver": "",
            "notes": "",
            "source": "自动(cann=镜像env+vllm=release说明)",
            "evidence": ["image history", "env", "release"],
            "platform": "a2",
            "tag": "v0.18.0",
            "components": {
                "mooncake": {"version": "v0.3.9", "raw_version": "v0.3.9",
                             "commit_sha": ""},
            },
            "install_method": "source",
            "source_url": "https://github.com/kvcache-ai/Mooncake",
        },
    ]
}


class TestBuildInfoComponents(unittest.TestCase):
    """build-info 通用 components：反查、expand、平台差异、旧 JSON 兼容。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        p = Path(self.tmp.name) / "matrix.json"
        p.write_text(json.dumps(BUILD_INFO_MATRIX), encoding="utf-8")
        self.matrix = CompanionMatrix.load(p)

    def tearDown(self):
        self.tmp.cleanup()

    def test_components_loaded_and_exposed(self):
        row = self.matrix.get("vllm-ascend", "v0.35.0rc1")[0]
        self.assertEqual(row.platform, "a2")
        self.assertEqual(row.tag, "v0.35.0rc1")
        self.assertEqual(row.evidence, ["build-info"])
        self.assertEqual(row.components["mooncake"]["version"], "0.3.14.post1")
        self.assertEqual(row.platforms["a5"]["tag"], "v0.35.0rc1-a5")
        self.assertIn("deep_gemm_ascend", row.platforms["a5"]["components"])
        dump = row.model_dump(by_alias=True)
        for key in ("components", "platform", "tag", "platforms", "evidence",
                    "install_method", "source_url"):
            self.assertIn(key, dump)

    def test_generic_component_reverse_lookup(self):
        self.assertEqual(len(self.matrix.get("mooncake", "0.3.14.post1")), 1)
        self.assertEqual(len(self.matrix.get("memfabric", "1.3.1")), 1)
        self.assertEqual(len(self.matrix.get("torch_npu", "2.13.0.post1")), 1)
        self.assertEqual(len(self.matrix.get("vllm_ascend", "0.35.0rc1")), 1)
        self.assertEqual(len(self.matrix.get("torch", "2.13.0")), 1)
        # v 前缀 / +local 宽松反查
        self.assertEqual(len(self.matrix.lookup("mooncake", "v0.3.14.post1")), 1)
        self.assertEqual(len(self.matrix.lookup("vllm", "0.35.0+empty")), 1)
        self.assertEqual(len(self.matrix.lookup("cann", "9.3.0.P253")), 1)
        self.assertEqual(self.matrix.lookup("mooncake", "9.9.9"), [])

    def test_platform_specific_component_lookup(self):
        """平台专属组件（只出现在 platforms.a5）也能反查到行。"""
        self.assertEqual(len(self.matrix.get("deep_gemm_ascend", "1.2.3")), 1)
        self.assertEqual(len(self.matrix.lookup("deep_gemm_ascend", "1.2.3")), 1)
        out = self.matrix.expand("deep_gemm_ascend", "1.2.3")
        self.assertEqual(out.get("mooncake"), ["0.3.14.post1"])
        self.assertEqual(out.get("vllm-ascend"), ["v0.35.0rc1"])

    def test_expand_aggregate_components_and_excludes_self_aliases(self):
        out = self.matrix.expand("vllm-ascend", "v0.35.0rc1")
        self.assertEqual(out.get("mooncake"), ["0.3.14.post1"])
        self.assertEqual(out.get("memfabric"), ["1.3.1"])
        self.assertEqual(out.get("torch_npu"), ["2.13.0.post1"])
        self.assertEqual(out.get("torch"), ["2.13.0"])
        self.assertNotIn("vllm-ascend", out)
        self.assertNotIn("vllm_ascend", out)          # 同组件别名不作为配套
        self.assertNotIn("deep_gemm_ascend", out)     # 平台专属项不混入聚合 expand
        # 用规范组件名查询也成立
        out2 = self.matrix.expand("vllm_ascend", "0.35.0rc1")
        self.assertEqual(out2.get("mooncake"), ["0.3.14.post1"])
        self.assertNotIn("vllm_ascend", out2)
        self.assertNotIn("vllm-ascend", out2)

    def test_expand_by_generic_component(self):
        out = self.matrix.expand("mooncake", "0.3.14.post1")
        self.assertEqual(out.get("vllm-ascend"), ["v0.35.0rc1"])
        self.assertEqual(out.get("cann"), ["9.3.0.P253"])
        out2 = self.matrix.expand("mooncake", "v0.3.9")   # 旧镜像源码构建 mooncake
        self.assertEqual(out2.get("vllm-ascend"), ["v0.18.0"])

    def test_expand_unknown_component_returns_empty(self):
        self.assertEqual(self.matrix.expand("nonexistent", "1.0"), {})
        self.assertEqual(self.matrix.get("nonexistent", "1.0"), [])
        self.assertEqual(self.matrix.nearest("nonexistent", "1.0"), [])
        self.assertEqual(self.matrix.lookup("nonexistent", "1.0"), [])

    def test_nearest_generic_components(self):
        rows = self.matrix.nearest("mooncake", "0.3.13", k=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].vllm_ascend, "v0.35.0rc1")
        self.assertEqual(len(self.matrix.nearest("torch_npu", "2.13.0", k=2)), 2)
        self.assertEqual(len(self.matrix.nearest("deep_gemm_ascend", "1.0.0")), 1)

    def test_old_row_generic_alias_lookup(self):
        """旧 JSON（无 components）仍可用规范组件名反查旧固定列。"""
        self.assertEqual(len(self.matrix.get("torch_npu", "2.6.0.post1")), 1)
        self.assertEqual(len(self.matrix.get("vllm_ascend", "0.18.0")), 1)
        self.assertEqual(len(self.matrix.get("torch", "2.6.0")), 1)
        self.assertEqual(len(self.matrix.lookup("pytorch-ascend", "2.6.0.post1")), 1)
        # 旧组件名行为不变
        self.assertEqual(self.matrix.expand("vllm", "0.18.0")["vllm-ascend"],
                         ["v0.18.0"])

    def test_resolve_generic_component(self):
        self.assertEqual(self.matrix.resolve("mooncake", "0.3.14.post1"),
                         {"mooncake": ["0.3.14.post1"]})
        near = self.matrix.resolve("mooncake", "0.3.13")
        self.assertIn("0.3.14.post1", near["mooncake"])


class TestCompanionOldJsonCompat(unittest.TestCase):
    """旧矩阵（无 build-info 新字段）加载/查询兼容。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        p = Path(self.tmp.name) / "old.json"
        p.write_text(json.dumps(MATRIX), encoding="utf-8")
        self.matrix = CompanionMatrix.load(p)

    def tearDown(self):
        self.tmp.cleanup()

    def test_new_fields_default_empty(self):
        row = self.matrix.rows[0]
        self.assertEqual(row.components, {})
        self.assertEqual(row.platform, "")
        self.assertEqual(row.tag, "")
        self.assertEqual(row.platforms, {})
        self.assertEqual(row.evidence, [])
        self.assertEqual(row.install_method, "")
        self.assertEqual(row.source_url, "")

    def test_old_queries_unchanged(self):
        self.assertEqual(len(self.matrix.get("vllm-ascend", "0.18.0")), 1)
        self.assertEqual(len(self.matrix.get("vllm-ascend", "v0.18.0")), 1)
        self.assertEqual(self.matrix.nearest("vllm-ascend", "0.17.5", k=2)[0].vllm_ascend,
                         "0.17.0")
        out = self.matrix.expand("vllm-ascend", "0.18.0")
        self.assertEqual(out.get("vllm"), ["0.12.1"])
        self.assertEqual(out.get("cann"), ["8.1.RC2"])
        self.assertNotIn("vllm-ascend", out)
        self.assertNotIn("vllm_ascend", out)
        self.assertEqual(self.matrix.expand("pytorch-ascend", "2.6.0.post1")
                         .get("vllm-ascend"), ["0.18.0"])


class TestWarnGapsComponents(unittest.TestCase):
    """_warn_gaps 兼容 components：缺 cann 等仍告警；旧固定列为空但 components 有值不算缺。"""

    def setUp(self):
        import vllm_kb.companion as companion_mod

        self.mod = companion_mod
        self.mod._GAP_WARNED["done"] = False
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.mod._GAP_WARNED["done"] = False
        self.tmp.cleanup()

    def _load(self, rows):
        p = Path(self.tmp.name) / "m.json"
        p.write_text(json.dumps({"rows": rows}), encoding="utf-8")
        return CompanionMatrix.load(p)

    def test_components_only_row_not_gap(self):
        import contextlib
        import io

        rows = [{
            "vllm-ascend": "v0.35.0rc1", "platform": "a2", "tag": "v0.35.0rc1",
            "components": {
                "vllm": {"version": "0.35.0"}, "cann": {"version": "9.3.0.P253"},
                "torch": {"version": "2.13.0"},
                "torch_npu": {"version": "2.13.0.post1"},
            },
        }]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self._load(rows)
        self.assertNotIn("不完整", buf.getvalue())

    def test_missing_cann_in_components_still_warns(self):
        import contextlib
        import io

        rows = [{
            "vllm-ascend": "v0.35.0rc1", "platform": "a2", "tag": "v0.35.0rc1",
            "components": {
                "vllm": {"version": "0.35.0"},
                "torch": {"version": "2.13.0"},
                "torch_npu": {"version": "2.13.0.post1"},
            },
        }]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self._load(rows)
        out = buf.getvalue()
        self.assertIn("不完整", out)
        self.assertIn("cann", out)


if __name__ == "__main__":
    unittest.main()
