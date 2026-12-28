"""build_companion_matrix.py 纯逻辑测试（不触网）：去重、env/buildkit 提取、release 提取、
合并、缺口报告、fork 层扫描（内存构造 tar.gz，不触网）。"""
import json
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_companion_matrix as bm  # noqa: E402


class TestQuayBudget(unittest.TestCase):
    """quay 请求预算（实测看护，不触网）。

    config blob 由 quay 302 到 `cdn0N.quay.io`；实测同一 URL 在抖动链路上有 0.6s 成功、
    也有 90s 读超时（连续 3 次全废）。预算过小会把**本来能拿到**的 env/history 证据
    误判为缺失，直接让该行的 vllm 配套版本 / fork 信息变空——所以这里钉住下限。
    """

    def test_image_config_budget(self):
        sig = inspect.signature(bm.fetch_image_config)
        self.assertGreaterEqual(sig.parameters["timeout"].default, 60)
        self.assertGreaterEqual(sig.parameters["max_retries"].default, 4)

    def test_fork_sha_budget(self):
        sig = inspect.signature(bm.extract_fork_sha)
        self.assertGreaterEqual(sig.parameters["timeout"].default, 60)
        self.assertGreaterEqual(sig.parameters["max_retries"].default, 4)

    def test_fork_layer_scan_gets_big_blob_budget(self):
        """75MB clone 层要长超时：extract_fork_sha 会以 max(timeout, 300) 调它。"""
        sig = inspect.signature(bm._scan_layer_for_git_sha)
        self.assertGreaterEqual(sig.parameters["timeout"].default, 300)

    def test_config_failure_returns_empty_not_raise(self):
        """单个 tag 拿不到 config 必须降级为空（其余 tag 继续），不能中断整步。"""

        class FakeSession:
            def get(self, *a, **k):
                raise RuntimeError("boom")

        with mock.patch("vllm_kb.net.get_session", return_value=FakeSession()):
            with mock.patch("time.sleep"):
                out = bm.fetch_image_config({"name": "x", "manifest_digest": "sha256:0"},
                                            "tok", timeout=1, max_retries=0)
        self.assertEqual(out, {"env": [], "history": [], "layers": []})

    def test_quay_token_has_retry_budget(self):
        """`/v2/auth` 是矩阵入口，必须有重试预算（现场实测被代理掐 TLS 整步失败）。

        日志：`[maintain] ❌ 配套矩阵 退出码 1` + `SSLEOFError(8, 'EOF occurred in violation
        of protocol')`，发生在 `get_quay_token`；一次整跑约 85 分钟，不该在第一步判死。"""
        sig = inspect.signature(bm.get_quay_token)
        self.assertGreaterEqual(sig.parameters["max_retries"].default, 3)
        self.assertGreaterEqual(sig.parameters["timeout"].default, 30)

    def test_quay_token_retries_then_succeeds(self):
        """前两次失败、第三次成功 → 返回 token（不抛）。"""
        import requests

        calls = {"n": 0}

        class FakeResp:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"token": "tok3"}

        class FakeSession:
            def get(self, *a, **k):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise requests.exceptions.SSLError("EOF occurred in violation of protocol")
                return FakeResp()

        with mock.patch("vllm_kb.net.get_session", return_value=FakeSession()):
            with mock.patch("time.sleep"):
                self.assertEqual(bm.get_quay_token(max_retries=3), "tok3")
        self.assertEqual(calls["n"], 3)

    def test_quay_token_exhausted_raises_with_cause(self):
        """用尽预算后要抛出来（并由 maintain 侧降级），且带上最后一次的真实原因。"""
        import requests

        class FakeSession:
            def get(self, *a, **k):
                raise requests.exceptions.SSLError("SSLEOFError(8, 'EOF ...')")

        with mock.patch("vllm_kb.net.get_session", return_value=FakeSession()):
            with mock.patch("time.sleep"):
                with self.assertRaises(RuntimeError) as cm:
                    bm.get_quay_token(max_retries=2)
        self.assertIn("SSLError", str(cm.exception))
        self.assertIn("SSLEOFError", str(cm.exception))


class TestGithubTokenSources(unittest.TestCase):
    """token 来源：data/secrets.local.json → config.json → 环境变量（用户实测踩到的缺口）。

    症状：审核工作台已把 GITHUB_TOKEN 写进 data/secrets.local.json，deploy 里配套矩阵仍打印
    "未配置 GITHUB_TOKEN：跳过 N 个 tag 的 commit 解析"。原因：本脚本**刻意不依赖 AppConfig**
    （只读 config.json 的少数字段），而 secrets→环境变量 的注入只发生在 AppConfig.load() 里，
    于是文件里的 token 谁也看不到。这里钉住"矩阵自己会加载 secrets"。
    """

    def setUp(self):
        import tempfile
        from pathlib import Path as _P

        self.tmp = tempfile.TemporaryDirectory()
        self.root = _P(self.tmp.name)
        (self.root / "data").mkdir()
        self._cwd = os.getcwd()
        os.chdir(self.root)
        self._saved = {k: os.environ.get(k) for k in ("GITHUB_TOKEN", "MY_GH_TOKEN")}
        for k in self._saved:
            os.environ.pop(k, None)
        bm._SECRETS_LOADED = False          # 每用例重置一次性加载标志

    def tearDown(self):
        os.chdir(self._cwd)
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        bm._SECRETS_LOADED = False
        self.tmp.cleanup()

    def _write(self, config_sources, secrets=None):
        import json as _j

        (self.root / "config.json").write_text(
            _j.dumps({"sources": config_sources}), encoding="utf-8")
        if secrets is not None:
            (self.root / "data" / "secrets.local.json").write_text(
                _j.dumps(secrets), encoding="utf-8")

    def test_reads_token_from_secrets_file(self):
        self._write([{"type": "github", "token": "", "token_env": "GITHUB_TOKEN"}],
                    {"GITHUB_TOKEN": "ghp_from_file"})
        self.assertEqual(bm._github_token(), "ghp_from_file")
        self.assertEqual(os.environ.get("GITHUB_TOKEN"), "ghp_from_file",
                         "secrets 注入后环境变量也应可见（供其他子流程复用）")

    def test_config_token_wins_over_secrets(self):
        self._write([{"type": "github", "token": "ghp_from_config",
                      "token_env": "GITHUB_TOKEN"}],
                    {"GITHUB_TOKEN": "ghp_from_file"})
        self.assertEqual(bm._github_token(), "ghp_from_config")

    def test_existing_env_is_not_overwritten(self):
        os.environ["GITHUB_TOKEN"] = "ghp_from_env"
        self._write([{"type": "github", "token": "", "token_env": "GITHUB_TOKEN"}],
                    {"GITHUB_TOKEN": "ghp_from_file"})
        self.assertEqual(bm._github_token(), "ghp_from_env")

    def test_custom_token_env_name_needs_real_env(self):
        """自定义 token_env 名（非三个规范 key）→ secrets 文件不注入，必须由真实环境变量提供。

        data/secrets.local.json 只认 SECRET_KEYS = EMBEDDING_API_KEY / OCR_API_KEY / GITHUB_TOKEN；
        config.json 里把 token_env 写成别的名字时，只能靠外部环境变量（如 CI 注入）。
        """
        self._write([{"type": "github", "token": "", "token_env": "MY_GH_TOKEN"}],
                    {"MY_GH_TOKEN": "ghp_should_be_ignored"})
        self.assertEqual(bm._github_token(), "")
        os.environ["MY_GH_TOKEN"] = "ghp_from_env"
        self.assertEqual(bm._github_token(), "ghp_from_env")

    def test_no_token_returns_empty(self):
        self._write([{"type": "github", "token": "", "token_env": "GITHUB_TOKEN"}])
        self.assertEqual(bm._github_token(), "")

    def test_broken_secrets_file_does_not_raise(self):
        self._write([{"type": "github", "token": "", "token_env": "GITHUB_TOKEN"}])
        (self.root / "data" / "secrets.local.json").write_text("{ not json", encoding="utf-8")
        self.assertEqual(bm._github_token(), "")


class _Resp:
    """最小响应替身（status_code/json/raise_for_status）。"""

    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class TestQuayTokenRefresh(unittest.TestCase):
    """令牌过期自愈：quay 的 pull token 实测 exp-iat=3600s，而整次矩阵实测跑 5149s，
    必然跨过有效期——之后所有 blob 请求 401。若把 401 当成"这个 tag 没有 config"，
    那些行的配套版本就只能靠启发式猜（实测后半段约 20 个 tag 全被这样误判）。"""

    def _md(self) -> dict:
        return {"config": {"digest": "sha256:cfg"}, "layers": []}

    def test_fetch_image_config_refreshes_token_on_401(self):
        md = self._md()

        class S:
            def __init__(self):
                self.auth: list = []
                self.blobs = 0

            def get(self, url, headers=None, **kw):
                if "/blobs/" in url:
                    self.blobs += 1
                    self.auth.append((headers or {}).get("Authorization"))
                    if self.blobs == 1:
                        return _Resp(401)
                    return _Resp(200, {"config": {"Env": ["VLLM_VERSION=0.23.0"]},
                                       "history": [{"created_by": "ARG VLLM_TAG=0.23.0"}]})
                return _Resp(200, {"manifest_data": json.dumps(md)})

        s = S()
        with mock.patch("build_companion_matrix.get_quay_token", return_value="newtok") as tok:
            with mock.patch("vllm_kb.net.get_session", return_value=s):
                out = bm.fetch_image_config({"name": "v0.23.0", "manifest_digest": "sha256:m"},
                                            "oldtok", timeout=1, max_retries=1)
        tok.assert_called_once()
        self.assertEqual(s.auth, ["Bearer oldtok", "Bearer newtok"])
        self.assertIn("VLLM_VERSION=0.23.0", out["env"])

    def test_fetch_image_config_401_is_not_a_failed_attempt(self):
        """401 在本次尝试内换令牌后直接继续，不该消耗重试预算。"""
        md = self._md()

        class S:
            def __init__(self):
                self.blobs = 0

            def get(self, url, headers=None, **kw):
                if "/blobs/" in url:
                    self.blobs += 1
                    if self.blobs == 1:
                        return _Resp(401)
                    return _Resp(200, {"config": {"Env": ["VLLM_VERSION=0.27.1"]}, "history": []})
                return _Resp(200, {"manifest_data": json.dumps(md)})

        s = S()
        with mock.patch("build_companion_matrix.get_quay_token", return_value="newtok"):
            with mock.patch("vllm_kb.net.get_session", return_value=s):
                out = bm.fetch_image_config({"name": "x", "manifest_digest": "sha256:m"},
                                            "oldtok", timeout=1, max_retries=0)
        self.assertEqual(s.blobs, 2)
        self.assertIn("VLLM_VERSION=0.27.1", out["env"])

    def test_layer_scan_refreshes_token_on_401(self):
        class S:
            def __init__(self):
                self.auth: list = []

            def get(self, url, headers=None, **kw):
                self.auth.append((headers or {}).get("Authorization"))
                return _Resp(401)

        s = S()
        with mock.patch("build_companion_matrix.get_quay_token", return_value="newtok"):
            with self.assertRaises(RuntimeError):
                bm._scan_layer_for_git_sha(s, "https://quay.io/v2", "sha256:layer", "oldtok",
                                           timeout=1)
        self.assertEqual(s.auth, ["Bearer oldtok", "Bearer newtok"])


class TestStripSuffix(unittest.TestCase):
    def test_platform_suffixes(self):
        cases = {
            "v0.18.0": "v0.18.0",
            "v0.18.0-a3": "v0.18.0",
            "v0.18.0-a3-openeuler": "v0.18.0",
            "v0.18.0-310p-openeuler": "v0.18.0",
            "v0.13.0rc2-a3-openeuler": "v0.13.0rc2",
            "v0.7.3.post1-openeuler": "v0.7.3.post1",
            "glm5.2-a3-openeuler": "glm5.2",
            "kimi-k3-a3": "kimi-k3",
            "DeepSeekV4-flash-0731-a3-openeuler": "DeepSeekV4-flash-0731",
            "bailing-flash-arm-a3-openeuler": "bailing-flash-arm",
        }
        for tag, expected in cases.items():
            self.assertEqual(bm.strip_platform_suffix(tag), expected, tag)


class TestExtractFromEnv(unittest.TestCase):
    def test_cann_python_and_soc_dropped(self):
        """SOC 维度已移除（2026-10 业务维护反馈）：镜像只与机器型号（A2/A3/A5）相关，
        SOC_VERSION env 只在部分镜像出现——单点值写进矩阵误导。"""
        env = [
            "ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.1",
            "PATH=/usr/local/Ascend/cann-8.5.1/bin:/usr/local/python3.11.14/bin:/usr/bin",
            "SOC_VERSION=ascend910b1",
        ]
        out = bm.extract_from_env(env)
        self.assertEqual(out["cann"], "8.5.1")
        self.assertNotIn("soc", out)
        self.assertEqual(out["python"], "3.11.14")
        self.assertEqual(out["vllm_tag"], "")

    def test_empty_env(self):
        out = bm.extract_from_env([])
        self.assertEqual(out, {"cann": "", "python": "", "vllm_tag": ""})

    def test_vllm_tag_extraction(self):
        # 带 v 前缀的 VLLM_TAG（镜像构建锁定的 vllm 配套版本）
        out = bm.extract_from_env(["VLLM_TAG=v0.26.0", "ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.1"])
        self.assertEqual(out["vllm_tag"], "0.26.0")
        self.assertEqual(out["cann"], "8.5.1")
        # 无 v 前缀
        out2 = bm.extract_from_env(["VLLM_TAG=0.23.0"])
        self.assertEqual(out2["vllm_tag"], "0.23.0")

    def test_vllm_tag_priority_over_release(self):
        """VLLM_TAG（镜像 env）优先于 release 说明作为 vllm 配套版本。"""
        groups = {"deepseekv4-flash-0731": [{"name": "deepseekv4-flash-0731", "manifest_digest": "d"}]}
        releases = {"deepseekv4-flash-0731": "aligns with upstream vLLM v0.22.1"}
        from unittest import mock

        with mock.patch("build_companion_matrix.fetch_image_config",
                        return_value={"env": ["VLLM_TAG=v0.26.0"], "history": []}):
            rows = bm.build_rows(groups, releases, "T")
        self.assertEqual(rows[0]["vllm"], "0.26.0")
        self.assertIn("VLLM_TAG", rows[0]["source"])
        # 无 VLLM_TAG 时回退 release 说明
        with mock.patch("build_companion_matrix.fetch_image_config",
                        return_value={"env": ["cann-8.5.1"], "history": []}):
            rows2 = bm.build_rows(groups, releases, "T")
        self.assertEqual(rows2[0]["vllm"], "0.22.1")

    def test_base_version_key(self):
        self.assertEqual(bm.base_version_key("v0.13.0rc1"), "0.13.0")
        self.assertEqual(bm.base_version_key("v0.13.0"), "0.13.0")
        self.assertEqual(bm.base_version_key("v0.13.0rc3"), "0.13.0")
        self.assertEqual(bm.base_version_key("glm5"), "")
        self.assertEqual(bm.base_version_key("deepseekv4-flash-0731"), "")

    def test_cann_fallback_same_base_series(self):
        """Env 无 cann 的版本（如 v0.13.0rc1）按基础版本号回退同系列其他形态。"""
        from unittest import mock

        groups = {
            "v0.13.0rc1": [{"name": "v0.13.0rc1", "manifest_digest": "d1"}],
            "v0.13.0": [{"name": "v0.13.0", "manifest_digest": "d2"}],
            "v0.13.0rc2": [{"name": "v0.13.0rc2", "manifest_digest": "d3"}],
        }
        envs = {
            "v0.13.0rc1": ["SOC_VERSION=ascend910b1"],  # 无 cann
            "v0.13.0": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.0"],
            "v0.13.0rc2": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.0"],
        }

        def fake_env(tag_info, token, **kw):
            return envs[tag_info["name"]]

        # build_rows 内部对版本型组调 fetch_pta_from_requirements——mock 掉防真网络
        empty_req = {"torch": "", "torch_npu": "", "src": ""}
        with mock.patch("build_companion_matrix.fetch_image_config",
                        side_effect=lambda t, tk, **kw: {"env": envs[t["name"]], "history": []}), \
                mock.patch("build_companion_matrix.fetch_pta_from_requirements",
                           return_value=empty_req):
            rows = bm.build_rows(groups, {}, "T")
        by_key = {r["vllm-ascend"]: r for r in rows}
        # rc1 从同系列回退得到 cann
        self.assertEqual(by_key["v0.13.0rc1"]["cann"], "8.5.0")
        self.assertIn("同系列回退(0.13.0)", by_key["v0.13.0rc1"]["source"])
        # 有 Env 的版本仍用自己镜像的 cann
        self.assertEqual(by_key["v0.13.0"]["cann"], "8.5.0")
        self.assertIn("镜像env", by_key["v0.13.0"]["source"])
        self.assertEqual(by_key["v0.13.0rc2"]["cann"], "8.5.0")

    def test_cann_missing_all_kept_empty_for_manual(self):
        """cann 同系列也未找到：存空 + source 标注缺失，交人工看护。"""
        from unittest import mock

        groups = {
            "glm5": [{"name": "glm5", "manifest_digest": "d1"}],
            "v0.20.0": [{"name": "v0.20.0", "manifest_digest": "d2"}],
        }

        def fake_env(tag_info, token, **kw):
            return ["SOC_VERSION=ascend910b1"]  # 全部无 cann

        empty_req = {"torch": "", "torch_npu": "", "src": ""}
        with mock.patch("build_companion_matrix.fetch_image_config",
                        side_effect=lambda t, tk, **kw: {"env": ["SOC_VERSION=ascend910b1"], "history": []}), \
                mock.patch("build_companion_matrix.fetch_pta_from_requirements",
                           return_value=empty_req):
            rows = bm.build_rows(groups, {}, "T")
        for r in rows:
            self.assertEqual(r["cann"], "")
            self.assertIn("cann=缺失(待人工)", r["source"])

    def test_validate_version_fields(self):
        valid = [
            {"vllm-ascend": "v0.26.0", "vllm": "0.26.0", "cann": "8.5.1",
             "pytorch": "2.6.0", "pytorch-ascend": "2.6.0.post1", "npu-driver": "25.1.0"},
        ]
        bad = [
            {"vllm-ascend": "v0.26.0", "vllm": "0.26.0", "cann": "cann-8.5.1-恶意",  # 非法
             "pytorch": "latest", "pytorch-ascend": "", "npu-driver": ""},
        ]
        self.assertEqual(bm.validate_version_fields([dict(x) for x in valid]), 0)
        n = bm.validate_version_fields(bad)
        self.assertGreaterEqual(n, 2)
        self.assertEqual(bad[0]["cann"], "")   # 非法置空
        self.assertEqual(bad[0]["pytorch"], "")
        self.assertEqual(bad[0]["vllm"], "0.26.0")  # 合法保留
        # rc 后缀合法
        self.assertTrue(bm._VERSION_VALID_RE.match("0.13.0rc1"))
        self.assertTrue(bm._VERSION_VALID_RE.match("2.6.0.post1"))
        self.assertFalse(bm._VERSION_VALID_RE.match("latest"))
        self.assertFalse(bm._VERSION_VALID_RE.match("cann-8.5.1"))


class TestExtractBuildkitInfo(unittest.TestCase):
    """build history created_by 的 buildkit 参数提取（三形态，样本取自真实镜像）。"""

    # 官方版镜像（v0.23.0）：ARG 声明 + RUN 内联参数（buildkit 携带 ARG 值）
    OFFICIAL_HISTORY = [
        {"created_by": "ARG VLLM_REPO=https://github.com/vllm-project/vllm.git", "empty_layer": True},
        {"created_by": "ARG VLLM_TAG=v0.23.0", "empty_layer": True},
        {"created_by": "ARG VLLM_COMMIT=", "empty_layer": True},
        {"created_by": "RUN |5 PIP_INDEX_URL=https://pypi.org/simple VLLM_REPO=https://github.com/"
                       "vllm-project/vllm.git VLLM_TAG=v0.23.0 VLLM_COMMIT= /bin/bash -c "
                       "git clone --depth 1 --single-branch -b $VLLM_TAG $VLLM_REPO /vllm-workspace/vllm # buildkit",
         "empty_layer": False},
    ]
    # 0day fork 新式（hy4-a3）：ARG 声明 fork 仓 + 分支名 ref
    HY4_HISTORY = [
        {"created_by": "ARG VLLM_REPO=https://github.com/voidvelocity/vllm.git", "empty_layer": True},
        {"created_by": "ARG VLLM_TAG=dev_hy4", "empty_layer": True},
        {"created_by": "RUN |4 VLLM_REPO=https://github.com/voidvelocity/vllm.git VLLM_TAG=dev_hy4 "
                       "/bin/bash -c git clone --depth 1 --single-branch -b $VLLM_TAG $VLLM_REPO "
                       "/vllm-workspace/vllm # buildkit", "empty_layer": False},
    ]
    # 0day fork 旧式（glm5.2-a3）：clone 硬编码在 RUN 命令行（无 ARG）
    GLM52_HISTORY = [
        {"created_by": "RUN |2 PIP_INDEX_URL=https://pypi.org/simple /bin/bash -c apt-get update -y && "
                       "apt-get install -y git vim wget net-tools gcc g++ cmake # buildkit", "empty_layer": False},
        {"created_by": "RUN |2 PIP_INDEX_URL=https://pypi.org/simple /bin/bash -c git clone --depth 1 "
                       "--branch glm52 https://github.com/ZYang6263/vllm.git  /vllm-workspace/vllm # buildkit",
         "empty_layer": False},
    ]

    def test_official_repo_arg_form(self):
        out = bm.extract_buildkit_info(self.OFFICIAL_HISTORY)
        self.assertEqual(out["repo"], "vllm-project/vllm")
        self.assertEqual(out["ref"], "v0.23.0")
        self.assertEqual(out["commit"], "")      # ARG VLLM_COMMIT= 空值不误报
        self.assertFalse(out["is_fork"])

    def test_fork_arg_form(self):
        out = bm.extract_buildkit_info(self.HY4_HISTORY)
        self.assertEqual(out["repo"], "voidvelocity/vllm")
        self.assertEqual(out["ref"], "dev_hy4")
        self.assertTrue(out["is_fork"])

    def test_fork_hardcoded_clone_form(self):
        out = bm.extract_buildkit_info(self.GLM52_HISTORY)
        self.assertEqual(out["repo"], "ZYang6263/vllm")
        self.assertEqual(out["ref"], "glm52")
        self.assertTrue(out["is_fork"])

    def test_empty_history(self):
        self.assertEqual(bm.extract_buildkit_info([]),
                         {"repo": "", "ref": "", "commit": "", "is_fork": False})

    def test_repo_slug(self):
        self.assertEqual(bm._repo_slug("https://github.com/a/b.git"), "a/b")
        self.assertEqual(bm._repo_slug("https://github.com/a/b"), "a/b")
        self.assertEqual(bm._repo_slug("git@github.com:a/b.git"), "a/b")
        self.assertEqual(bm._repo_slug("https://gitee.com/a/b"), "")
        self.assertEqual(bm._repo_slug(""), "")


class TestExtractFromImage(unittest.TestCase):
    """Env + history 组合提取：官方仓 buildkit tag / fork 基线版本。"""

    def test_official_buildkit_tag(self):
        env = ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.1.0"]
        history = [
            {"created_by": "ARG VLLM_TAG=v0.23.0", "empty_layer": True},
        ]
        out = bm.extract_from_image(env, history)
        self.assertEqual(out["vllm_tag"], "0.23.0")           # buildkit 锁定版本
        self.assertEqual(out["vllm_tag_src"], "镜像buildkit(VLLM_TAG)")
        self.assertFalse(out["is_fork"])
        self.assertEqual(out["vllm_base"], "")

    def test_fork_base_from_env_version(self):
        # hy4 形态：Env VLLM_VERSION=0.23.0（SETUPTOOLS_SCM_PRETEND_VERSION 写入的基线）
        env = ["VLLM_VERSION=0.23.0"]
        history = [
            {"created_by": "ARG VLLM_REPO=https://github.com/voidvelocity/vllm.git", "empty_layer": True},
            {"created_by": "ARG VLLM_TAG=dev_hy4", "empty_layer": True},
        ]
        out = bm.extract_from_image(env, history)
        self.assertTrue(out["is_fork"])
        self.assertEqual(out["vllm_repo"], "voidvelocity/vllm")
        self.assertEqual(out["vllm_ref"], "dev_hy4")
        self.assertEqual(out["vllm_base"], "0.23.0")
        self.assertEqual(out["vllm_tag"], "")                 # fork 的 ref 非版本号，不进 vllm_tag

    def test_fork_base_from_pretend_version(self):
        # fork 无 Env VLLM_VERSION，但 pip 安装层带 SETUPTOOLS_SCM_PRETEND_VERSION
        env = []
        history = [
            {"created_by": "git clone --depth 1 --branch glm52 https://github.com/ZYang6263/vllm.git",
             "empty_layer": False},
            {"created_by": 'RUN |2 /bin/bash -c SETUPTOOLS_SCM_PRETEND_VERSION="0.19.0" '
                           "VLLM_TARGET_DEVICE=empty python3 -m pip install -e /vllm-workspace/vllm # buildkit",
             "empty_layer": False},
        ]
        out = bm.extract_from_image(env, history)
        self.assertEqual(out["vllm_base"], "0.19.0")

    def test_fork_base_from_branch_name(self):
        # 分支名内嵌版本号（如 release/0.23.0-dev 形态）
        history = [{"created_by": "git clone --depth 1 --branch 0.23.0-hy4 https://github.com/a/vllm.git",
                    "empty_layer": False}]
        out = bm.extract_from_image([], history)
        self.assertEqual(out["vllm_base"], "0.23.0")

    def test_fork_base_unknown(self):
        # glm52 形态：无版本号证据 → 基线留空待人工
        history = [{"created_by": "git clone --depth 1 --branch glm52 https://github.com/ZYang6263/vllm.git",
                    "empty_layer": False}]
        out = bm.extract_from_image([], history)
        self.assertEqual(out["vllm_base"], "")

    def test_official_env_tag_still_works(self):
        out = bm.extract_from_image(["VLLM_TAG=v0.26.0"], [])
        self.assertEqual(out["vllm_tag"], "0.26.0")
        self.assertEqual(out["vllm_tag_src"], "镜像env(VLLM_TAG)")

    def test_official_commit_ref_not_version(self):
        # 官方仓但 ref 是分支名 + 带 COMMIT（未来形态）：不误取版本，交回退链
        history = [
            {"created_by": "ARG VLLM_TAG=main", "empty_layer": True},
            {"created_by": "ARG VLLM_COMMIT=abc123", "empty_layer": True},
        ]
        out = bm.extract_from_image([], history)
        self.assertEqual(out["vllm_tag"], "")
        self.assertEqual(out["vllm_commit"], "abc123")


    def test_validate_fork_fields(self):
        """fork 附加字段：vllm_base 按版本规则，sha/digest/repo 各自格式，非法置空。"""
        rows = [{
            "vllm-ascend": "hy4-a3", "vllm": "0.23.0", "cann": "9.0.1",
            "pytorch": "", "pytorch-ascend": "", "npu-driver": "",
            "vllm_base": "0.23.0", "vllm_repo": "voidvelocity/vllm", "vllm_ref": "dev_hy4",
            "vllm_sha": "9ab939da68de3acd6acd40365d4e1bc25ae15d79",
            "image_digest": "sha256:4c39f1ffc0ed4b85ec9def993b59c4d53e4760b96fda7ae2b32e0374b7083bb5",
        }]
        self.assertEqual(bm.validate_version_fields([dict(r) for r in rows]), 0)
        bad = [{
            "vllm-ascend": "hy4-a3", "vllm": "0.23.0", "cann": "",
            "pytorch": "", "pytorch-ascend": "", "npu-driver": "",
            "vllm_base": "dev_hy4",                    # 非版本号
            "vllm_repo": "https://github.com/a/b",     # 非 owner/name
            "vllm_sha": "not-a-sha",
            "image_digest": "md5:xxx",
        }]
        self.assertEqual(bm.validate_version_fields(bad), 4)
        self.assertEqual(bad[0]["vllm_base"], "")
        self.assertEqual(bad[0]["vllm_repo"], "")
        self.assertEqual(bad[0]["vllm_sha"], "")
        self.assertEqual(bad[0]["image_digest"], "")


class TestImageConfigCache(unittest.TestCase):
    """build_rows 镜像 config 探测缓存（2026-10 业务维护反馈：已探测过的镜像应跳过）。

    键=manifest_digest（内容寻址）：digest 不变 = env/history 提取结果不变；
    tag 重推（digest 变）自动 miss；探测失败（空 history）不写缓存。
    """

    CFG = {
        "env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.1.0"],
        "history": [
            {"created_by": "ARG VLLM_REPO=https://github.com/vllm-project/vllm.git",
             "empty_layer": True},
            {"created_by": "ARG VLLM_TAG=v0.23.0", "empty_layer": True},
        ],
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp.name)
        self.groups = {"bailing-flash": [
            {"name": "bailing-flash-a3", "manifest_digest": "sha256:" + "a" * 64,
             "last_modified": "Mon, 27 Jul 2026 15:39:42 -0000"}]}

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, cfgs, **kw):
        """跑 build_rows；cfgs 未覆盖的 tag 触发 fetch 即失败（看护"不应触网"）。"""
        def _fetch(tag_info, token, **k):
            if tag_info["name"] in cfgs:
                return cfgs[tag_info["name"]]
            raise AssertionError(f"digest 锚命中不应探测：{tag_info['name']}")
        with mock.patch("build_companion_matrix.default_cache_dir",
                        return_value=self.cache_dir), \
                mock.patch("build_companion_matrix.fetch_image_config", side_effect=_fetch):
            return bm.build_rows(self.groups, {}, "T", **kw)

    def test_digest_anchor_skips_reprobe(self):
        r1 = self._build({"bailing-flash-a3": self.CFG})
        self.assertEqual(r1[0]["cann"], "9.1.0")
        r2 = self._build({})                       # 二轮：缓存命中，fetch 即失败
        for k in ("cann", "vllm", "vllm_tag", "vllm_tag_src", "python"):
            self.assertEqual(r2[0].get(k), r1[0].get(k), k)
        self.assertIn("镜像buildkit(VLLM_TAG)", r2[0]["source"])

    def test_repush_reprobes(self):
        self._build({"bailing-flash-a3": self.CFG})
        self.groups["bailing-flash"][0]["manifest_digest"] = "sha256:" + "b" * 64
        cfg2 = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.2.0"],
                "history": self.CFG["history"]}
        rows = self._build({"bailing-flash-a3": cfg2})   # 重推 → 重新探测
        self.assertEqual(rows[0]["cann"], "9.2.0")

    def test_failed_probe_not_cached(self):
        self._build({"bailing-flash-a3": {"env": [], "history": []}})   # 探测失败
        rows = self._build({"bailing-flash-a3": self.CFG})              # 二轮应重探
        self.assertEqual(rows[0]["cann"], "9.1.0")

    def test_refresh_cache_reprobes(self):
        self._build({"bailing-flash-a3": self.CFG})
        rows = self._build({"bailing-flash-a3": self.CFG}, refresh_cache=True)
        self.assertEqual(rows[0]["cann"], "9.1.0")


class TestBuildRowsFork(unittest.TestCase):
    """build_rows 的 fork（0day 开发分支）行逻辑。"""
    HY4_CFG = {
        "env": ["VLLM_VERSION=0.23.0", "ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.0.1"],
        "history": [
            {"created_by": "ARG VLLM_REPO=https://github.com/voidvelocity/vllm.git", "empty_layer": True},
            {"created_by": "ARG VLLM_TAG=dev_hy4", "empty_layer": True},
        ],
    }
    OFFICIAL_CFG = {
        "env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.1.0"],
        "history": [
            {"created_by": "ARG VLLM_REPO=https://github.com/vllm-project/vllm.git", "empty_layer": True},
            {"created_by": "ARG VLLM_TAG=v0.23.0", "empty_layer": True},
        ],
    }

    def _build(self, groups, cfgs):
        from unittest import mock

        with mock.patch("build_companion_matrix.fetch_image_config",
                        side_effect=lambda t, tk, **kw: cfgs[t["name"]]):
            return {r["vllm-ascend"]: r for r in bm.build_rows(groups, {}, "T")}

    def test_fork_row_fields(self):
        groups = {"hy4": [{"name": "hy4-a3", "manifest_digest": "sha256:rep"}]}
        rows = self._build(groups, {"hy4-a3": self.HY4_CFG})
        r = rows["hy4"]
        self.assertEqual(r["vllm"], "0.23.0")              # 基线版本
        self.assertIn("fork基线", r["source"])
        self.assertEqual(r["vllm_repo"], "voidvelocity/vllm")
        self.assertEqual(r["vllm_ref"], "dev_hy4")
        self.assertEqual(r["vllm_base"], "0.23.0")
        self.assertEqual(r["image_digest"], "sha256:rep")  # SHA 扫描锚
        self.assertIn("fork=voidvelocity/vllm@dev_hy4", r["notes"])

    def test_official_row_no_fork_fields(self):
        groups = {"v0.23.0": [{"name": "v0.23.0", "manifest_digest": "sha256:rep"}]}
        rows = self._build(groups, {"v0.23.0": self.OFFICIAL_CFG})
        r = rows["v0.23.0"]
        self.assertEqual(r["vllm"], "0.23.0")              # buildkit 锁定
        self.assertIn("镜像buildkit(VLLM_TAG)", r["source"])
        self.assertNotIn("vllm_repo", r)                   # 官方行不带 fork 字段
        self.assertNotIn("image_digest", r)

    def test_fork_without_base_falls_to_heuristic(self):
        # fork 无基线证据（glm52 形态）→ vllm 走 release/启发式回退（0day 无 release → 空）
        cfg = {
            "env": [],
            "history": [{"created_by": "git clone --depth 1 --branch glm52 "
                          "https://github.com/ZYang6263/vllm.git", "empty_layer": False}],
        }
        groups = {"glm5.2": [{"name": "glm5.2-a3", "manifest_digest": "sha256:rep"}]}
        rows = self._build(groups, {"glm5.2-a3": cfg})
        r = rows["glm5.2"]
        self.assertEqual(r["vllm"], "")
        self.assertEqual(r["vllm_base"], "")
        self.assertEqual(r["vllm_repo"], "ZYang6263/vllm")  # fork 信息仍在
        self.assertEqual(r["image_digest"], "sha256:rep")


class TestForkShaExtraction(unittest.TestCase):
    """clone 层定位/扫描 + enrich 的 digest 锚定（不触网，层字节为内存构造的 tar.gz）。"""

    SHA = "9ab939da68de3acd6acd40365d4e1bc25ae15d79"

    @staticmethod
    def _layer_bytes(members, gz=True) -> bytes:
        import gzip
        import io
        import tarfile

        buf = io.BytesIO()
        mode = "w:gz" if gz else "w"
        with tarfile.open(fileobj=buf, mode=mode) as tf:
            for name, data in members:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        return buf.getvalue()

    # 镜像 history（glm5.2 形态：apt 复合层 + clone 专属层 + 空层）
    HISTORY = [
        {"created_by": "RUN |2 PIP_INDEX_URL=x /bin/bash -c apt-get update -y && "
                       "apt-get install -y git cmake # buildkit", "empty_layer": False},
        {"created_by": "RUN |2 PIP_INDEX_URL=x /bin/bash -c git clone --depth 1 --branch glm52 "
                       "https://github.com/ZYang6263/vllm.git /vllm-workspace/vllm # buildkit",
         "empty_layer": False},
        {"created_by": "ENV PATH=/usr/bin", "empty_layer": True},
    ]
    LAYERS = ["sha256:apt", "sha256:clone"]

    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self._urls = []

    def tearDown(self):
        self._tmp.cleanup()

    def _run_extract(self, layer_members, gz=True):
        from unittest import mock

        manifest_list = {"manifests": [
            {"digest": "sha256:sub", "platform": {"architecture": "amd64"}}]}
        sub_manifest = {"config": {"digest": "sha256:cfg"}, "layers": [
            {"digest": d} for d in self.LAYERS]}
        config_blob = {"config": {"Env": []}, "history": self.HISTORY}
        layer_bytes = self._layer_bytes(layer_members, gz=gz)
        self._urls = []

        class _Resp:
            def __init__(self, json_data=None, content=b""):
                self._json, self.content = json_data, content

            def raise_for_status(self):
                pass

            def json(self):
                return self._json

            def iter_content(self, chunk_size=1 << 20):
                for i in range(0, len(self.content), chunk_size):
                    yield self.content[i:i + chunk_size]

        def fake_get(url, **kw):
            self._urls.append(url)
            if url.endswith("/manifest/sha256:list"):
                return _Resp({"manifest_data": json.dumps(manifest_list)})
            if url.endswith("/manifest/sha256:sub"):
                return _Resp({"manifest_data": json.dumps(sub_manifest)})
            if url.endswith("/blobs/sha256:cfg"):
                return _Resp(config_blob)
            if url.endswith("/blobs/sha256:clone"):
                return _Resp(content=layer_bytes)
            raise AssertionError(f"意外 URL: {url}")

        # 临时缓存目录（层 SHA 缓存落盘，防污染真实 data/cache；同一测试内
        # 多次调用共享目录——缓存命中断言的前提）
        with mock.patch("vllm_kb.net.get_session") as ms, \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=Path(self._tmp.name)):
            ms.return_value.get.side_effect = fake_get
            return bm.extract_fork_sha(
                {"name": "glm5.2-a3", "manifest_digest": "sha256:list"}, "T")

    def test_layer_sha_cached_across_runs(self):
        """层 SHA 缓存：首次扫描落盘，二次运行不再下载 75MB 层 blob。

        回归：缓存按层 digest（不可变）键控，即使矩阵未写盘/行内无
        vllm_sha（digest 锚不适用）也命中——业务环境慢链路每次重下 75MB 的痛点。"""
        members = [("vllm-workspace/vllm/.git/shallow", self.SHA.encode() + b"\n")]
        out1 = self._run_extract(members)
        self.assertEqual(out1["sha"], self.SHA)
        self.assertTrue(any(u.endswith("/blobs/sha256:clone") for u in self._urls))
        # 缓存文件已写
        cache = json.loads((Path(self._tmp.name) / "fork_sha.json").read_text(encoding="utf-8"))
        self.assertEqual(cache["sha256:clone"]["sha"], self.SHA)
        # 第二次：manifest+config 仍拉（小请求），clone 层 blob 不再下载
        out2 = self._run_extract(members)
        self.assertEqual(out2["sha"], self.SHA)  # 结果来自缓存
        self.assertEqual(out2["error"], "")
        self.assertFalse(any(u.endswith("/blobs/sha256:clone") for u in self._urls),
                         f"缓存命中后不应再下载层 blob: {self._urls}")

    def test_shallow_sha(self):
        members = [
            ("vllm-workspace/vllm/setup.py", b"x=1"),
            ("vllm-workspace/vllm/.git/HEAD", b"ref: refs/heads/glm52\n"),
            ("vllm-workspace/vllm/.git/shallow", self.SHA.encode() + b"\n"),
        ]
        out = self._run_extract(members)
        self.assertEqual(out["sha"], self.SHA)
        self.assertEqual(out["layer"], "sha256:clone")   # apt 层被正确跳过
        self.assertEqual(out["error"], "")

    def test_packed_refs_fallback(self):
        members = [
            ("vllm-workspace/vllm/.git/packed-refs",
             b"# pack-refs with: peeled fully-peeled sorted \n" + self.SHA.encode()
             + b" refs/remotes/origin/glm52\n"),
        ]
        out = self._run_extract(members)
        self.assertEqual(out["sha"], self.SHA)

    def test_plain_tar_layer(self):
        # 未压缩层兜底（registry 直接存 tar 的罕见形态）
        members = [("vllm-workspace/vllm/.git/shallow", self.SHA.encode() + b"\n")]
        out = self._run_extract(members, gz=False)
        self.assertEqual(out["sha"], self.SHA)

    def test_no_git_in_layer(self):
        out = self._run_extract([("vllm-workspace/vllm/setup.py", b"x=1")])
        self.assertEqual(out["sha"], "")
        self.assertIn("未找到", out["error"])

    def test_no_clone_layer(self):
        from unittest import mock

        cfg = {"env": [], "history": [{"created_by": "RUN /bin/bash -c ls", "empty_layer": False}],
               "layers": ["sha256:only"]}
        with mock.patch("build_companion_matrix.fetch_image_config", return_value=cfg):
            out = bm.extract_fork_sha({"name": "x", "manifest_digest": "d"}, "T")
        self.assertEqual(out["sha"], "")
        self.assertIn("未定位到", out["error"])

    def test_locate_clone_layer_indices(self):
        # 非空层与 layers 按序对应：clone 是第 2 个非空层 -> layers[1]
        self.assertEqual(bm._locate_clone_layer(self.HISTORY, self.LAYERS), 1)
        # hy4 形态（ARG + -b 变量 clone）
        hy4 = [
            {"created_by": "RUN |4 /bin/bash -c git clone --depth 1 --single-branch -b $VLLM_TAG "
                           "$VLLM_REPO /vllm-workspace/vllm # buildkit", "empty_layer": False},
        ]
        self.assertEqual(bm._locate_clone_layer(hy4, ["sha256:c"]), 0)
        # clone 混在 apt 复合命令里 -> 不匹配（保守，宁可报未定位）
        mixed = [{"created_by": "/bin/bash -c apt-get install git && git clone --depth 1 x y",
                  "empty_layer": False}]
        self.assertEqual(bm._locate_clone_layer(mixed, ["sha256:m"]), -1)


class TestEnrichForkSha(unittest.TestCase):
    """enrich_fork_sha：digest 锚定跳过 / 重推重扫 / 失败保留 / 非 fork 行不动。"""

    def test_anchor_hit_skips_scan(self):
        from unittest import mock

        rows = [{"vllm-ascend": "hy4", "vllm_repo": "a/vllm", "vllm_ref": "dev_hy4",
                 "vllm_sha": "b" * 40, "image_digest": "sha256:cur"}]
        groups = {"hy4": [{"name": "hy4-a3", "manifest_digest": "sha256:cur"}]}
        with mock.patch("build_companion_matrix.extract_fork_sha",
                        side_effect=AssertionError("digest 锚命中不应触发扫描")):
            bm.enrich_fork_sha(rows, groups, "T")
        self.assertEqual(rows[0]["vllm_sha"], "b" * 40)

    def test_digest_change_triggers_rescan(self):
        from unittest import mock

        rows = [{"vllm-ascend": "hy4", "vllm_repo": "a/vllm", "vllm_ref": "dev_hy4",
                 "vllm_sha": "b" * 40, "image_digest": "sha256:old"}]
        groups = {"hy4": [{"name": "hy4-a3", "manifest_digest": "sha256:new"}]}
        with mock.patch("build_companion_matrix.extract_fork_sha",
                        return_value={"sha": "c" * 40, "layer": "sha256:l", "error": ""}):
            bm.enrich_fork_sha(rows, groups, "T")
        self.assertEqual(rows[0]["vllm_sha"], "c" * 40)
        self.assertEqual(rows[0]["image_digest"], "sha256:new")

    def test_first_scan_fills_sha(self):
        from unittest import mock

        rows = [{"vllm-ascend": "hy4", "vllm_repo": "a/vllm", "vllm_ref": "dev_hy4",
                 "vllm_base": "0.23.0", "image_digest": "sha256:cur"}]  # 无 vllm_sha
        groups = {"hy4": [{"name": "hy4-a3", "manifest_digest": "sha256:cur"}]}
        with mock.patch("build_companion_matrix.extract_fork_sha",
                        return_value={"sha": "d" * 40, "layer": "sha256:l", "error": ""}):
            bm.enrich_fork_sha(rows, groups, "T")
        self.assertEqual(rows[0]["vllm_sha"], "d" * 40)

    def test_scan_failure_keeps_old(self):
        from unittest import mock

        rows = [{"vllm-ascend": "hy4", "vllm_repo": "a/vllm",
                 "vllm_sha": "b" * 40, "image_digest": "sha256:old"}]
        groups = {"hy4": [{"name": "hy4-a3", "manifest_digest": "sha256:new"}]}
        with mock.patch("build_companion_matrix.extract_fork_sha",
                        return_value={"sha": "", "layer": "", "error": "网络抖动"}):
            bm.enrich_fork_sha(rows, groups, "T")
        self.assertEqual(rows[0]["vllm_sha"], "b" * 40)   # 旧值保留
        self.assertEqual(rows[0]["image_digest"], "sha256:old")

    def test_non_fork_rows_untouched(self):
        rows = [{"vllm-ascend": "v0.23.0", "vllm": "0.23.0"}]  # 无 vllm_repo
        bm.enrich_fork_sha(rows, {"v0.23.0": [{"name": "v0.23.0", "manifest_digest": "d"}]}, "T")
        self.assertEqual(rows, [{"vllm-ascend": "v0.23.0", "vllm": "0.23.0"}])


class TestCommitTraceability(unittest.TestCase):
    """镜像时间戳 + GitHub tag→commit（回答"这个镜像对应哪个 commit"）。"""

    SHA = "0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665"
    DATE = "2026-06-15T03:35:17Z"

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    # ---- 镜像时间戳 ----

    def test_image_created_from_last_modified(self):
        # 时区显式 -0000 → 原样转 UTC；+0800 → 减 8 小时
        self.assertEqual(bm._image_created({"last_modified": "Mon, 27 Jul 2026 15:39:42 -0000"}),
                         "2026-07-27T15:39:42Z")
        self.assertEqual(bm._image_created({"last_modified": "Mon, 27 Jul 2026 15:39:42 +0800"}),
                         "2026-07-27T07:39:42Z")

    def test_image_created_fallback_to_start_ts(self):
        self.assertEqual(bm._image_created({"start_ts": 1785166782}), "2026-07-27T15:39:42Z")
        self.assertEqual(bm._image_created({}), "")
        self.assertEqual(bm._image_created({"last_modified": "not-a-date"}), "")

    # ---- tag → commit ----

    def _fake_session(self, payloads, calls=None):
        calls = calls if calls is not None else []

        class _Resp:
            def __init__(self, status, body):
                self.status_code = status
                self._body = body
                self.text = json.dumps(body)

            def json(self):
                return self._body

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise OSError(f"HTTP {self.status_code}")

        class _Sess:
            def get(self, url, params=None, headers=None, timeout=None):
                calls.append({"url": url, "headers": headers or {}})
                for key, resp in payloads.items():
                    if key in url:
                        return resp
                return _Resp(404, {})

        return _Sess(), calls

    def test_fetch_tag_commit_success_and_cache(self):
        from unittest import mock

        calls = []
        sess, calls = self._fake_session(
            {"commits/tags/v0.23.0": type("R", (), {
                "status_code": 200,
                "json": staticmethod(lambda: {"sha": self.SHA,
                                              "commit": {"committer": {"date": self.DATE}}}),
                "raise_for_status": staticmethod(lambda: None),
            })()}, calls)
        with mock.patch("vllm_kb.net.get_session", return_value=sess), \
                mock.patch("build_companion_matrix.default_cache_dir", return_value=self.cache_dir):
            r1 = bm.fetch_tag_commit("vllm-project/vllm", "v0.23.0")
            self.assertEqual(r1["sha"], self.SHA)
            self.assertEqual(r1["date"], self.DATE)
            self.assertEqual(r1["src"], "github")
            # 缓存落盘
            cache = json.loads((self.cache_dir / "github_tag_commits.json").read_text(encoding="utf-8"))
            self.assertEqual(cache["vllm-project/vllm@v0.23.0"]["sha"], self.SHA)
            # 第二次：零网络命中
            n_before = len(calls)
            r2 = bm.fetch_tag_commit("vllm-project/vllm", "v0.23.0")
            self.assertEqual(r2["sha"], self.SHA)
            self.assertEqual(len(calls), n_before)
            self.assertEqual(r2["src"], "github缓存")

    def test_fetch_tag_commit_404_not_cached(self):
        from unittest import mock

        sess, _ = self._fake_session({})  # 全部 404
        with mock.patch("vllm_kb.net.get_session", return_value=sess), \
                mock.patch("build_companion_matrix.default_cache_dir", return_value=self.cache_dir):
            r = bm.fetch_tag_commit("vllm-project/vllm", "v9.9.9")
        self.assertEqual(r["sha"], "")
        self.assertFalse((self.cache_dir / "github_tag_commits.json").exists())

    def test_fetch_commit_by_sha_cached_offline(self):
        from unittest import mock

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "github_tag_commits.json").write_text(json.dumps(
            {f"a/vllm@{self.SHA}": {"sha": self.SHA, "date": self.DATE}}), encoding="utf-8")
        with mock.patch("vllm_kb.net.get_session",
                        side_effect=AssertionError("缓存命中不应触网")), \
                mock.patch("build_companion_matrix.default_cache_dir", return_value=self.cache_dir):
            r = bm.fetch_commit_by_sha("a/vllm", self.SHA)
        self.assertEqual(r["date"], self.DATE)

    def test_resolve_tag_commits_skips_without_token(self):
        from unittest import mock

        with mock.patch("build_companion_matrix.default_cache_dir", return_value=self.cache_dir), \
                mock.patch("build_companion_matrix._github_token", return_value=""), \
                mock.patch("build_companion_matrix.fetch_tag_commit",
                           side_effect=AssertionError("无 token 不应触网")) as m:
            out = bm.resolve_tag_commits([("vllm-project/vllm", "v0.23.0")])
        self.assertEqual(out, {})
        self.assertFalse(m.called)

    def test_resolve_tag_commits_uses_cache_without_token(self):
        from unittest import mock

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "github_tag_commits.json").write_text(json.dumps(
            {f"vllm-project/vllm@v0.23.0": {"sha": self.SHA, "date": self.DATE}}),
            encoding="utf-8")
        with mock.patch("build_companion_matrix.default_cache_dir", return_value=self.cache_dir), \
                mock.patch("build_companion_matrix._github_token", return_value=""):
            out = bm.resolve_tag_commits([("vllm-project/vllm", "v0.23.0")])
        self.assertEqual(out[("vllm-project/vllm", "v0.23.0")]["sha"], self.SHA)

    def test_resolve_tag_commits_dedup_and_skip_branch(self):
        from unittest import mock

        with mock.patch("build_companion_matrix.default_cache_dir", return_value=self.cache_dir), \
                mock.patch("build_companion_matrix._github_token", return_value="tok"), \
                mock.patch("build_companion_matrix.fetch_tag_commit",
                           return_value={"sha": self.SHA, "date": self.DATE, "src": "github"}) as m:
            out = bm.resolve_tag_commits([
                ("vllm-project/vllm", "v0.23.0"),
                ("vllm-project/vllm", "v0.23.0"),   # 去重
                ("voidvelocity/vllm", "dev_hy4"),   # 分支名：跳过（非版本号形态）
                ("", "v0.1.0"),                     # repo 空：跳过
            ])
        self.assertEqual(m.call_count, 1)
        self.assertIn(("vllm-project/vllm", "v0.23.0"), out)
        self.assertNotIn(("voidvelocity/vllm", "dev_hy4"), out)

    # ---- build_rows 接入 ----

    def test_build_rows_sets_image_created_and_commit(self):
        from unittest import mock

        groups = {"v0.23.0": [{"name": "v0.23.0", "manifest_digest": "d1",
                               "last_modified": "Mon, 27 Jul 2026 15:39:42 -0000"}]}
        env = ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.1.0",
               "ARG VLLM_TAG=v0.23.0"]
        history = [{"created_by": "ARG VLLM_REPO=https://github.com/vllm-project/vllm.git",
                    "empty_layer": True},
                   {"created_by": "ARG VLLM_TAG=v0.23.0", "empty_layer": True}]
        with mock.patch("build_companion_matrix.fetch_image_config",
                        return_value={"env": env, "history": history}), \
                mock.patch("build_companion_matrix.fetch_pta_from_requirements",
                           return_value={"torch": "", "torch_npu": "", "src": ""}), \
                mock.patch("build_companion_matrix.resolve_tag_commits",
                           return_value={("vllm-project/vllm", "v0.23.0"):
                                         {"sha": self.SHA, "date": self.DATE, "src": "github"}}):
            rows = bm.build_rows(groups, {}, "T")
        r = rows[0]
        self.assertEqual(r["image_created"], "2026-07-27T15:39:42Z")
        self.assertEqual(r["vllm_commit"], self.SHA)
        self.assertEqual(r["vllm_commit_date"], self.DATE)
        self.assertNotIn("vllm_repo", r)  # 非 fork 行不写 fork 字段

    def test_build_rows_fork_has_no_official_commit(self):
        from unittest import mock

        groups = {"hy4": [{"name": "hy4-a3", "manifest_digest": "d1",
                           "last_modified": "Mon, 27 Jul 2026 15:39:42 -0000"}]}
        history = [{"created_by": "ARG VLLM_REPO=https://github.com/voidvelocity/vllm.git",
                    "empty_layer": True},
                   {"created_by": "ARG VLLM_TAG=dev_hy4", "empty_layer": True}]
        with mock.patch("build_companion_matrix.fetch_image_config",
                        return_value={"env": ["VLLM_VERSION=0.23.0"], "history": history}), \
                mock.patch("build_companion_matrix.fetch_pta_from_requirements",
                           return_value={"torch": "", "torch_npu": "", "src": ""}), \
                mock.patch("build_companion_matrix.resolve_tag_commits",
                           return_value={("vllm-project/vllm", "v0.23.0"):
                                         {"sha": self.SHA, "date": self.DATE, "src": "github"}}):
            rows = bm.build_rows(groups, {}, "T")
        r = rows[0]
        self.assertEqual(r["vllm_repo"], "voidvelocity/vllm")
        self.assertEqual(r["vllm_base"], "0.23.0")
        self.assertEqual(r["image_created"], "2026-07-27T15:39:42Z")
        # fork 行不写官方仓 commit（其锁定 SHA 由 enrich_fork_sha 扫描得到）
        self.assertNotIn("vllm_commit", r)

    def test_validate_datetime_fields(self):
        rows = [{"vllm-ascend": "kimi-k3", "image_created": "2026-07-27T15:39:42Z",
                 "vllm_commit_date": "2026-06-15T03:35:17Z", "vllm_commit": self.SHA},
                {"vllm-ascend": "bad", "image_created": "2026/07/27",   # 非法
                 "vllm_commit_date": "yesterday", "vllm_commit": "not-a-sha"}]
        self.assertEqual(bm.validate_version_fields([dict(rows[0])]), 0)
        n = bm.validate_version_fields(rows[1:])
        self.assertEqual(n, 3)
        self.assertEqual(rows[1]["image_created"], "")
        self.assertEqual(rows[1]["vllm_commit_date"], "")
        self.assertEqual(rows[1]["vllm_commit"], "")


class TestExtractVllmFromRelease(unittest.TestCase):
    def test_upstream_statement(self):
        body = "This release aligns the plugin with upstream vLLM v0.23.0 and expands model support."
        ver, src = bm.extract_vllm_from_release("v0.23.0rc1", body)
        self.assertEqual(ver, "0.23.0")
        self.assertIn("release", src)

    def test_based_on_statement(self):
        ver, src = bm.extract_vllm_from_release("v0.19.1rc1", "This is based on vLLM v0.19.1.")
        self.assertEqual(ver, "0.19.1")

    def test_heuristic_when_no_release(self):
        ver, src = bm.extract_vllm_from_release("v0.19.1rc1", "")
        self.assertEqual(ver, "0.19.1")
        self.assertIn("启发式", src)

    def test_model_tag_no_vllm(self):
        ver, src = bm.extract_vllm_from_release("glm5", "")
        self.assertEqual(ver, "")
        self.assertEqual(src, "")


class TestRequirementsExtraction(unittest.TestCase):
    """torch/PTA 提取：本地快照优先（零网络）、GitHub 兜底、torch-npu 推导。"""

    REQ_TEXT = (
        "torch==2.10.0\n"
        "torch-npu==2.10.0.post4\n"
        "torchvision==0.25.0\n"
        "ray==2.43.0\n"
    )

    def test_extract_torch_pair(self):
        t, p = bm.extract_torch_pair(self.REQ_TEXT)
        self.assertEqual(t, "2.10.0")
        self.assertEqual(p, "2.10.0.post4")
        # 无 torch 行
        t2, p2 = bm.extract_torch_pair("torch-npu==2.9.0\nray==1.0\n")
        self.assertEqual(t2, "")
        self.assertEqual(p2, "2.9.0")
        # 空
        self.assertEqual(bm.extract_torch_pair(""), ("", ""))

    def test_snapshot_zip_local_first(self):
        # 造一个本地快照 zip：fetch 优先读它、不触网
        import zipfile

        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("build_companion_matrix.default_code_root", return_value=td):
                zdir = Path(td) / "zips"
                zdir.mkdir(parents=True)
                with zipfile.ZipFile(zdir / "v9.9.9.zip", "w") as zf:
                    zf.writestr("vllm-ascend-v9.9.9/requirements.txt", self.REQ_TEXT)
                    zf.writestr("vllm-ascend-v9.9.9/setup.py", "# unrelated")
                with mock.patch("build_companion_matrix._requirements_from_github",
                                side_effect=AssertionError("本地快照命中不应走 GitHub")):
                    r = bm.fetch_pta_from_requirements("v9.9.9")
            self.assertEqual(r["torch"], "2.10.0")
            self.assertEqual(r["torch_npu"], "2.10.0.post4")
            self.assertIn("本地快照", r["src"])

    def test_snapshot_miss_falls_to_github(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("build_companion_matrix.default_code_root", return_value=td), \
                    mock.patch("build_companion_matrix.default_cache_dir", return_value=Path(td)), \
                    mock.patch("build_companion_matrix._requirements_from_github",
                               return_value=self.REQ_TEXT) as gh:
                r = bm.fetch_pta_from_requirements("v8.8.8")
            gh.assert_called_once()
            self.assertEqual(r["torch"], "2.10.0")
            self.assertIn("github", r["src"])

    def test_both_miss_returns_empty(self):
        # "" = 404（确定无 requirements.txt）→ 结果为空并缓存（下次不再请求）
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("build_companion_matrix.default_code_root", return_value=td), \
                    mock.patch("build_companion_matrix.default_cache_dir", return_value=Path(td)), \
                    mock.patch("build_companion_matrix._requirements_from_github", return_value=""):
                r = bm.fetch_pta_from_requirements("v7.7.7")
        self.assertEqual(r, {"torch": "", "torch_npu": "", "src": ""})

    def test_github_result_cached_across_calls(self):
        """GitHub 兜底结果跨调用缓存：第二次不触网，src 标注缓存来源。"""
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("build_companion_matrix.default_code_root", return_value=td), \
                    mock.patch("build_companion_matrix.default_cache_dir", return_value=Path(td)), \
                    mock.patch("build_companion_matrix._requirements_from_github",
                               return_value=self.REQ_TEXT) as gh:
                r1 = bm.fetch_pta_from_requirements("v6.6.6")
                r2 = bm.fetch_pta_from_requirements("v6.6.6")
            gh.assert_called_once()  # 只拉一次
            self.assertEqual(r1["torch"], "2.10.0")
            self.assertEqual(r2["torch_npu"], "2.10.0.post4")
            self.assertIn("缓存", r2["src"])  # 来源诚实标注

    def test_github_404_cached_no_refetch(self):
        """404（0day/未发布 tag 确定无 requirements）也缓存——不再反复探测烧配额。"""
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("build_companion_matrix.default_code_root", return_value=td), \
                    mock.patch("build_companion_matrix.default_cache_dir", return_value=Path(td)), \
                    mock.patch("build_companion_matrix._requirements_from_github",
                               return_value="") as gh:
                bm.fetch_pta_from_requirements("v5.5.5")
                r2 = bm.fetch_pta_from_requirements("v5.5.5")
            gh.assert_called_once()
            self.assertEqual(r2, {"torch": "", "torch_npu": "", "src": ""})

    def test_github_failure_not_cached(self):
        """拉取失败（None：网络/限流）不缓存——下次重试。"""
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("build_companion_matrix.default_code_root", return_value=td), \
                    mock.patch("build_companion_matrix.default_cache_dir", return_value=Path(td)), \
                    mock.patch("build_companion_matrix._requirements_from_github",
                               return_value=None) as gh:
                r1 = bm.fetch_pta_from_requirements("v4.4.4")
                bm.fetch_pta_from_requirements("v4.4.4")
            self.assertEqual(gh.call_count, 2)  # 失败不缓存,重试
            self.assertEqual(r1, {"torch": "", "torch_npu": "", "src": ""})
            # 缓存未写该 tag（失败不落盘）
            p = Path(td) / "github_requirements.json"
            if p.exists():
                cache = json.loads(p.read_text(encoding="utf-8"))
                self.assertNotIn("v4.4.4", cache)

    def test_refresh_bypasses_requirements_cache(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("build_companion_matrix.default_code_root", return_value=td), \
                    mock.patch("build_companion_matrix.default_cache_dir", return_value=Path(td)), \
                    mock.patch("build_companion_matrix._requirements_from_github",
                               return_value=self.REQ_TEXT) as gh:
                bm.fetch_pta_from_requirements("v3.3.3")
                r = bm.fetch_pta_from_requirements("v3.3.3", refresh=True)
            self.assertEqual(gh.call_count, 2)  # refresh 强制重拉
            self.assertIn("github", r["src"])   # 非"缓存"标注


class TestReleasesCache(unittest.TestCase):
    """fetch_releases 跨运行缓存：完整拉取才写缓存 / TTL / refresh / 失败不缓存。"""

    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    @staticmethod
    def _fake_session(pages: dict[int, list[dict]], fail_pages: set[int] = set()):
        """构造假 session：pages = {页码: release 列表}；fail_pages 中的页始终抛错。"""
        calls = {"n": 0, "pages": []}

        class _Resp:
            def __init__(self, data):
                self._data = data

            def raise_for_status(self):
                pass

            def json(self):
                return self._data

        class _Sess:
            def get(self, url, params=None, headers=None, timeout=None):
                page = (params or {}).get("page", 1)
                calls["pages"].append(page)
                if page in fail_pages:
                    raise OSError("net down")
                return _Resp(pages[page])

        return _Sess(), calls

    def _run(self, pages, fail_pages=set(), refresh=False):
        from unittest import mock

        sess, calls = self._fake_session(pages, fail_pages)
        with mock.patch("vllm_kb.net.get_session", return_value=sess), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=self.cache_dir), \
                mock.patch("time.sleep"):
            rels = bm.fetch_releases(refresh=refresh)
        return rels, calls

    def test_complete_fetch_cached_and_reused(self):
        # 两页（100 + 3）→ 完整拉取 → 写缓存；第二次零网络命中
        pages = {1: [{"tag_name": f"v0.{i}.0", "body": f"b{i}"} for i in range(100)],
                 2: [{"tag_name": "v9.9.9", "body": "last"}, {"tag_name": "v9.8.0", "body": "x"},
                     {"tag_name": "v9.7.0", "body": "y"}]}
        rels1, calls1 = self._run(pages)
        self.assertEqual(len(rels1), 103)
        self.assertEqual(calls1["pages"], [1, 2])
        # 缓存已写
        cache = json.loads((self.cache_dir / "github_releases.json").read_text(encoding="utf-8"))
        ent = cache["https://api.github.com"]
        self.assertEqual(len(ent["releases"]), 103)
        # 第二次：零网络（session.get 不被调用）
        from unittest import mock

        sess, calls2 = self._fake_session({})
        with mock.patch("vllm_kb.net.get_session", return_value=sess), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=self.cache_dir):
            rels2 = bm.fetch_releases()
        self.assertEqual(calls2["pages"], [])
        self.assertEqual(rels2, rels1)

    def test_partial_failure_not_cached(self):
        # page 2 始终失败 → 返回部分数据（100 条）但**不写缓存**；下次重拉
        pages = {1: [{"tag_name": f"v0.{i}.0", "body": ""} for i in range(100)]}
        rels, _ = self._run(pages, fail_pages={2})
        self.assertEqual(len(rels), 100)
        self.assertFalse((self.cache_dir / "github_releases.json").exists())

    def test_ttl_expiry_refetches(self):
        pages = {1: [{"tag_name": "v1.0.0", "body": "b"}]}  # 1 条 < 100 → 完整
        self._run(pages)
        # 把 fetched_at 拨回 8 天前 → TTL 过期 → 重拉
        p = self.cache_dir / "github_releases.json"
        cache = json.loads(p.read_text(encoding="utf-8"))
        cache["https://api.github.com"]["fetched_at"] -= 8 * 86400
        p.write_text(json.dumps(cache), encoding="utf-8")
        pages2 = {1: [{"tag_name": "v1.0.0", "body": "b"},
                      {"tag_name": "v2.0.0", "body": "new"}]}
        rels, calls = self._run(pages2)
        self.assertEqual(len(rels), 2)
        self.assertEqual(calls["pages"], [1])  # 真的重拉了

    def test_refresh_forces_refetch(self):
        pages = {1: [{"tag_name": "v1.0.0", "body": "b"}]}
        self._run(pages)
        pages2 = {1: [{"tag_name": "v1.0.0", "body": "updated"}]}
        rels, calls = self._run(pages2, refresh=True)
        self.assertEqual(calls["pages"], [1])  # 有缓存也重拉
        self.assertEqual(rels["v1.0.0"], "updated")

    def test_cache_keyed_by_gbase(self):
        # 不同 API 前缀（业务侧镜像）缓存隔离：互不污染
        pages = {1: [{"tag_name": "v1.0.0", "body": "mirror"}]}
        sess, _ = self._fake_session(pages)
        from unittest import mock

        with mock.patch("vllm_kb.net.get_session", return_value=sess), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=self.cache_dir), \
                mock.patch("time.sleep"):
            bm.fetch_releases(gbase="http://mirror/api/v3")
        cache = json.loads((self.cache_dir / "github_releases.json").read_text(encoding="utf-8"))
        self.assertIn("http://mirror/api/v3", cache)
        self.assertNotIn("https://api.github.com", cache)


class TestMergeWithManual(unittest.TestCase):
    def test_manual_wins_for_nonempty(self):
        auto = [
            {"vllm-ascend": "v0.18.0", "vllm": "0.18.0", "cann": "8.5.1",
             "pytorch": "", "pytorch-ascend": "", "npu-driver": "", "notes": "", "source": "自动(x)"}
        ]
        manual = [
            {"vllm-ascend": "v0.18.0", "vllm": "0.12.1", "cann": "", "pytorch": "2.6.0",
             "pytorch-ascend": "2.6.0.post1", "npu-driver": "", "notes": "人工核对", "source": "人工"}
        ]
        merged = bm.merge_with_manual(auto, manual)
        row = merged[0]
        self.assertEqual(row["vllm"], "0.12.1")  # 人工 vllm 优先
        self.assertEqual(row["cann"], "8.5.1")  # 自动补空
        self.assertEqual(row["pytorch"], "2.6.0")
        self.assertEqual(row["source"], "人工")

    def test_manual_rows_outside_quay_preserved(self):
        auto = [{"vllm-ascend": "v0.18.0", "vllm": "0.18.0", "cann": "8.5.1",
                 "pytorch": "", "pytorch-ascend": "", "npu-driver": "", "notes": "", "source": ""}]
        manual = [{"vllm-ascend": "internal-fix", "vllm": "0.10.1", "cann": "8.0", "notes": "内部版本"}]
        merged = bm.merge_with_manual(auto, manual)
        self.assertEqual([r["vllm-ascend"] for r in merged], ["internal-fix", "v0.18.0"])

    def test_auto_pta_survives_when_manual_empty(self):
        """手工行未填的字段用自动值（旧版 pytorch-ascend 被写死丢弃的回归测试）。"""
        auto = [{"vllm-ascend": "v0.23.0", "vllm": "0.23.0", "cann": "8.5.1",
                 "pytorch": "", "pytorch-ascend": "2.10.0.post2", "npu-driver": "",
                 "notes": "", "source": "自动(x)"}]
        manual = [{"vllm-ascend": "v0.23.0", "vllm": "", "cann": "", "pytorch": "",
                   "pytorch-ascend": "", "npu-driver": "", "notes": "人工", "source": ""}]
        row = bm.merge_with_manual(auto, manual)[0]
        self.assertEqual(row["pytorch-ascend"], "2.10.0.post2")  # 自动 PTA 不再被丢弃
        self.assertEqual(row["cann"], "8.5.1")
        self.assertEqual(row["notes"], "人工")

    def test_field_union_passthrough(self):
        """字段并集：自动行的新字段/手工行的独有字段都透传，不因白名单丢失。"""
        auto = [{"vllm-ascend": "hy4-a3", "vllm": "0.23.0", "cann": "9.0.1",
                 "pytorch": "", "pytorch-ascend": "", "npu-driver": "",
                 "vllm_repo": "voidvelocity/vllm", "vllm_sha": "a" * 40,
                 "notes": "", "source": "自动(x)"}]
        manual = [{"vllm-ascend": "hy4-a3", "vllm": "", "cann": "",
                   "custom_flag": "keep-me", "notes": "", "source": "人工"}]
        row = bm.merge_with_manual(auto, manual)[0]
        self.assertEqual(row["vllm_repo"], "voidvelocity/vllm")  # 自动新字段透传
        self.assertEqual(row["vllm_sha"], "a" * 40)
        self.assertEqual(row["custom_flag"], "keep-me")          # 手工独有字段透传
        self.assertEqual(row["source"], "人工")


class TestGapReport(unittest.TestCase):
    def test_gap_count(self):
        rows = [
            {"vllm-ascend": "v0.18.0", "vllm": "0.18.0", "cann": "8.5.1",
             "pytorch": "2.6.0", "pytorch-ascend": "2.6.0.post1", "npu-driver": ""},
            {"vllm-ascend": "glm5", "vllm": "", "cann": "8.5.0",
             "pytorch": "", "pytorch-ascend": "", "npu-driver": ""},
            {"vllm-ascend": "v0.11.0", "vllm": "0.11.0", "cann": "",
             "pytorch": "", "pytorch-ascend": "", "npu-driver": ""},
        ]
        n = bm.report_gaps(rows)
        # glm5（缺 vllm/pytorch/pytorch-ascend）与 v0.11.0（缺 cann/pytorch/pytorch-ascend）计入；
        # 仅缺 npu-driver 的不计（HDK 与镜像解耦，属预期）
        self.assertEqual(n, 2)


class TestFetchReleases(unittest.TestCase):
    """fetch_releases：分页全量、重试、失败不阻塞（缓存目录隔离，防污染 data/cache）。"""

    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def _resp(self, rows):
        r = unittest.mock.Mock()
        r.raise_for_status.return_value = None
        r.json.return_value = rows
        return r

    def test_single_page(self):
        from unittest import mock

        with mock.patch("vllm_kb.net.get_session") as ms, mock.patch("socket.setdefaulttimeout"), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=Path(self._tmp.name)):
            ms.return_value.get.return_value = self._resp(
                [{"tag_name": "v0.23.0", "body": "aligns with upstream vLLM v0.23.0"},
                 {"tag_name": "v0.22.1", "body": ""}])
            rel = bm.fetch_releases()
        self.assertEqual(rel, {"v0.23.0": "aligns with upstream vLLM v0.23.0", "v0.22.1": ""})

    def test_pagination_all_pages(self):
        from unittest import mock

        def fake_get(url, **kw):
            page = kw["params"]["page"]
            if page == 1:
                return self._resp([{"tag_name": f"v0.20.{i}", "body": ""} for i in range(100)])
            return self._resp([{"tag_name": "v0.19.1", "body": "x"}, {}])

        with mock.patch("vllm_kb.net.get_session") as ms, mock.patch("socket.setdefaulttimeout"), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=Path(self._tmp.name)):
            ms.return_value.get.side_effect = fake_get
            rel = bm.fetch_releases()
        self.assertEqual(len(rel), 101)  # 100 + 1（空 dict 不计）
        self.assertIn("v0.19.1", rel)
        self.assertIn("v0.20.0", rel)

    def test_retry_then_success(self):
        from unittest import mock

        attempts = {"n": 0}

        def flaky_get(url, **kw):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise RuntimeError("boom")
            return self._resp([{"tag_name": "v0.23.0", "body": ""}])

        with mock.patch("vllm_kb.net.get_session") as ms, mock.patch("socket.setdefaulttimeout"), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=Path(self._tmp.name)), \
                mock.patch("time.sleep"):
            ms.return_value.get.side_effect = flaky_get
            rel = bm.fetch_releases()
        self.assertEqual(attempts["n"], 3)
        self.assertEqual(rel, {"v0.23.0": ""})

    def test_all_fail_returns_empty(self):
        from unittest import mock

        with mock.patch("vllm_kb.net.get_session") as ms, mock.patch("socket.setdefaulttimeout"), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=Path(self._tmp.name)), \
                mock.patch("time.sleep"):
            ms.return_value.get.side_effect = RuntimeError("total down")
            rel = bm.fetch_releases()
        self.assertEqual(rel, {})  # 不抛异常，矩阵生成不阻塞
        # 失败不写缓存
        self.assertFalse((Path(self._tmp.name) / "github_releases.json").exists())


class TestPtaExtraction(unittest.TestCase):
    """pytorch-ascend（PTA）：requirements.txt 的 torch-npu 提取 + 0day 回退。"""

    def test_torch_npu_regex(self):
        self.assertTrue(bm._TORCH_NPU_RE.match("torch-npu==2.10.0.post2"))
        self.assertTrue(bm._TORCH_NPU_RE.match("torch_npu==2.6.0.post1"))
        self.assertFalse(bm._TORCH_NPU_RE.match("torch==2.10.0"))
        m = bm._TORCH_NPU_RE.match("torch-npu==2.10.0.post2")
        self.assertEqual(m.group(1), "2.10.0.post2")

    def _build(self, groups, envs, reqs):
        from unittest import mock

        def fake_req(tag, **kw):
            r = reqs.get(tag, {})
            return {"torch": r.get("torch", ""), "torch_npu": r.get("pta", ""),
                    "src": "requirements(测试)" if r else ""}

        with mock.patch("build_companion_matrix.fetch_image_config",
                        side_effect=lambda t, tk, **kw: {"env": envs[t["name"]], "history": []}), \
                mock.patch("build_companion_matrix.fetch_pta_from_requirements", side_effect=fake_req):
            return {r["vllm-ascend"]: r for r in bm.build_rows(groups, {}, "T")}

    def test_version_tag_pta_from_requirements(self):
        groups = {"v0.23.0rc1": [{"name": "v0.23.0rc1", "manifest_digest": "d"}],
                  "v0.18.0rc1": [{"name": "v0.18.0rc1", "manifest_digest": "d"}]}
        envs = {"v0.23.0rc1": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.1"],
                "v0.18.0rc1": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.1"]}
        reqs = {"v0.23.0rc1": {"torch": "2.10.0", "pta": "2.10.0.post2"}}
        rows = self._build(groups, envs, reqs)
        self.assertEqual(rows["v0.23.0rc1"]["pytorch-ascend"], "2.10.0.post2")
        self.assertEqual(rows["v0.23.0rc1"]["pytorch"], "2.10.0")  # torch 同行提取
        self.assertIn("requirements", rows["v0.23.0rc1"]["source"])
        self.assertEqual(rows["v0.18.0rc1"]["pytorch-ascend"], "")  # 无 requirements 留空

    def test_torch_derived_from_pta_base(self):
        # requirements 无显式 torch 行 -> 由 torch-npu 基础版本推导（配套发布）
        groups = {"v0.20.0": [{"name": "v0.20.0", "manifest_digest": "d"}]}
        envs = {"v0.20.0": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.0.0"]}
        reqs = {"v0.20.0": {"torch": "", "pta": "2.10.0.post4"}}
        rows = self._build(groups, envs, reqs)
        self.assertEqual(rows["v0.20.0"]["pytorch-ascend"], "2.10.0.post4")
        self.assertEqual(rows["v0.20.0"]["pytorch"], "2.10.0")

    def test_0day_pta_via_vllm_version(self):
        groups = {"deepseekv4-flash-0731": [{"name": "deepseekv4-flash-0731", "manifest_digest": "d"}],
                  "v0.26.0": [{"name": "v0.26.0", "manifest_digest": "d"}]}
        envs = {"deepseekv4-flash-0731": ["VLLM_TAG=v0.26.0"],
                "v0.26.0": ["VLLM_TAG=v0.26.0"]}
        reqs = {"v0.26.0": {"torch": "2.11.0", "pta": "2.7.0.post1"}}
        rows = self._build(groups, envs, reqs)
        m0 = rows["deepseekv4-flash-0731"]
        self.assertEqual(m0["pytorch-ascend"], "2.7.0.post1")  # 参考 v0.26.0 的 PTA
        self.assertEqual(m0["pytorch"], "2.11.0")              # torch 同路径回退
        self.assertIn("0day", m0["source"])

    def test_0day_pta_series_fallback(self):
        # 0day 引用的 vllm 版本无同名 tag（bailing 0.19.0 实况）-> 同 minor 系列回退
        groups = {"bailing-flash-arm": [{"name": "bailing-flash-arm", "manifest_digest": "d"}],
                  "v0.19.1rc1": [{"name": "v0.19.1rc1", "manifest_digest": "d"}]}
        envs = {"bailing-flash-arm": ["VLLM_TAG=v0.19.0"],
                "v0.19.1rc1": ["VLLM_TAG=v0.19.1"]}
        reqs = {"v0.19.1rc1": {"torch": "2.9.0", "pta": "2.9.0"}}
        rows = self._build(groups, envs, reqs)
        m0 = rows["bailing-flash-arm"]
        self.assertEqual(m0["pytorch-ascend"], "2.9.0")  # 0.19.0 -> 0.19.1rc1
        self.assertEqual(m0["pytorch"], "2.9.0")
        self.assertIn("同系列", m0["source"])

    def test_0day_pta_unreleased_stays_empty(self):
        # 0day 引用未发布版本（DeepSeekV4-flash 0.25.1 实况，无任何 0.25.x）-> 留空人工
        groups = {"deepseekv4-flash-0731": [{"name": "deepseekv4-flash-0731", "manifest_digest": "d"}],
                  "v0.23.0": [{"name": "v0.23.0", "manifest_digest": "d"}]}
        envs = {"deepseekv4-flash-0731": ["VLLM_TAG=v0.25.1"],
                "v0.23.0": ["VLLM_TAG=v0.23.0"]}
        reqs = {"v0.23.0": {"torch": "2.10.0", "pta": "2.10.0.post4"}}
        rows = self._build(groups, envs, reqs)
        m0 = rows["deepseekv4-flash-0731"]
        self.assertEqual(m0["pytorch-ascend"], "")  # 不跨 minor 猜（0.23 -> 0.25 不可靠）
        self.assertEqual(m0["pytorch"], "")

    def test_0day_no_vllm_hit_kept_empty(self):
        groups = {"glm5": [{"name": "glm5", "manifest_digest": "d"}]}
        envs = {"glm5": ["SOC_VERSION=ascend910b1"]}  # 无 VLLM_TAG
        rows = self._build(groups, envs, {})
        self.assertEqual(rows["glm5"]["pytorch-ascend"], "")  # 无命中留空


def _make_layer_tar(members, gz=True):
    """内存构造层 tar（可选 gzip）——不触网。"""
    import gzip
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz" if gz else "w") as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _build_info_tar(bi, path="usr/share/vllm-ascend/build-info.json", gz=True):
    return _make_layer_tar([(path, json.dumps(bi).encode("utf-8"))], gz=gz)


class _LayerResp:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.content = content

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _BuildInfoSession:
    """假 registry session：manifest list -> amd64 manifest -> config -> layer blobs。"""

    def __init__(self, history, layers, layer_blobs, config_digest="sha256:cfg"):
        self.history = history
        self.layers = layers
        self.layer_blobs = layer_blobs
        self.config_digest = config_digest
        self.urls = []

    def get(self, url, headers=None, timeout=None, **kw):
        self.urls.append(url)
        if "/manifest/" in url and not url.endswith("/manifest/sha256:sub"):
            return _LayerResp(payload={"manifest_data": json.dumps({
                "manifests": [{"digest": "sha256:sub",
                               "platform": {"architecture": "amd64"}}]})})
        if url.endswith("/manifest/sha256:sub"):
            return _LayerResp(payload={"manifest_data": json.dumps({
                "config": {"digest": self.config_digest},
                "layers": self.layers})})
        if url.endswith(f"/blobs/{self.config_digest}"):
            return _LayerResp(payload={"config": {"Env": []}, "history": self.history})
        for digest, blob in self.layer_blobs.items():
            if url.endswith(f"/blobs/{digest}"):
                if isinstance(blob, Exception):
                    raise blob
                return _LayerResp(content=blob)
        raise AssertionError(f"意外 URL: {url}")


class TestExtractBuildInfo(unittest.TestCase):
    """build-info（schema v2）解析：canonical 映射、+local 规范化、not found 诚实缺失。"""

    BI = {
        "schema_version": 2,
        "build": {"dockerfile": "Dockerfile.a5"},
        "architecture": "x86_64",
        "components": {
            "cann": {"version": "9.3.0.P253"},
            "vllm": {"version": "0.35.0+empty", "commit_sha": "4cc0dd4c" + "0" * 32},
            "vllm_ascend": {"version": "0.35.0rc1", "commit_sha": "4ec48886" + "0" * 32},
            "torch": {"version": "2.13.0+cpu"},
            "framework_pt_adapter": {"version": "2.13.0.post1+dev20261216"},
            "triton_ascend": {"version": "3.6.0+dev20261215"},
            "mooncake": {"version": "0.3.14.post1"},
            "memfabric": {"version": "1.3.1"},
            "deep_gemm_ascend": {"version": "not found"},
            "flash_attn_npu": {"version": "unknown"},
            "deep_ep_ascend": {"version": ""},
        },
    }

    def test_canonical_and_normalization(self):
        out = bm.extract_build_info(self.BI)
        comps = out["components"]
        self.assertEqual(out["platform"], "a5")
        self.assertEqual(out["dockerfile"], "Dockerfile.a5")
        # +local 去掉，raw_version 保留
        self.assertEqual(comps["vllm"]["version"], "0.35.0")
        self.assertEqual(comps["vllm"]["raw_version"], "0.35.0+empty")
        self.assertEqual(comps["vllm"]["commit_sha"], "4cc0dd4c" + "0" * 32)
        self.assertEqual(comps["torch"]["version"], "2.13.0")
        self.assertEqual(comps["torch"]["raw_version"], "2.13.0+cpu")
        # framework_pt_adapter -> torch_npu；post 核心保留
        self.assertEqual(comps["torch_npu"]["version"], "2.13.0.post1")
        self.assertEqual(comps["torch_npu"]["raw_version"], "2.13.0.post1+dev20261216")
        self.assertEqual(comps["triton_ascend"]["version"], "3.6.0")
        self.assertEqual(comps["triton_ascend"]["raw_version"], "3.6.0+dev20261215")
        self.assertEqual(comps["vllm_ascend"]["version"], "0.35.0rc1")
        self.assertEqual(comps["cann"]["version"], "9.3.0.P253")   # CANN 后缀保留
        self.assertEqual(comps["mooncake"]["version"], "0.3.14.post1")
        self.assertEqual(comps["memfabric"]["version"], "1.3.1")
        self.assertNotIn("framework_pt_adapter", comps)

    def test_not_found_and_empty_are_missing_not_written(self):
        out = bm.extract_build_info(self.BI)
        for key in ("deep_gemm_ascend", "flash_attn_npu", "deep_ep_ascend"):
            self.assertNotIn(key, out["components"])
            self.assertIn(key, out["missing"])
        self.assertNotIn("vllm", out["missing"])

    def test_idempotent_on_extracted_result(self):
        once = bm.extract_build_info(self.BI)
        twice = bm.extract_build_info(once)
        self.assertEqual(twice, once)

    def test_empty_or_invalid(self):
        for bad in (None, {}, [], "x"):
            out = bm.extract_build_info(bad)
            self.assertEqual(out, {"components": {}, "missing": [],
                                   "platform": "", "dockerfile": ""})

    def test_platform_from_dockerfile(self):
        cases = {
            "Dockerfile": "a2",
            "Dockerfile.openEuler": "a2-openeuler",
            "Dockerfile.a3": "a3",
            "Dockerfile.a3.openEuler": "a3-openeuler",
            "Dockerfile.a5": "a5",
            "Dockerfile.a5.openEuler": "a5-openeuler",
            "Dockerfile.310p": "310p",
            "Dockerfile.310p.openEuler": "310p-openeuler",
            "Dockerfile.nightly.a5": "a5",
            "custom/Dockerfile.a3": "a3",
        }
        for df, platform in cases.items():
            self.assertEqual(bm.platform_from_dockerfile(df), platform, df)
        self.assertEqual(bm.platform_from_dockerfile(""), "")
        self.assertEqual(bm.platform_from_dockerfile("Dockerfile.unknown"), "")

    def test_platform_from_tag(self):
        cases = {
            "v0.35.0rc1": "a2",
            "v0.35.0rc1-a3": "a3",
            "v0.35.0rc1-a3-openeuler": "a3-openeuler",
            "v0.35.0rc1-a5-openeuler": "a5-openeuler",
            "v0.35.0rc1-310p": "310p",
            "v0.11.0rc0-a3-openeuler-deepseek-v3.2-exp": "a3-openeuler",
        }
        for tag, platform in cases.items():
            self.assertEqual(bm.platform_from_tag(tag), platform, tag)


class TestLocateBuildInfoLayers(unittest.TestCase):
    """层定位：history collect.py 优先；回退从末尾扫描 size<5MB 的小层。"""

    LAYERS = ["sha256:big", "sha256:collect", "sha256:small"]
    SIZES = [10 * 1024 * 1024, 200, 1000]

    def test_collect_py_index_skips_empty_layers(self):
        history = [
            {"created_by": "RUN x", "empty_layer": False},
            {"created_by": "ENV PATH=/usr/bin", "empty_layer": True},
            {"created_by": "RUN /bin/bash -c python collect.py Dockerfile.a3",
             "empty_layer": False},
        ]
        cand = bm._locate_build_info_layers(history, self.LAYERS, self.SIZES)
        self.assertEqual(cand[0], 1)   # 第二个非空层 = layers[1]
        self.assertEqual(set(cand), {1, 2})  # 小层扫描补充 layers[2]
        self.assertNotIn(0, cand)      # 10MB 大层不扫描

    def test_fallback_scan_from_end_only_small(self):
        history = [{"created_by": "RUN x", "empty_layer": False}]
        cand = bm._locate_build_info_layers(history, self.LAYERS, self.SIZES)
        self.assertEqual(cand, [2, 1])   # 从末尾向前；大层 0 跳过

    def test_unknown_sizes_are_candidates(self):
        history = []
        cand = bm._locate_build_info_layers(history, ["sha256:a", "sha256:b"], [])
        self.assertEqual(cand, [1, 0])

    def test_no_layers(self):
        self.assertEqual(bm._locate_build_info_layers([], [], []), [])


class TestFetchBuildInfo(unittest.TestCase):
    """build-info 抓取：collect.py 定位 / 小层扫描 / 缓存 / refresh / 失败不缓存。"""

    DIGEST = "sha256:" + "a" * 64
    BI = {"schema_version": 2, "build": {"dockerfile": "Dockerfile.a5"},
          "components": {"cann": {"version": "9.3.0.P253"}}}
    BI2 = {"schema_version": 2, "build": {"dockerfile": "Dockerfile.a5"},
           "components": {"cann": {"version": "9.3.0.P254"}}}
    LAYERS = [
        {"digest": "sha256:big", "size": 10 * 1024 * 1024},
        {"digest": "sha256:small", "size": 1000},
        {"digest": "sha256:last", "size": 5000},
    ]
    COLLECT_HISTORY = [
        {"created_by": "RUN x", "empty_layer": False},
        {"created_by": "ENV PATH=/usr/bin", "empty_layer": True},
        {"created_by": "RUN |1 /bin/bash -c python3 tools/image_versions/collect.py Dockerfile.a5",
         "empty_layer": False},
    ]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _call(self, history, blobs, digest=None, refresh=False, cfg=None, max_retries=0):
        sess = _BuildInfoSession(history, self.LAYERS, blobs)
        with mock.patch("vllm_kb.net.get_session", return_value=sess), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=self.cache_dir), \
                mock.patch("time.sleep"):
            bi = bm.fetch_build_info(
                {"name": "v0.35.0rc1-a5", "manifest_digest": digest or self.DIGEST},
                "T", refresh=refresh, max_retries=max_retries, cfg=cfg)
        return bi, sess

    def test_collect_layer_fetch_and_cache(self):
        blobs = {"sha256:small": _build_info_tar(self.BI)}
        bi, sess = self._call(self.COLLECT_HISTORY, blobs)
        self.assertEqual(bi, self.BI)
        self.assertTrue(any(u.endswith("/blobs/sha256:small") for u in sess.urls))
        self.assertFalse(any(u.endswith("/blobs/sha256:big") for u in sess.urls))
        cache = json.loads((self.cache_dir / "build_info.json").read_text(encoding="utf-8"))
        self.assertEqual(cache[self.DIGEST], self.BI)
        # 二次命中缓存：零网络
        sess2 = _BuildInfoSession(self.COLLECT_HISTORY, self.LAYERS, blobs)
        with mock.patch("vllm_kb.net.get_session", return_value=sess2), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=self.cache_dir):
            bi2 = bm.fetch_build_info(
                {"name": "v0.35.0rc1-a5", "manifest_digest": self.DIGEST}, "T")
        self.assertEqual(bi2, self.BI)
        self.assertEqual(sess2.urls, [])

    def test_refresh_forces_refetch_and_updates_cache(self):
        self._call(self.COLLECT_HISTORY, {"sha256:small": _build_info_tar(self.BI)})
        bi, sess = self._call(self.COLLECT_HISTORY,
                              {"sha256:small": _build_info_tar(self.BI2)}, refresh=True)
        self.assertEqual(bi["components"]["cann"]["version"], "9.3.0.P254")
        self.assertTrue(any(u.endswith("/blobs/sha256:small") for u in sess.urls))
        cache = json.loads((self.cache_dir / "build_info.json").read_text(encoding="utf-8"))
        self.assertEqual(cache[self.DIGEST]["components"]["cann"]["version"], "9.3.0.P254")

    def test_small_layer_scan_when_no_collect_py(self):
        history = [{"created_by": "RUN x", "empty_layer": False}]
        blobs = {"sha256:last": b"not a tar", "sha256:small": _build_info_tar(self.BI)}
        bi, sess = self._call(history, blobs, digest="sha256:" + "b" * 64)
        self.assertEqual(bi, self.BI)
        self.assertTrue(any(u.endswith("/blobs/sha256:last") for u in sess.urls))
        self.assertTrue(any(u.endswith("/blobs/sha256:small") for u in sess.urls))
        self.assertFalse(any(u.endswith("/blobs/sha256:big") for u in sess.urls))

    def test_cfg_reuse_skips_manifest_and_config(self):
        cfg = {"env": [], "history": self.COLLECT_HISTORY,
               "layers": ["sha256:big", "sha256:small", "sha256:last"],
               "layer_sizes": [10 * 1024 * 1024, 1000, 5000]}
        bi, sess = self._call(self.COLLECT_HISTORY,
                              {"sha256:small": _build_info_tar(self.BI)}, cfg=cfg)
        self.assertEqual(bi, self.BI)
        self.assertFalse(any("/manifest/" in u or "/blobs/sha256:cfg" in u
                             for u in sess.urls))
        self.assertTrue(any(u.endswith("/blobs/sha256:small") for u in sess.urls))

    def test_cfg_embedded_build_info_compat(self):
        cfg = {"env": [], "history": [], "layers": [], "build_info": self.BI}
        bi, sess = self._call([], {}, cfg=cfg)
        self.assertEqual(bi, self.BI)
        self.assertEqual(sess.urls, [])

    def test_layer_without_build_info_returns_none_not_cached(self):
        history = [{"created_by": "RUN x", "empty_layer": False}]
        blobs = {"sha256:last": b"not a tar",
                 "sha256:small": _make_layer_tar([("usr/share/other.txt", b"x")])}
        bi, _ = self._call(history, blobs, digest="sha256:" + "e" * 64)
        self.assertIsNone(bi)
        self.assertFalse((self.cache_dir / "build_info.json").exists())

    def test_failure_not_cached_and_does_not_overwrite_old(self):
        class FailSession:
            def get(self, *a, **k):
                raise RuntimeError("network down")

        with mock.patch("vllm_kb.net.get_session", return_value=FailSession()), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=self.cache_dir), \
                mock.patch("time.sleep"):
            bi = bm.fetch_build_info(
                {"name": "x", "manifest_digest": "sha256:" + "c" * 64}, "T",
                max_retries=0)
        self.assertIsNone(bi)
        self.assertFalse((self.cache_dir / "build_info.json").exists())

        old = {"schema_version": 2, "components": {"cann": {"version": "9.3.0.P250"}}}
        (self.cache_dir / "build_info.json").write_text(
            json.dumps({self.DIGEST: old}), encoding="utf-8")
        with mock.patch("vllm_kb.net.get_session", return_value=FailSession()), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=self.cache_dir), \
                mock.patch("time.sleep"):
            bi2 = bm.fetch_build_info(
                {"name": "x", "manifest_digest": self.DIGEST}, "T",
                refresh=True, max_retries=0)
        self.assertIsNone(bi2)
        cache = json.loads((self.cache_dir / "build_info.json").read_text(encoding="utf-8"))
        self.assertEqual(cache[self.DIGEST], old)   # 失败不覆盖旧值

    def test_layer_401_refreshes_token(self):
        bi = self.BI
        blob = _build_info_tar(bi)
        history = self.COLLECT_HISTORY
        layers = self.LAYERS

        class S(_BuildInfoSession):
            def __init__(self):
                super().__init__(history, layers, {})
                self.auth = []
                self.layer_calls = 0

            def get(self, url, headers=None, timeout=None, **kw):
                self.auth.append((headers or {}).get("Authorization"))
                if url.endswith("/blobs/sha256:small"):
                    self.layer_calls += 1
                    if self.layer_calls == 1:
                        return _LayerResp(401)
                    return _LayerResp(content=blob)
                return super().get(url, headers=headers, timeout=timeout, **kw)

        sess = S()
        with mock.patch("vllm_kb.net.get_session", return_value=sess), \
                mock.patch("build_companion_matrix.default_cache_dir",
                           return_value=self.cache_dir), \
                mock.patch("build_companion_matrix.get_quay_token",
                           return_value="newtok"), \
                mock.patch("time.sleep"):
            out = bm.fetch_build_info(
                {"name": "x", "manifest_digest": "sha256:" + "d" * 64}, "oldtok",
                max_retries=0)
        self.assertEqual(out, bi)
        self.assertEqual(sess.layer_calls, 2)
        self.assertIn("Bearer newtok", sess.auth)

    def test_plain_tar_and_missing_file(self):
        self.assertEqual(bm._extract_build_info_from_tar(
            _build_info_tar(self.BI, gz=False)), self.BI)
        self.assertIsNone(bm._extract_build_info_from_tar(
            _make_layer_tar([("usr/share/other.txt", b"x")])))
        self.assertIsNone(bm._extract_build_info_from_tar(b""))


class TestBuildRowsBuildInfo(unittest.TestCase):
    """build_rows 接入 build-info：唯一证据、多平台 platforms、旧镜像回退与 mooncake。"""

    DIGEST = "sha256:" + "1" * 64
    BI_A5 = {
        "schema_version": 2, "build": {"dockerfile": "Dockerfile.a5"},
        "components": {
            "cann": {"version": "9.3.0.P253"},
            "vllm": {"version": "0.35.0+empty", "commit_sha": "a" * 40},
            "vllm_ascend": {"version": "0.35.0rc1"},
            "torch": {"version": "2.13.0+cpu"},
            "framework_pt_adapter": {"version": "2.13.0.post1+dev20261216"},
            "triton_ascend": {"version": "3.6.0+dev20261215"},
            "mooncake": {"version": "0.3.14.post1"},
            "memfabric": {"version": "1.3.1"},
            "deep_gemm_ascend": {"version": "1.2.3"},
        },
    }
    BI_A3 = {
        "schema_version": 2, "build": {"dockerfile": "Dockerfile.a3"},
        "components": {
            "cann": {"version": "9.3.0.P253"},
            "vllm": {"version": "0.35.0+empty", "commit_sha": "a" * 40},
            "vllm_ascend": {"version": "0.35.0rc1"},
            "torch": {"version": "2.13.0+cpu"},
            "framework_pt_adapter": {"version": "2.13.0.post1+dev20261216"},
            "mooncake": {"version": "0.3.14.post1"},
            "memfabric": {"version": "1.3.1"},
            "flash_attn_npu": {"version": "not found"},
        },
    }
    BI_A2 = {
        "schema_version": 2, "build": {"dockerfile": "Dockerfile"},
        "components": {
            "cann": {"version": "9.3.0.P253"},
            "vllm": {"version": "0.35.0+empty", "commit_sha": "a" * 40},
            "vllm_ascend": {"version": "0.35.0rc1"},
            "torch": {"version": "2.13.0+cpu"},
            "framework_pt_adapter": {"version": "2.13.0.post1+dev20261216"},
            "mooncake": {"version": "0.3.14.post1"},
            "memfabric": {"version": "1.3.1"},
        },
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _tag(self, name, digest="sha256:" + "1" * 64):
        return {"name": name, "manifest_digest": digest,
                "last_modified": "Mon, 27 Jul 2026 15:39:42 -0000"}

    def _build(self, groups, cfg, bis, releases=None, req=None):
        if callable(cfg):
            cfg_side = cfg
        else:
            cfg_side = lambda t, tk, **k: cfg
        if callable(bis):
            bi_side = bis
        else:
            bi_side = lambda t, tk, **k: bis.get(t["name"])
        req = req or {"torch": "", "torch_npu": "", "src": ""}
        with mock.patch("build_companion_matrix.default_cache_dir",
                        return_value=self.cache_dir), \
                mock.patch("build_companion_matrix.fetch_image_config",
                           side_effect=cfg_side), \
                mock.patch("build_companion_matrix.fetch_build_info",
                           side_effect=bi_side), \
                mock.patch("build_companion_matrix.fetch_pta_from_requirements",
                           return_value=req), \
                mock.patch("build_companion_matrix.resolve_tag_commits",
                           return_value={}):
            return bm.build_rows(groups, releases or {}, "T")

    def test_build_info_row_uses_only_build_info(self):
        groups = {"v0.35.0rc1": [self._tag("v0.35.0rc1-a5")]}
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.0.0",
                       "VLLM_TAG=v0.1.0"],
               "history": [{"created_by": "ARG VLLM_TAG=v0.1.0", "empty_layer": True}],
               "layers": [], "layer_sizes": []}
        rows = self._build(groups, cfg, {"v0.35.0rc1-a5": self.BI_A5})
        r = rows[0]
        self.assertEqual(r["vllm-ascend"], "v0.35.0rc1")
        self.assertEqual(r["cann"], "9.3.0.P253")       # 不取 env 的 8.0.0
        self.assertEqual(r["vllm"], "0.35.0")            # 不取 env 的 0.1.0
        self.assertEqual(r["pytorch"], "2.13.0")
        self.assertEqual(r["pytorch-ascend"], "2.13.0.post1")
        self.assertEqual(r["source"], "自动(build-info)")
        self.assertEqual(r["evidence"], ["build-info"])
        self.assertEqual(r["platform"], "a5")
        self.assertEqual(r["tag"], "v0.35.0rc1-a5")
        self.assertEqual(r["components"]["torch_npu"]["version"], "2.13.0.post1")
        self.assertEqual(r["components"]["torch_npu"]["raw_version"],
                         "2.13.0.post1+dev20261216")
        self.assertEqual(r["components"]["mooncake"]["version"], "0.3.14.post1")
        self.assertEqual(r["components"]["deep_gemm_ascend"]["version"], "1.2.3")
        self.assertEqual(r["vllm_commit"], "a" * 40)
        self.assertEqual(r["image_digest"], self.DIGEST)
        self.assertIn("platforms", r)
        self.assertEqual(r["platforms"]["a5"]["tag"], "v0.35.0rc1-a5")
        self.assertEqual(r["platforms"]["a5"]["dockerfile"], "Dockerfile.a5")
        self.assertEqual(r["platforms"]["a5"]["image_created"], "2026-07-27T15:39:42Z")

    def test_build_info_missing_is_not_backfilled(self):
        bi = {
            "schema_version": 2, "build": {"dockerfile": "Dockerfile.a3"},
            "components": {
                "cann": {"version": "not found"},
                "vllm": {"version": "0.35.0+empty"},
                "torch": {"version": "unknown"},
                "framework_pt_adapter": {"version": ""},
                "mooncake": {"version": "not found"},
            },
        }
        groups = {"v0.35.0rc1": [self._tag("v0.35.0rc1-a3")]}
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.0.0",
                       "VLLM_TAG=v0.1.0"],
               "history": [{"created_by": "ARG VLLM_TAG=v0.1.0", "empty_layer": True}],
               "layers": [], "layer_sizes": []}
        rows = self._build(
            groups, cfg, {"v0.35.0rc1-a3": bi},
            releases={"v0.35.0rc1": "aligns with upstream vLLM v0.99.0"},
            req={"torch": "9.9.9", "torch_npu": "9.9.9.post1", "src": "requirements(测试)"})
        r = rows[0]
        self.assertEqual(r["cann"], "")                 # 不回退 env
        self.assertEqual(r["pytorch"], "")              # 不回退 requirements
        self.assertEqual(r["pytorch-ascend"], "")
        self.assertEqual(r["vllm"], "0.35.0")           # build-info 有就用 build-info
        self.assertEqual(r["source"], "自动(build-info)")
        self.assertEqual(r["evidence"], ["build-info"])
        self.assertNotIn("cann", r["components"])
        self.assertNotIn("torch", r["components"])
        self.assertIn("cann", r["platforms"]["a3"]["missing"])
        self.assertIn("torch", r["platforms"]["a3"]["missing"])
        self.assertIn("torch_npu", r["platforms"]["a3"]["missing"])

    def test_multi_platform_platforms_no_cross_fill(self):
        groups = {"v0.35.0rc1": [
            self._tag("v0.35.0rc1", "sha256:" + "1" * 64),
            self._tag("v0.35.0rc1-a3", "sha256:" + "2" * 64),
            self._tag("v0.35.0rc1-a5", "sha256:" + "3" * 64),
        ]}
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.0.0"],
               "history": [], "layers": [], "layer_sizes": []}
        bis = {"v0.35.0rc1": self.BI_A2,
               "v0.35.0rc1-a3": self.BI_A3,
               "v0.35.0rc1-a5": self.BI_A5}
        r = self._build(groups, cfg, bis)[0]
        # 聚合行沿用代表 tag（无后缀）的 build-info
        self.assertEqual(r["platform"], "a2")
        self.assertEqual(r["tag"], "v0.35.0rc1")
        self.assertNotIn("deep_gemm_ascend", r["components"])
        # platforms 覆盖每个 tag；平台专属项不互相覆盖/回填
        self.assertEqual(set(r["platforms"]), {"a2", "a3", "a5"})
        self.assertEqual(r["platforms"]["a2"]["tag"], "v0.35.0rc1")
        self.assertEqual(r["platforms"]["a3"]["tag"], "v0.35.0rc1-a3")
        self.assertEqual(r["platforms"]["a5"]["tag"], "v0.35.0rc1-a5")
        self.assertEqual(r["platforms"]["a5"]["components"]["deep_gemm_ascend"]["version"],
                         "1.2.3")
        self.assertNotIn("deep_gemm_ascend", r["platforms"]["a3"]["components"])
        self.assertNotIn("deep_gemm_ascend", r["platforms"]["a2"]["components"])
        self.assertNotIn("flash_attn_npu", r["platforms"]["a3"]["components"])
        self.assertIn("flash_attn_npu", r["platforms"]["a3"]["missing"])
        self.assertNotIn("flash_attn_npu", r["platforms"]["a5"]["components"])

    def test_multi_platform_missing_build_info_marked(self):
        groups = {"v0.35.0rc1": [
            self._tag("v0.35.0rc1", "sha256:" + "1" * 64),
            self._tag("v0.35.0rc1-a3", "sha256:" + "2" * 64),
            self._tag("v0.35.0rc1-a5", "sha256:" + "3" * 64),
        ]}
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.0.0"],
               "history": [], "layers": [], "layer_sizes": []}
        r = self._build(groups, cfg, {"v0.35.0rc1-a5": self.BI_A5})[0]
        # 代表 tag 无 build-info：聚合行走旧回退
        self.assertEqual(r["cann"], "8.0.0")
        self.assertIn("镜像env", r["source"])
        # platforms 仍覆盖每个 tag；无 build-info 的标缺失，不拿 a5 的组件回填
        self.assertEqual(set(r["platforms"]), {"a2", "a3", "a5"})
        for key in ("a2", "a3"):
            self.assertEqual(r["platforms"][key]["components"], {})
            self.assertEqual(r["platforms"][key]["missing"], ["build-info"])
            self.assertEqual(r["platforms"][key]["dockerfile"], "")
        self.assertEqual(r["platforms"]["a5"]["components"]["deep_gemm_ascend"]["version"],
                         "1.2.3")

    def test_old_image_fallback_unchanged_with_evidence(self):
        groups = {"v0.23.0": [self._tag("v0.23.0")]}
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.1.0"],
               "history": [{"created_by": "ARG VLLM_TAG=v0.23.0", "empty_layer": True}],
               "layers": [], "layer_sizes": []}
        rows = self._build(
            groups, cfg, {},
            releases={"v0.23.0": "aligns with upstream vLLM v0.23.0"},
            req={"torch": "2.10.0", "torch_npu": "2.10.0.post4",
                 "src": "requirements(本地快照)"})
        r = rows[0]
        self.assertEqual(r["cann"], "9.1.0")
        self.assertEqual(r["vllm"], "0.23.0")
        self.assertEqual(r["pytorch"], "2.10.0")
        self.assertEqual(r["pytorch-ascend"], "2.10.0.post4")
        self.assertIn("镜像env", r["source"])
        self.assertIn("镜像buildkit(VLLM_TAG)", r["source"])
        self.assertIn("requirements", r["source"])
        self.assertEqual(r["evidence"], ["image history", "env", "requirements"])
        self.assertNotIn("platforms", r)
        self.assertNotIn("components", r)

    def test_old_multi_platform_no_build_info_marks_missing(self):
        groups = {"v0.18.0": [
            self._tag("v0.18.0", "sha256:" + "1" * 64),
            self._tag("v0.18.0-a3", "sha256:" + "2" * 64),
        ]}
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.1"],
               "history": [], "layers": [], "layer_sizes": []}
        r = self._build(groups, cfg, {})[0]
        self.assertEqual(r["cann"], "8.5.1")          # 旧回退仍生效
        self.assertEqual(set(r["platforms"]), {"a2", "a3"})
        for key in ("a2", "a3"):
            self.assertEqual(r["platforms"][key]["components"], {})
            self.assertEqual(r["platforms"][key]["missing"], ["build-info"])
            self.assertEqual(r["platforms"][key]["dockerfile"], "")
        self.assertEqual(r["platforms"]["a2"]["tag"], "v0.18.0")
        self.assertEqual(r["platforms"]["a3"]["tag"], "v0.18.0-a3")

    def test_old_image_mooncake_source_from_history(self):
        groups = {"v0.18.0": [self._tag("v0.18.0")]}
        history = [
            {"created_by": 'ARG MOONCAKE_TAG="v0.3.9"', "empty_layer": True},
            {"created_by": "RUN |2 MOONCAKE_TAG=v0.3.9 /bin/bash -c git clone --depth 1 "
                           "--branch ${MOONCAKE_TAG} https://github.com/kvcache-ai/Mooncake "
                           "/vllm-workspace/Mooncake && cd /vllm-workspace/Mooncake && "
                           "cmake .. -DUSE_ASCEND_DIRECT=ON", "empty_layer": False},
        ]
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.1"],
               "history": history, "layers": [], "layer_sizes": []}
        rows = self._build(groups, cfg, {},
                           releases={"v0.18.0": "aligns with upstream vLLM v0.18.0"})
        r = rows[0]
        self.assertEqual(r["components"]["mooncake"]["version"], "v0.3.9")
        self.assertEqual(r["components"]["mooncake"]["raw_version"], "v0.3.9")
        self.assertEqual(r["install_method"], "source")
        self.assertEqual(r["source_url"], "https://github.com/kvcache-ai/Mooncake")
        self.assertIn("image history", r["evidence"])
        self.assertEqual(r["vllm"], "0.18.0")

    def test_old_image_mooncake_pip_from_history(self):
        groups = {"v0.23.0": [self._tag("v0.23.0")]}
        history = [
            {"created_by": "ARG MOONCAKE_TAG=0.3.11.post1", "empty_layer": True},
            {"created_by": "RUN |2 MOONCAKE_TAG=0.3.11.post1 /bin/bash -c python3 -m pip "
                           "install mooncake-transfer-engine-npu==${MOONCAKE_TAG} "
                           "--extra-index-url https://mirrors.aliyun.com/pypi/web/simple",
             "empty_layer": False},
        ]
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.1.0"],
               "history": history, "layers": [], "layer_sizes": []}
        r = self._build(groups, cfg, {})[0]
        self.assertEqual(r["components"]["mooncake"]["version"], "0.3.11.post1")
        self.assertEqual(r["install_method"], "pip")
        self.assertNotIn("source_url", r)

    def test_old_image_no_mooncake_not_fabricated(self):
        groups = {"v0.9.0-dsv3.2": [self._tag("v0.9.0-dsv3.2")]}
        history = [{"created_by": "RUN if [ -f ./mooncake*.whl ]; then pip install "
                                  "./mooncake*.whl; fi", "empty_layer": False}]
        cfg = {"env": [], "history": history, "layers": [], "layer_sizes": []}
        r = self._build(groups, cfg, {})[0]
        self.assertNotIn("components", r)
        self.assertNotIn("install_method", r)
        self.assertNotIn("source_url", r)

    def test_mooncake_survives_config_cache(self):
        groups = {"v0.18.0": [self._tag("v0.18.0", "sha256:" + "a" * 64)]}
        history = [
            {"created_by": 'ARG MOONCAKE_TAG="v0.3.9"', "empty_layer": True},
            {"created_by": "RUN git clone --branch ${MOONCAKE_TAG} "
                           "https://github.com/kvcache-ai/Mooncake /m", "empty_layer": False},
        ]
        cfg = {"env": ["ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.1"],
               "history": history, "layers": [], "layer_sizes": []}
        r1 = self._build(groups, cfg, {})[0]
        self.assertEqual(r1["components"]["mooncake"]["version"], "v0.3.9")
        # 第二轮：config 缓存命中，不再拉镜像 config；mooncake 仍从缓存 history 提取
        with mock.patch("build_companion_matrix.default_cache_dir",
                        return_value=self.cache_dir), \
                mock.patch("build_companion_matrix.fetch_image_config",
                           side_effect=AssertionError("config 缓存命中不应探测")), \
                mock.patch("build_companion_matrix.fetch_build_info",
                           side_effect=AssertionError("无 layers 不应补拉 build-info")), \
                mock.patch("build_companion_matrix.fetch_pta_from_requirements",
                           return_value={"torch": "", "torch_npu": "", "src": ""}), \
                mock.patch("build_companion_matrix.resolve_tag_commits",
                           return_value={}):
            r2 = bm.build_rows(groups, {}, "T")[0]
        self.assertEqual(r2["cann"], "8.5.1")
        self.assertEqual(r2["components"]["mooncake"]["version"], "v0.3.9")
        self.assertEqual(r2["install_method"], "source")

    def test_merge_preserves_build_info_fields(self):
        auto = [{
            "vllm-ascend": "v0.35.0rc1", "vllm": "0.35.0", "cann": "9.3.0.P253",
            "pytorch": "2.13.0", "pytorch-ascend": "2.13.0.post1", "npu-driver": "",
            "source": "自动(build-info)", "evidence": ["build-info"],
            "platform": "a3", "tag": "v0.35.0rc1-a3",
            "components": {"cann": {"version": "9.3.0.P253"}},
            "platforms": {"a3": {"tag": "v0.35.0rc1-a3", "components": {}}},
        }]
        manual = [{
            "vllm-ascend": "v0.35.0rc1", "vllm": "0.35.0-manual", "cann": "",
            "pytorch": "", "pytorch-ascend": "", "npu-driver": "", "notes": "人工",
            "source": "人工",
        }]
        row = bm.merge_with_manual(auto, manual)[0]
        self.assertEqual(row["vllm"], "0.35.0-manual")       # 人工非空优先
        self.assertEqual(row["cann"], "9.3.0.P253")          # 自动补空
        self.assertEqual(row["components"], auto[0]["components"])
        self.assertEqual(row["platforms"], auto[0]["platforms"])
        self.assertEqual(row["evidence"], ["build-info"])
        self.assertEqual(row["platform"], "a3")
        self.assertEqual(row["tag"], "v0.35.0rc1-a3")

    def test_report_gaps_distinguishes_build_info_and_old(self):
        import contextlib
        import io

        rows = [
            {"vllm-ascend": "v0.35.0rc1", "vllm": "0.35.0", "cann": "9.3.0.P253",
             "pytorch": "", "pytorch-ascend": "", "source": "自动(build-info)",
             "evidence": ["build-info"], "components": {"cann": {"version": "9.3.0.P253"}}},
            {"vllm-ascend": "v0.18.0", "vllm": "0.18.0", "cann": "8.5.1",
             "pytorch": "", "pytorch-ascend": "", "source": "自动(cann=镜像env)",
             "evidence": ["env"]},
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            n = bm.report_gaps(rows)
        out = buf.getvalue()
        self.assertEqual(n, 2)
        self.assertIn("build-info 行 1", out)
        self.assertIn("旧镜像行 1", out)
        self.assertIn("build-info 明确 not found/缺失", out)
        self.assertIn("旧镜像无 build-info", out)

    def test_validate_build_info_versions_not_cleared(self):
        rows = [{
            "vllm-ascend": "v0.35.0rc1", "vllm": "0.35.0", "cann": "9.3.0.P253",
            "pytorch": "2.13.0", "pytorch-ascend": "2.13.0.post1", "npu-driver": "",
            "source": "自动(build-info)", "evidence": ["build-info"],
        }]
        self.assertEqual(bm.validate_version_fields(rows), 0)
        self.assertEqual(rows[0]["cann"], "9.3.0.P253")
        self.assertEqual(rows[0]["pytorch-ascend"], "2.13.0.post1")
        self.assertTrue(bm._VERSION_VALID_RE.match("9.3.0-beta.2"))
        self.assertTrue(bm._VERSION_VALID_RE.match("8.1.RC2"))
        self.assertFalse(bm._VERSION_VALID_RE.match("latest"))


class TestCompanionOverrides(unittest.TestCase):
    """config/companion_overrides.json：0day 分支镜像的人工补齐行。"""

    def test_apply_overrides_adds_and_merges_nonempty_fields(self):
        rows = [
            {"vllm-ascend": "v0.35.0rc1", "vllm": "0.35.0", "pytorch": "", "components": {}},
            {"vllm-ascend": "DeepSeekV4-flash-0731", "vllm": "0.25.1", "pytorch": ""},
        ]
        overrides = [
            {"vllm-ascend": "DeepSeekV4-flash-0731", "pytorch": "2.10.0",
             "pytorch-ascend": "2.10.0.post2", "components": {"torch": {"version": "2.10.0"}}},
            {"vllm-ascend": "new-0day", "vllm": "0.99.0", "pytorch": "9.9.9"},
        ]
        out = bm.apply_companion_overrides(rows, overrides)
        by = {r["vllm-ascend"]: r for r in out}
        self.assertEqual(by["DeepSeekV4-flash-0731"]["vllm"], "0.25.1", "原字段保留")
        self.assertEqual(by["DeepSeekV4-flash-0731"]["pytorch"], "2.10.0")
        self.assertEqual(by["DeepSeekV4-flash-0731"]["pytorch-ascend"], "2.10.0.post2")
        self.assertEqual(by["DeepSeekV4-flash-0731"]["components"]["torch"]["version"], "2.10.0")
        self.assertEqual(by["new-0day"]["vllm"], "0.99.0", "不存在的行追加")
        self.assertEqual(by["v0.35.0rc1"]["pytorch"], "", "无关行不改")

    def test_overrides_file_is_valid_json_and_has_deepseek_row(self):
        path = bm._overrides_path()
        self.assertTrue(path.exists(), f"缺少 {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = {r["vllm-ascend"]: r for r in data["rows"]}
        row = rows["DeepSeekV4-flash-0731"]
        self.assertEqual(row["pytorch"], "2.10.0")
        self.assertEqual(row["pytorch-ascend"], "2.10.0.post2")
        self.assertEqual(row["vllm_ascend_ref"], "releases/v0.25.1rc")
        self.assertEqual(row["vllm_ascend_commit"], "50e0ce60849a7b6fe6f94e1de085b6fc06e7006d")


if __name__ == "__main__":
    unittest.main()
