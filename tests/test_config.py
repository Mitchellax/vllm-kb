"""config.json 统一入口的加载与校验。"""
import json
import unittest
from pathlib import Path

from vllm_kb.config import AppConfig, PROJECT_ROOT


class TestConfig(unittest.TestCase):
    def test_load_default_config(self):
        # 部署配置冒烟：本机 config.json 存在时验证可加载且主源排序符合约定。
        # config.json 被 gitignore（含密钥）——fresh clone/CI 无此文件时跳过而非报错。
        cfg_path = PROJECT_ROOT / "config.json"
        if not cfg_path.exists():
            self.skipTest("config.json 不存在（fresh clone/CI）——部署配置冒烟仅在配置存在时运行")
        import os

        os.environ["EMBEDDING_API_KEY"] = "dummy-for-test"
        try:
            cfg = AppConfig.load(cfg_path)
            self.assertEqual(cfg.github, None)  # 已迁移为 sources 格式
            sources = cfg.effective_sources()
            by_id = {s.id: s for s in sources}
            self.assertIn("vllm", by_id)
            vllm = by_id["vllm"]
            self.assertEqual(vllm.type, "github")
            self.assertEqual(vllm.get("repo"), "vllm-project/vllm")
            self.assertEqual(vllm.get("issue_state"), "all")
            self.assertTrue(vllm.get("include_prs"))
            self.assertEqual(vllm.get("max_issues"), 0)  # 0 = 全量
            # vllm-ascend 已启用且排在前（优先完成，主知识库）
            asc = by_id["vllm-ascend"]
            self.assertEqual(asc.get("max_issues"), 0)
            self.assertEqual(sources[0].id, "vllm-ascend")
        finally:
            del os.environ["EMBEDDING_API_KEY"]

    def test_example_config_valid(self):
        # 示例配置也应能通过 pydantic 校验（运行时校验会因空 key 拒绝，这里只校验结构）
        data = json.loads((PROJECT_ROOT / "config.example.json").read_text(encoding="utf-8"))
        cfg = AppConfig.model_validate(data)
        self.assertEqual(cfg.embedding.provider, "openai_compatible")

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            AppConfig.load(PROJECT_ROOT / "no_such_config.json")

    def test_openai_compatible_requires_key(self):
        data = {
            "embedding": {"provider": "openai_compatible", "base_url": "http://x/v1", "api_key": ""},
        }
        cfg = AppConfig.model_validate(data)
        with self.assertRaises(ValueError):
            cfg.validate_runtime()

    def test_echo_provider_no_key_needed(self):
        data = {
            "embedding": {"provider": "echo", "base_url": "", "api_key": ""},
        }
        cfg = AppConfig.model_validate(data)
        cfg.validate_runtime()  # 不应抛错

    def test_bad_backend_rejected(self):
        data = {"storage": {"vector_backend": "nope"}}
        cfg = AppConfig.model_validate(data)
        with self.assertRaises(ValueError):
            cfg.validate_runtime()

    def test_env_var_fallback(self):
        import os

        os.environ["VLLM_KB_TEST_TOKEN"] = "abc"
        try:
            data = {"github": {"token": "", "token_env": "VLLM_KB_TEST_TOKEN"}}
            cfg = AppConfig.model_validate(data)
            self.assertEqual(cfg.github.effective_token, "abc")
        finally:
            del os.environ["VLLM_KB_TEST_TOKEN"]

    def test_bare_base_url_gets_scheme(self):
        """裸 ip:port 的 embedding.base_url / ocr_api_base 自动补 http://，
        避免 requests 报 'no connection adapters were found'（请求从未发出）。"""
        import os

        os.environ["EMBEDDING_API_KEY"] = "dummy"
        try:
            data = {
                "embedding": {"provider": "openai_compatible", "base_url": "10.0.0.5:8000/v1", "api_key": ""},
                "sources": [{"id": "img", "type": "image", "ocr_api_base": "10.0.0.6:9000", "enabled": True}],
            }
            cfg = AppConfig.model_validate(data)
            cfg.validate_runtime()
            self.assertEqual(cfg.embedding.base_url, "http://10.0.0.5:8000/v1")
            img = [s for s in cfg.effective_sources() if s.type == "image"][0]
            self.assertEqual(img.get("ocr_api_base"), "http://10.0.0.6:9000")
        finally:
            del os.environ["EMBEDDING_API_KEY"]

    def test_schemed_base_url_unchanged(self):
        """已带 http(s):// 的地址保持不变。"""
        data = {
            "embedding": {"provider": "echo", "base_url": "https://api.siliconflow.cn/v1", "api_key": ""},
        }
        cfg = AppConfig.model_validate(data)
        cfg.validate_runtime()
        self.assertEqual(cfg.embedding.base_url, "https://api.siliconflow.cn/v1")

    def test_ensure_url_scheme_helper(self):
        from vllm_kb.config import ensure_url_scheme

        self.assertEqual(ensure_url_scheme(""), "")
        self.assertEqual(ensure_url_scheme("10.0.0.1:8080"), "http://10.0.0.1:8080")
        self.assertEqual(ensure_url_scheme("http://x"), "http://x")
        self.assertEqual(ensure_url_scheme("https://x/v1"), "https://x/v1")

    def test_env_overrides(self):
        """部署期环境变量覆盖：显式设置才生效，config.json 仍是默认事实源。"""
        import os

        overrides = {
            "VLLM_KB_EMBEDDING_BASE_URL": "http://vllm-embedding:8200/v1",
            "VLLM_KB_OCR_API_BASE": "http://vlm-ocr:8201/v1",
            "VLLM_KB_OCR_API_MODE": "openai",
            "VLLM_KB_OCR_API_MODEL": "PaddlePaddle/PaddleOCR-VL",
            "VLLM_KB_OCR_PP_BASE": "http://ppocr:8100",
        }
        saved = {k: os.environ.get(k) for k in overrides}
        for k, v in overrides.items():
            os.environ[k] = v
        try:
            data = {
                "embedding": {"provider": "openai_compatible",
                              "base_url": "http://fallback:9/v1", "api_key": "x"},
                "sources": [{"id": "img", "type": "image", "ocr_provider": "api",
                             "ocr_api_base": "http://fallback:8/v1",
                             "ocr_pp_base": "http://pp-fallback:7"}],
            }
            cfg = AppConfig.model_validate(data)
            cfg._apply_env_overrides()
            self.assertEqual(cfg.embedding.base_url, "http://vllm-embedding:8200/v1")
            img = [s for s in cfg.effective_sources() if s.type == "image"][0]
            self.assertEqual(img.get("ocr_api_base"), "http://vlm-ocr:8201/v1")
            self.assertEqual(img.get("ocr_api_mode"), "openai")
            self.assertEqual(img.get("ocr_api_model"), "PaddlePaddle/PaddleOCR-VL")
            self.assertEqual(img.get("ocr_pp_base"), "http://ppocr:8100")

            # 环境变量未设置时完全不动 config（新增 ocr_api_model 也落进 extra）
            for k in overrides:
                os.environ.pop(k, None)
            cfg2 = AppConfig.model_validate(data)
            cfg2._apply_env_overrides()
            self.assertEqual(cfg2.embedding.base_url, "http://fallback:9/v1")
            img2 = [s for s in cfg2.effective_sources() if s.type == "image"][0]
            self.assertEqual(img2.get("ocr_api_base"), "http://fallback:8/v1")
            self.assertEqual(img2.get("ocr_pp_base"), "http://pp-fallback:7")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_env_overrides_without_image_source(self):
        """无 image 源时 OCR 覆盖静默跳过（不报错）；embedding 覆盖仍生效。"""
        import os

        os.environ["VLLM_KB_EMBEDDING_BASE_URL"] = "http://emb:1/v1"
        os.environ["VLLM_KB_OCR_API_BASE"] = "http://ocr:2"
        try:
            cfg = AppConfig.model_validate({
                "embedding": {"provider": "echo"}, "sources": [],
            })
            cfg._apply_env_overrides()  # 不应抛错
            self.assertEqual(cfg.embedding.base_url, "http://emb:1/v1")
        finally:
            os.environ.pop("VLLM_KB_EMBEDDING_BASE_URL", None)
            os.environ.pop("VLLM_KB_OCR_API_BASE", None)



if __name__ == "__main__":
    unittest.main()
