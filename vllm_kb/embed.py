"""Embedding 客户端：统一接口，支持多 provider。

- openai_compatible：任何 OpenAI 兼容 /embeddings 端点（OpenAI、SiliconFlow、Jina、Voyage、DeepSeek 等）；
- echo：确定性 n-gram 哈希向量（离线开发/自测用，无需网络和 key；语义相似度粗糙但可跑通全链路）。
"""
from __future__ import annotations

import hashlib
import math
import random
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import requests

from .config import EmbeddingCfg
from .net import parse_json


class EmbeddingError(RuntimeError):
    pass


_CTRL_TRANSLATION = {i: None for i in range(32) if i not in (9, 10, 13)}
_CTRL_TRANSLATION[127] = None


class EmbeddingClient:
    def __init__(self, cfg: EmbeddingCfg):
        self.cfg = cfg
        if cfg.provider not in ("openai_compatible", "echo"):
            raise ValueError(f"不支持的 embedding provider: {cfg.provider}")
        if cfg.provider == "openai_compatible" and not cfg.base_url:
            raise ValueError("embedding.base_url 为空")
        self.concurrency = max(1, int(cfg.concurrency or 1))
        self.max_requests_per_minute = max(0, int(cfg.max_requests_per_minute or 0))
        self.max_tokens_per_minute = max(0, int(cfg.max_tokens_per_minute or 0))
        self._rate_lock = threading.Lock()
        self._req_times: deque[float] = deque()
        self._token_times: deque[tuple[float, int]] = deque()

    def embed(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        bs = max(1, self.cfg.batch_size)
        if self.cfg.provider == "echo" or self.concurrency <= 1:
            out: list[list[float]] = []
            for i in range(0, len(texts), bs):
                batch = texts[i : i + bs]
                if self.cfg.provider == "echo":
                    out.extend(self._embed_echo_batch(batch))
                else:
                    out.extend(self._embed_api_batch(batch))
            return out
        batches = [texts[i : i + bs] for i in range(0, len(texts), bs)]
        if len(batches) == 1:
            return self._embed_api_batch(batches[0])
        # 多批并发：结果按 batch 顺序拼接（provider 响应内再按 index 排序）。
        workers = min(self.concurrency, len(batches))
        out = []
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="embed") as ex:
            futs = [ex.submit(self._embed_api_batch, batch) for batch in batches]
            for f in futs:
                out.extend(f.result())
        return out

    # ---------------- 主动限流 ----------------

    def _throttle(self) -> None:
        """请求/Token 滑动窗口限流（跨线程共享）；值 0 表示该维度不启用。"""
        if not self.max_requests_per_minute and not self.max_tokens_per_minute:
            return
        while True:
            now = time.time()
            with self._rate_lock:
                while self._req_times and self._req_times[0] <= now - 60:
                    self._req_times.popleft()
                while self._token_times and self._token_times[0][0] <= now - 60:
                    self._token_times.popleft()
                waits: list[float] = []
                if self.max_requests_per_minute and len(self._req_times) >= self.max_requests_per_minute:
                    waits.append(self._req_times[0] + 60 - now)
                if self.max_tokens_per_minute:
                    used = sum(t for _, t in self._token_times)
                    if used >= self.max_tokens_per_minute:
                        waits.append(self._token_times[0][0] + 60 - now)
                if not waits:
                    self._req_times.append(now)
                    return
            time.sleep(max(0.05, min(max(waits), 30.0)))

    def _record_tokens(self, tokens: int) -> None:
        if not self.max_tokens_per_minute or tokens <= 0:
            return
        now = time.time()
        with self._rate_lock:
            self._token_times.append((now, int(tokens)))
            while self._token_times and self._token_times[0][0] <= now - 60:
                self._token_times.popleft()

    # ---------------- OpenAI 兼容 ----------------

    def _embed_api_batch(self, batch: list[str]) -> list[list[float]]:
        # 清洗：raw 里偶发 NUL/控制字符（vllm-ascend 等代码类 PR 有 80+ 处），
        # 直接送 API 会 400 "parameter invalid"；剔除 C0 控制字符（保留 \t\n\r）。
        inputs = [self._clean_input(t) for t in batch]
        url = self.cfg.base_url.rstrip("/") + "/embeddings"
        headers = {
            "Authorization": f"Bearer {self.cfg.effective_api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.cfg.model, "input": inputs}
        last_exc: Optional[Exception] = None
        last_status: Optional[int] = None
        for attempt in range(self.cfg.max_retries + 1):
            self._throttle()
            try:
                r = requests.post(url, json=payload, headers=headers, timeout=self.cfg.timeout_seconds)
            except requests.RequestException as e:
                last_exc = e
                time.sleep(min(60, 2 ** attempt) + random.random())
                continue
            if r.status_code == 200:
                try:
                    body = parse_json(r, "embedding API 响应")
                except RuntimeError:
                    raise EmbeddingError(f"embedding API 200 响应非 JSON: {r.text[:300]!r}")
                data = body.get("data") or []
                usage = body.get("usage") or {}
                try:
                    self._record_tokens(int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0))
                except (TypeError, ValueError):
                    pass
                data.sort(key=lambda d: d.get("index", 0))
                return [d["embedding"] for d in data]
            if r.status_code in (429, 500, 502, 503):
                # 429 可能是 RPM 或 TPM 触发：退避 + 抖动，避免并发同时重试。
                last_status = r.status_code
                time.sleep(min(60, 2 ** attempt * 3) + random.random() * 2)
                continue
            if r.status_code == 400:
                # 400 常见于单条输入超长/非法；拆批定位，单条再截短一次，避免整源回滚。
                if len(inputs) > 1:
                    mid = len(inputs) // 2
                    left = self._embed_api_batch(inputs[:mid])
                    right = self._embed_api_batch(inputs[mid:])
                    return left + right
                text = inputs[0]
                if len(text) > 2000:
                    print(f"[embed] 单条 400（len={len(text)}），截短到 2000 字符重试", flush=True)
                    return self._embed_api_batch([text[:2000]])
                raise EmbeddingError(
                    f"embedding API 400（单条 input 长度 {len(text)}，疑似非法字符/超长）: "
                    f"{r.text[:200]}")
            raise EmbeddingError(f"embedding API {r.status_code}: {r.text[:300]}")
        raise EmbeddingError(
            f"embedding API 重试失败（最后状态 {last_status if last_status is not None else '无响应'}）: {last_exc}")

    def _clean_input(self, text: str) -> str:
        s = str(text or "")[: self.cfg.max_input_chars]
        s = s.translate(_CTRL_TRANSLATION)
        # 去掉替换符/零宽字符；空文本 API 会 400
        s = s.replace("\ufffd", "").replace("\u200b", "")
        return s if s.strip() else " "

    # ---------------- echo（离线自测） ----------------

    def _embed_echo_batch(self, batch: list[str]) -> list[list[float]]:
        dim = max(8, self.cfg.dimensions)
        return [self._echo_vec(t, dim) for t in batch]

    @staticmethod
    def _echo_vec(text: str, dim: int) -> list[float]:
        """字符 n-gram + 词级 1/2-gram 哈希 -> 稀疏近似语义向量，L2 归一化。

        用 hashlib（而非内置 hash()）保证跨进程/跨运行确定性，持久化后可复用。
        词级 2-gram 让短语级重合（如 "illegal memory access"）显著拉高相似度，
        提升离线演示/自测的区分度。
        """
        import re as _re

        vec = [0.0] * dim
        norm = text.lower()
        for n in (2, 3, 4):
            for i in range(max(0, len(norm) - n + 1)):
                gram = norm[i : i + n]
                h = int.from_bytes(hashlib.md5(gram.encode("utf-8")).digest()[:8], "big")
                vec[h % dim] += 1.0
        words = _re.findall(r"[a-z0-9]+", norm)
        for w in words:  # 词 1-gram（权重 2）
            h = int.from_bytes(hashlib.md5(("w:" + w).encode("utf-8")).digest()[:8], "big")
            vec[h % dim] += 2.0
        for i in range(len(words) - 1):  # 词 2-gram（权重 3，短语信号）
            gram = words[i] + " " + words[i + 1]
            h = int.from_bytes(hashlib.md5(("b:" + gram).encode("utf-8")).digest()[:8], "big")
            vec[h % dim] += 3.0
        mag = math.sqrt(sum(v * v for v in vec))
        if mag == 0:
            return vec
        return [v / mag for v in vec]
