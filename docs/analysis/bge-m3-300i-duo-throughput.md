# bge-m3 on Atlas 300I Duo（310P）吞吐与并发预估

日期：2026-12-24。目的：业务用 vllm-ascend 在 Atlas 300I Duo 上部署 bge-m3；
先查社区公开吞吐记录，再给 KB 入库 / 在线查询的并发建议。

## 1. 社区公开记录（截至 2026-12-24）

在 vllm-ascend 的 27,879 条 issue/PR（本地 KB 全量）及 GitHub 检索中，**没有找到
“bge-m3 + 300I Duo”的直接吞吐数字**。可用的邻近记录如下（都已标注硬件/配置差异）：

| 来源 | 模型 / 硬件 / 配置 | 吞吐记录 |
|---|---|---|
| [#18330](https://github.com/vllm-project/vllm-ascend/issues/18330) / [#23487](https://github.com/vllm-project/vllm-ascend/issues/23487) / [PR #18335](https://github.com/vllm-project/vllm-ascend/pull/18335) | EmbeddingGemma2（总 740M，文本 backbone 270M）；**Atlas 300I Duo（单 310P3 NPU）**，FP16，vLLM 0.30.0，`--runner pooling --max-model-len 8192 --enforce-eager` | **32 short-text batch = 102 req/s；4×600-token batch = 2.2 req/s**；TP=2 仅验证输出一致 |
| [PR #17723](https://github.com/vllm-project/vllm-ascend/pull/17723) | WeMM-Embedding **2B**；300I Duo（310P3，单 NPU），FP16，eager | **~473 tokens/s（batch）**，单请求 ~355 ms |
| [PR #3171](https://github.com/vllm-project/vllm-ascend/pull/3171) | **bge-m3** + ACLGraph；bs=10、每 batch seq length=8192；硬件未在正文标注（应为 910B 系，**不是 300I Duo**） | QPS **85 → 104（+22%）**（ACLGraph 前后）；只能说明 ACLGraph 对 bge-m3 收益明显 |
| [#17797](https://github.com/vllm-project/vllm-ascend/issues/17797) | Qwen3-Embedding-0.6B；310P，长输入 + chunked prefill | **长输入 embedding 结果错误**（单条 bs=1 也复现，并发压测后更明显）；不是吞吐数据，是风险提示 |
| [PR #2593](https://github.com/vllm-project/vllm-ascend/issues/2593) | bge-m3；310P3，TP=2，v0.9.2rc1 | 旧版 shape mismatch；配置 `--task=embed --max-model-len=8192 --max-num-seqs=256 --max-num-batched-tokens=32768 --tensor-parallel-size=2` |
| [#9593](https://github.com/vllm-project/vllm-ascend/issues/9593) | 310P pooling | 旧版 `runner_type='pooling'` NotImplementedError；新版本已支持 |

**结论**：bge-m3 在 300I Duo 上没有公开实测；能用的是 EmbeddingGemma2（同卡、同为
encoder-only pooling）和 WeMM-2B（同卡、同卡上 token/s）两个锚点。

## 2. 推算

前提：300I Duo 按 **2× Ascend 310P（96GB）** 计；若业务只用了单 NPU/单实例，结果减半。
bge-m3 为 XLM-R large（568M，hidden 1024），EmbeddingGemma2 文本 backbone 约 270M
（hidden 768）；按参数量/注意力维度粗算，bge-m3 单 token 计算约 **2.1~2.5×**。

| 场景 | 单 310P3 推算 | 300I Duo（2×310P）推算 |
|---|---|---|
| 短查询（≤100 token） | ~40~50 req/s | **~80~100 req/s** |
| 600-token 输入 | ~0.9~1.1 req/s（~550~660 tok/s） | **~1.8~2.2 req/s**（~1.1~1.3k tok/s） |
| 1.5k~2.5k token 的 KB chunk | ~0.3~0.6 req/s（~500~800 tok/s） | **~0.6~1.2 req/s**（~1~2k tok/s） |

与 WeMM-2B 的 473 tok/s 交叉验证：bge-m3 参数约为 2B 的 1/3.5，单 NPU 约
1.5k tok/s、双 NPU 约 3k tok/s；考虑 310P 上 encoder-only 的实际效率与 ACLGraph 收益，
取 **300I Duo 长输入 ~1.5~3.5k tokens/s** 作为合理区间（偏保守）。对应：

- 1,500 token/chunk：**约 1~2 chunks/s**；
- 2,500 token/chunk：**约 0.6~1.4 chunks/s**；
- 短查询（100 token）：**约 40~80 req/s**（Duo 双 NPU，视 batch/延迟）。

## 3. 建议的并发量

### 3.1 给业务 bge-m3 服务做压测（推荐先做）

用 Little's Law：`并发 ≈ 目标 QPS × 平均延迟`；批量请求按
`并发请求数 ≈ 目标 chunks/s × 单请求延迟(s) / batch_size` 估算。

- 在线短查询：先 **8~16 并发**（单 Duo 实例），稳定后试 24~32；若 p95 明显上升或出现
  `--max-num-seqs`/队列等待，说明已饱和，回退。
- KB 入库（长 chunk）：先 **concurrency=2~4、batch_size=8**；观察 p95 与 chunks/s，
  再试 concurrency=4~8。**不要一开始用 batch=32 × 高并发**：32 个长 chunk 一个请求，
  可能超过 `--max-num-batched-tokens` 带来长队列；batch 8~16 更容易压满且延迟可控。
- 服务端参考参数（按 #2593/#18335 的 310P 实践）：
  `--runner pooling --dtype float16 --max-model-len 8192`（KB 长 chunk 不能用测试里的
  1024）、`--max-num-seqs 256`、`--max-num-batched-tokens 32768`（或 8192×并发 batch）、
  ACLGraph capture sizes 建议覆盖常见长度（如 [512, 1024, 2048, 4096]）；
  启用 ACLGraph 前先确认当前版本通过 `test_embedding_aclgraph` / `_310p/test_embedding_310p.py`。
- 若为 300I Duo 单卡跑 2 个 vLLM 实例（每 NPU 一个），并发可按实例分别计；不要同设备
  混部多进程（310P 单设备单容器，参考 #2542）。

### 3.2 对本项目 KB 入库的配置建议

业务服务不是 SiliconFlow，没有 RPM/TPM 硬限流；建议：

```json
"embedding": {
  "batch_size": 8,
  "concurrency": 4,
  "max_requests_per_minute": 0,
  "max_tokens_per_minute": 0
}
```

先跑 100~200 个真实 chunk 观察 chunks/s 和 p95；若 throughput 随并发线性上升再升到
8（batch 16 也可以），到平台期即停。入库总量参考：

- 当前 vllm-ascend+vllm+Mooncake（约 11 万篇、~8 万 chunks）：300I Duo 单实例约
  **8~20 小时**（按 1~2.5 chunks/s；SiliconFlow L0 约 5 小时）。
- GitCode 新增 17.4 万篇（~25~32 万 chunks）：300I Duo 单实例约 **1.5~3 天**；
  若必须更快，需要多卡/多实例或更高吞吐 endpoint。

## 4. 风险与注意事项

1. **长输入正确性**：#17797 报告 310P 在长输入 + chunked prefill 下 embedding 结果
   错误；bge-m3 的 KB chunk 可能到 1~2k token，务必用 `max_model_len=8192` 并做长文本
   回归（对比 HF 或短文本分段结果）。必要时关闭 chunked prefill 或限制 `max-num-batched-tokens`。
2. **版本**：bge-m3 在 310P 的 pooling/ACLGraph 支持与版本强相关；旧版有 #9593/#2593
   问题；建议用含 `_310p/test_embedding_310p.py` 的版本（当前代码缓存 v0.35.0rc1 已有）。
3. **模型差异**：EmbeddingGemma2/WeMM 的吞吐只能做量级参考；bge-m3 的 XLM-R 结构、
   8192 上下文（XLM-R 位置编码）与 1024 维输出都会影响实际吞吐；最终以现场压测为准。
