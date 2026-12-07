# 置信度模型

置信度决定检索结果的排序与取舍，在查询时现算、不落库。公式与全部参数都在
config 的 `confidence` 段，这页解释每个因子的含义。

## 公式

```
置信度 = w_time × (alpha × w_ver + beta × w_rel)
最终分 = sim^gamma × 置信度^(1-gamma) × w_hist^sigma
```

四个因子：

- **sim**：向量与全文融合后的语义相似度，主干项。
- **w_time**：时间衰退。社区数据会老化，按半衰期（默认 365 天）指数衰减，有
  下限（`time_floor`）避免一票否决。
- **w_ver**：版本区间匹配。目标部署版本落在文档的版本区间内得高分，距离越远
  衰减越快（`version_sigma` 控制衰减尺度）；版本未知时用中性权重。版本上界由
  版本日历（release/rc 形态）参与判断。
- **w_rel**：来源可靠度。issue 状态（closed/merged_fix/open）、文档类型（官方
  手册/社区 wiki/讨论）各有基准分；人工验证状态取 max 提升——expert 认证 0.95、
  tested 0.85、unverified 0.5。审核工作台的补标立即生效，且作为覆盖层不被重新
  入库冲掉。
- **w_hist**：行为遥测反馈（默认关闭，`feedback_enabled`）。开启后按查询行为
  累积"这篇文档历史上是否真的有用"，Beta 后验加时间遗忘算历史可靠度。它与
  w_rel 正交设计（不乘进基准可靠度），保护审计链可回溯；反馈数据独立存储
  （telemetry 库 → 离线推断脚本 → 反馈 JSON），只读检索不写主库。

## 强签名加成

报错签名按种类加权（kernel、算子、错误码等强签名权重下限 `strong_sig_weight_min`），
签名命中的结果在排序中获得确定性加成——这就是"贴报错原文直接用 signature"比
语义搜索更准的原因。

## 调参

因子权重（alpha/beta/gamma）与衰退参数保持默认即可覆盖绝大多数场景；需要按
真实故障案例标定时，建议用 `verify.py` 的验收查询（config `verify.queries`）
做回归对比，一次只动一个参数。验证状态权重（expert/tested/unverified）是人工
治理的抓手：给文档补标比调公式更能改善排序。
