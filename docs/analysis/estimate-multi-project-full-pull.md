# 多项目全量拉取磁盘/时间预估（2026-12-23）

目的：本地 KB 仓实跑「全量拉取」前，先估算磁盘占用与耗时；数据来自 GitCode 页面
`state=all` 总数、GitHub Search 总数、本地已有库实测、以及各仓单 tag 浅克隆实测。

## 1. 数据量（文档数）

GitCode 页面 `issues?state=all` / `pulls?state=all` 的 Total（2026-12-23 实测）：

| 仓库 | issues | PRs | 合计 |
|---|---:|---:|---:|
| cann/hccl | 1,133 | 5,075 | 6,208 |
| cann/hixl | 1,132 | 1,845 | 2,977 |
| cann/runtime | 2,074 | 8,035 | 10,109 |
| cann/ge | 1,122 | 7,114 | 8,236 |
| cann/ops-transformer | 10,043 | 20,428 | 30,471 |
| cann/ops-nn | 13,353 | 21,416 | 34,769 |
| cann/opbase | 790 | 1,471 | 2,261 |
| cann/asc-devkit | 2,447 | 9,007 | 11,454 |
| cann/shmem | 942 | 1,247 | 2,189 |
| cann/asc-tools | 490 | 1,382 | 1,872 |
| cann/oam-tools | 568 | 1,251 | 1,819 |
| **CANN 11 仓小计** | **34,094** | **78,271** | **112,365** |
| Ascend/pytorch (torch_npu) | 5,682 | 52,134 | 57,816 |
| Ascend/memcache | 503 | 904 | 1,407 |
| Ascend/memfabric_hybrid | 904 | 2,061 | 2,965 |
| **GitCode 合计** | **41,183** | **133,370** | **174,553** |
| Mooncake (GitHub) | 1,673 | 5,103 | 6,776 |
| **新增合计** | | | **181,329** |
| 现有库（vllm-ascend + vllm） | | | **73,631** |
| **全量后总文档** | | | **254,960**（+246%） |

> 注意：仓库页显示的 Issues/PRs 数字是 open 数；全量必须看 `state=all` 的 Total。
> 例如 memcache 页面 open 仅 40/34，`state=all` 是 503/904。
> Ascend/pytorch 的 52,134 个 PR 是最大单项；CANN 的 ops-nn/ops-transformer 各 3 万+。

## 2. 磁盘占用估算

### 2.1 文档/检索数据（新增 181,329 篇）

现有实测（73,631 篇）：raw 3,072MB（vllm-ascend 1,113MB + vllm/github 1,959MB，
均 42KB/篇）、canonical 721MB（9.8KB/篇）、LanceDB 1,104MB（15KB/篇）、
kb.sqlite3 1,248MB（17KB/篇）、graph 76MB。

新增文档按同量级（GitCode 无 timeline，raw 可能略小；Mooncake 有 timeline，raw 略大）：

| 产物 | 估算 |
|---|---:|
| raw（issues/PR/评论/links） | 2.5~4.5 GB |
| canonical.jsonl | ~1.8 GB |
| LanceDB 向量库 | ~2.7 GB |
| kb.sqlite3（docs + FTS） | ~3.1 GB |
| 图（Kùzu） | ~0.2 GB |
| **文档/检索小计** | **~10~12 GB** |

### 2.2 代码缓存（`config.code.repos`，最早版本 + main）

实测：单 tag 浅克隆工作树大小（GitCode/GitHub 各仓代表 tag）；估算含
`快照（工作树）+ zip（≈0.4×快照）+ 符号索引（约 2~10MB/版本）`，保留现有
`data/code` 5.1GB。

| 仓 | 选中版本 | 单版本快照实测 | 估算新增 |
|---|---:|---:|---:|
| vllm-ascend（≥0.18 含 rc） | 25（已有 18） | — | ~0.22 GB |
| vllm（≥0.18 release） | 25（已有 12） | — | ~1.2 GB |
| Mooncake（≥0.3.8.post1） | 14 | 135.5 MB | ~2.8 GB |
| memcache（≥1.0.4） | 12 | 6.7 MB | ~0.15 GB |
| memfabric（≥1.0.8） | 14 | 16.7 MB | ~0.38 GB |
| Ascend/pytorch（≥v26.0.0） | 32 | 30.6 MB | ~1.5 GB |
| cann/hccl | 10 | 58.1 MB | ~0.83 GB |
| cann/hixl | 10 | 9.9 MB | ~0.15 GB |
| cann/runtime | 10 | 210.5 MB | ~3.0 GB |
| cann/ge | 10 | 262.5 MB | ~3.7 GB |
| cann/ops-transformer | 10 | 202.3 MB | ~2.9 GB |
| cann/ops-nn | 9 | 306.3 MB | ~3.9 GB |
| cann/opbase | 10 | 15.4 MB | ~0.22 GB |
| cann/asc-devkit | 10 | 580.7 MB | ~8.2 GB |
| cann/shmem（≥v1.0.0） | 18 | 29.4 MB | ~0.76 GB |
| cann/asc-tools | 10 | 3.3 MB | ~0.05 GB |
| cann/oam-tools | 10 | 81.9 MB | ~1.2 GB |
| **代码缓存新增合计** | | | **~31 GB**（区间 25~38 GB） |

> 若 Ascend/pytorch 不设 `min_version`（90 个 release）→ 再 +~2.5GB；
> 若 `cann/shmem` 仍按 `v8.5.0` 设下限 → 选中 0 个（版本线是 1.x），已改示例为
> `v1.0.0`。`ops-transformer` 在 Windows 需 `core.longpaths=true`（已加入脚本），
> LFS 二进制跳过（`GIT_LFS_SKIP_SMUDGE=1`），否则 checkout 会失败/拉取超大 LFS。

### 2.3 总占用

| 项 | 估算 |
|---|---:|
| 现有 data | 11 GB |
| 新增文档/检索 | 10~12 GB |
| 新增代码缓存 | 25~38 GB |
| **全量后合计** | **~46~61 GB**（中值约 52 GB） |

当前 D 盘剩余 **708 GB** → 磁盘**不是瓶颈**（占剩余约 7~9%）。

## 3. 真正瓶颈：GitCode API 配额与耗时

- 本地无 `GITCODE_TOKEN`（`data/secrets.local.json` 只有 `EMBEDDING_API_KEY` /
  `GITHUB_TOKEN`）。匿名共享限流实测：memcache 冒烟拉了 420 个 issue（含评论/links）
  后即 429；**全量 GitCode 必须配 PAT**（默认 400/分、4000/时）。
- 174,553 个 GitCode 条目：若每条都拉评论 + 关联（当前 `GitcodePuller` 默认
  `fetch_comments/fetch_associations=true`，2 次/条），约 **35 万次请求**；
  按 4000/时 ≈ **87 小时（3.6 天）**，不现实。
- 若关闭 `fetch_comments` / `fetch_associations`（只拉列表页，列表已含正文）：
  174,553/100 ≈ **1,746 次列表请求**，4000/时下 <1 小时（仍受 400/分突发限制，
  实际约 1~2 小时）；FIXES 退化为正文 `fixes #N` 解析（无关联接口补强）。
- 评论若需要：GitCode 有仓库级 `/issues/comments?since=` 可批量拉（P0 未接，
  可后续加），比逐条评论省一个数量级；关联接口目前只有逐条，无法批量。
- GitHub Mooncake 6,776 条：走 GraphQL 内联评论，约几十页，正常；GITHUB_TOKEN 已有。
- Embedding：新增 18 万篇（约 35~45 万 chunk），按现有 bge-m3 批量方式耗时/成本
  会显著高于现有 7.3 万篇；建议先小批验证再全量。
- 代码缓存：GitCode git 克隆匿名可用、不占 API 配额；~30GB 下载 + 110+ 个
  C++ 版本索引，预计 1~3 小时（视网络/磁盘）。

## 4. 建议

1. **先配 `GITCODE_TOKEN`**（或写入 `data/secrets.local.json`），否则全量 GitCode 不可行。
2. **全量文档建议分两步**：
   - 第一步：全量拉 issues/PR **元数据**（`fetch_comments:false`、`fetch_associations:false`），
     约 18 万篇、10~12GB、1~2 小时；先验证字段/图/检索；
   - 第二步：按需补评论/关联（批量评论接口 + 选择性关联），或对重点仓（hccl/hixl/
     memcache/memfabric/Mooncake）开启完整采集，对 ops-nn/ops-transformer/Ascend/pytorch
     这类超大仓只做元数据/精选。
3. **代码缓存可先跑**（不依赖 GitCode API）：先 `--list` 核对，再分批 `--repo-id`；
   预计 ~31GB，磁盘足够；`cann/asc-devkit`、`ops-nn`、`ge`、`runtime` 占大头。
4. 若必须“一次全量 + 评论 + 关联”，需接受数天 API 时间或另找更高配额/内部镜像。

## 5. 实跑结果（2026-12-23 代码缓存已完成）

`build_repo_snapshots.py` 全量 17 个 profile 已跑完（exit 0，`errors=[]`），
**实际代码缓存比预估小**：

| 项 | 实际 |
|---|---:|
| `data/code/repos/`（15 个新仓） | **16.75 GB** |
| `data/code/vllm/`（vllm，含新增 13 版 + main） | 4.79 GB |
| `data/code/` 根（vllm-ascend zips/snapshots/index） | ~2.16 GB |
| forks + images（既有） | 1.25 GB |
| **代码缓存合计** | **~24.9 GB**（原 5.1GB，新增 ~19.8GB） |
| D 盘 Used / Free（代码缓存 + build_kb 增量后） | 37.3 GB / 686 GB |

新仓明细（MB）：Ascend/pytorch 1895.9、cann/asc-devkit 1343.6、cann/asc-tools 58.1、
cann/ge 2089.2、cann/hccl 199.5、cann/hixl 98.3、cann/oam-tools 890.5、cann/opbase
163.6、cann/ops-nn 2681.4、cann/ops-transformer 2558.2、cann/runtime 2070.4、
cann/shmem 497.0、memcache 73.7、memfabric 192.9、mooncake 1934.7。

> 实跑中确认：GitCode git 克隆匿名可用（不占 API 配额）；Windows 需
> `core.longpaths=true`，LFS 需 `GIT_LFS_SKIP_SMUDGE=1`（已入脚本）。
> GitCode 源仍缺有效 PAT（用户给的 `ag-…` 令牌实测 401），故 GitCode issue/PR
> 全量拉取尚未开始；`build_kb.py` 正在跑 vllm-ascend 增量 + Mooncake 全量。

## 6. 实跑结果（build_kb，2026-12-24 03:59 结束）

`build_kb.py`（GitHub 部分）exit 1，**拉取成功、入库被 embedding 401 阻断**：

- vllm-ascend：拉取新增 4,139 条；raw 重生成 canonical 27,879 条；
- vllm：拉取新增 7,416 条；canonical 76,247 条；
- Mooncake：全量拉取 6,809 条（issues+PRs；PR 5,127 全部收到）；canonical 6,809 条；
- canonical 累计 **110,944 条**（原 73,631；新增/更新已落盘，raw 也保留）；
- 入库在第一个来源预扫描后报 `EmbeddingError: embedding API 401 ... Token is invalid`
  （当前 `embedding.base_url=https://api.siliconflow.cn/v1`、`model=BAAI/bge-m3`，
  `EMBEDDING_API_KEY` 失效）→ **现有 kb.sqlite3 仍是 73,631 篇，新数据尚未入库**；
- 修复 embedding key 后可直接 `python scripts/build_kb.py --skip-pull` 续跑入库
  （无需重拉；待嵌入：vllm-ascend 14,185 + vllm 24,328 + mooncake 6,809，共 45,322 篇）。
- 磁盘：D 盘 Used 43.9GB / Free 679.3GB（代码缓存 ~24.9GB + raw/canonical 增量 + 既有数据）。

GitCode 源仍缺有效 PAT；embedding 与 PAT 是两个当前阻塞项。
