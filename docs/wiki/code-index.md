# 版本化代码仓

`code` 命令能按部署版本定位源码（`文件:行号`），靠的是预先建好的版本化快照与
符号索引。这页说明快照的组织方式、版本策略与命名空间。

## 命名空间与仓库

`data/code/` 下按命名空间存放快照，检索时用 `--repo` 切换（`repo` 与检索接口
共用同一套 id）：

| 命名空间 | 目录 | 内容 |
|---|---|---|
| `vllm-ascend`（默认） | `zips/` + `snapshots/` + `index.sqlite3` | vllm-ascend 官方快照（兼容旧布局） |
| `vllm` | `vllm/` | vllm 主仓（兼容旧布局；版本键沿用去 `v` 约定，如 `0.22.1`） |
| 多仓 profile（`mooncake` / `memcache` / `memfabric` / `Ascend/pytorch` / `cann/hccl` …） | `repos/{safe_slug}/`（如 `repos/cann__hccl/`） | 按 `config.code.repos` 维护的仓库快照（GitHub / GitCode） |
| `fork:{model}` | `forks/{model}/` | 0day 模型开发分支，按镜像锁定 commit 拉取，与官方版本物理隔离 |
| `img:{tag}` | `images/{tag}/` | 0day 镜像内实际部署的 vllm-ascend 插件源码（只拉插件层，约 23~101MB） |

`fork` 与镜像命名空间解决同一件事：特殊版本的代码在官方仓拿不到，只能按镜像
锁定的 SHA/层提取；PR 采集带 head 三元组（fork 仓/分支/锁定 commit）与 fork 快照对齐。

## 版本策略（多仓，2026-12）

`config.code.repos[]` 每仓一个 profile：

- `min_version`：**可配置最早版本**（不用"最近 N"）。实际使用时版本跟着业务和模型走，
  不是按时间统一淘汰，所以用最早版本下限；`vllm-ascend` 默认 `v0.18.0`（含 rc），
  `vllm` 默认 `v0.18.0`，Mooncake `v0.3.8.post1`，memcache `v1.0.4`，memfabric `v1.0.8`；
  `min_version` 配到 0.18 之前时告警（早期镜像可能未用 Mooncake 主仓，历史不看护）。
- `include_rc`：仅 `vllm-ascend` 打开（看护 rc；同 core 的 rc 也纳入）；其余仓只
  release（排除 rc/beta/pre/dev，`.post` 算 release）。
- `main_ref`：每仓常驻 `main` 分支快照（默认分支可能是 `master`；空=自动探测），
  每次更新刷新 HEAD；用于验证 vllm-ascend 未合入 PR / 最新代码。
- 代码来源：GitHub 走 codeload zip；GitCode 走 git（`ls-remote` + 浅克隆；**不用
  GitCode archive URL**，实测 404/限流）。
- 快照 meta（`meta/{version}.json`、`meta/main.json`）：`repo/host/ref/commit/
  commit_date/tag_date/release_date/fetched_at`；检索返回日期：tag 发布日或 commit
  日期，`main` 为 HEAD commit 日期。

## 符号索引

每个命名空间有独立符号索引（`index.sqlite3`）：算子名、函数名到 `文件:行号` 的
映射，外加报错字面量索引（`code --kind msg` 走它）。索引是派生数据——提取规则
升级后按命名空间重建（`--index-only`，不重新下载）。索引未命中的查询退化为
grep 版本快照。

索引范围由 profile 决定：`vllm-ascend` 默认扫 `csrc`+`vllm_ascend`，`vllm` 扫
`vllm/`，新 profile 空 `index_dirs` 时默认全仓（沿用 `exclude_dirs`）；`extensions`
默认含 `.py/.cpp/.hpp/.h/.cc/.cxx/.c/.rs`，grep 也覆盖这些扩展名。

三层签名提取（供 `signature` 命令）的符号表与社区信号词仍存放在
`data/code/symbols.json` 与 `signal_words.json`：新增算子不需要手写正则，重新
索引代码仓即可。

## 构建与 diff

构建命令（日常由 `maintain.py update` 编排，幂等，已存版本跳过）：

```bash
python scripts/build_repo_snapshots.py          # 多仓 profile（min_version + main 分支）
python scripts/build_repo_snapshots.py --repo-id mooncake   # 只跑某仓
python scripts/build_repo_snapshots.py --main-only          # 只刷新 main 分支
python scripts/build_code_snapshots.py          # 旧 vllm-ascend 单仓（兼容保留）
python scripts/build_vllm_snapshots.py          # 旧 vllm 主仓（兼容保留）
python scripts/build_fork_snapshots.py          # 0day fork（--model 指定）
python scripts/build_image_snapshots.py         # 0day 镜像插件层提取（digest 锚定幂等）
```

跨版本精确定位修复引入点有两个入口：`code --per-version`（同一符号逐版本对比）
与 `diff`（两个版本同一文件的 unified diff，版本参数可带命名空间前缀跨仓对比，
`--keyword` 过滤相关差异行）。`/code/versions` 返回 `versions`（字符串列表）、
`version_details`（每版本 date/commit）与 `branches`/`main`（分支 HEAD 与日期）；
`code --version main` 可查最新代码。

磁盘开销：官方精选版本数 GB 以内，全量 tag 数 GB 以上；镜像快照只拉插件层，体积
小。快照是纯派生数据，删掉重建即可，但重建耗时较长，建议保留。
