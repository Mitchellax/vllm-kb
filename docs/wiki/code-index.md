# 版本化代码仓

`code` 命令能按部署版本定位源码（`文件:行号`），靠的是预先建好的版本化快照与
符号索引。这页说明快照的组织方式与四套命名空间。

## 命名空间

`data/code/` 下按四套命名空间存放快照，检索时用 `--repo` 切换：

| 命名空间 | 目录 | 内容 |
|---|---|---|
| 官方（默认） | `zips/` + `snapshots/` | vllm-ascend 各版本源码，默认取 config.code.versions 精选版本 |
| `--repo vllm` | 同上（vllm 主仓） | 对应 vllm 主仓版本，由配套矩阵映射 |
| `--repo fork:{model}` | `forks/{model}/` | 0day 模型开发分支，按镜像锁定 commit 拉取，与官方版本物理隔离 |
| `--repo img:{tag}` | `images/{tag}/` | 0day 镜像内实际部署的 vllm-ascend 插件源码（只拉插件层，约 23~101MB） |

fork 与镜像命名空间解决的是同一件事：特殊版本的代码在官方 GitHub 仓拿不到，
只能按镜像锁定的 SHA/层提取。PR 采集会带 head 三元组（fork 仓/分支/锁定 commit），
与 fork 快照对齐。

## 符号索引

每个命名空间有独立符号索引（`index.sqlite3`）：算子名、函数名到 `文件:行号` 的
映射，外加报错字面量索引（`code --kind msg` 走它）。索引是派生数据——提取规则
升级后按命名空间重建（`--index-only`，不重新下载）。索引未命中的查询退化为
grep 版本快照。

三层签名提取（供 `signature` 命令）的符号表与社区信号词也存放在
`data/code/symbols.json` 与 `signal_words.json`：新增算子不需要手写正则，重新
索引代码仓即可。

## 构建与 diff

四类快照的构建命令（日常由 `maintain.py update` 编排，幂等，已存版本跳过）：

```bash
python scripts/build_code_snapshots.py     # vllm-ascend（--all 拉全部 tag）
python scripts/build_vllm_snapshots.py     # vllm 主仓（companion 对应）
python scripts/build_fork_snapshots.py     # 0day fork（--model 指定）
python scripts/build_image_snapshots.py    # 0day 镜像插件层提取（digest 锚定幂等）
```

跨版本精确定位修复引入点有两个入口：`code --per-version`（同一符号逐版本对比）
与 `diff`（两个版本同一文件的 unified diff，版本参数可带命名空间前缀跨仓对比，
`--keyword` 过滤相关差异行）。

磁盘开销：官方精选版本数 GB 以内，`--all` 全量 tag 数 GB 以上；镜像快照只拉
插件层，体积小。快照是纯派生数据，删掉重建即可，但重建耗时较长，建议保留。
