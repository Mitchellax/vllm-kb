# DeepSeekV4-flash-0731 镜像版本证据（2026-12-28）

背景：`DeepSeekV4-flash-0731` 是仍在大批量存量局点使用的 0day 分支镜像，不随
新版本升级；矩阵此前只有 `vllm=0.25.1 / cann=9.0.1 / vllm_commit`，缺
`pytorch`/`pytorch-ascend` 与 vllm-ascend 自身版本。build-info 层扫描取不到
（镜像本身无 collect.py/build-info 小层），因此按源码层 + dist-info 做了人工核对。

## 镜像与结论

- 镜像：`quay.io/ascend/vllm-ascend:DeepSeekV4-flash-0731`（及 `-a3`、`-a3-openeuler`、`-openeuler`）
- 代表 digest：`sha256:1a7dc241ffafad36017d74d8076a95601590bd9972304a49aa2dc6d2c316a401`
- 镜像构建时间：2026-08-03 17:00 UTC（4 个平台 tag 均在此前后）
- base：Ubuntu 22.04 + Python 3.12.13 + CANN 9.0.1 + `SOC_VERSION=ascend910b1`

| 组件 | 版本 | 证据 |
|---|---|---|
| vllm | **0.25.1**（`0.25.1+empty`） | 镜像源码层 L9：`VLLM_TAG=v0.25.1` + `vllm/_version.py`（`commit g752a3a504`）；`vllm_commit=752a3a504485790a2e8491cacbb35c137339ad34`（2026-07-12） |
| vllm-ascend | 分支 **`releases/v0.25.1rc`**，commit **`50e0ce60849a7b6fe6f94e1de085b6fc06e7006d`** | 镜像源码层 L11：`.git/HEAD -> refs/heads/releases/v0.25.1rc`、`.git/refs/heads/releases/v0.25.1rc`；commit 2026-08-02，提交信息 `[v0.25.1rc][BugFix][Frontend] Support DeepSeek V4 0731 reasoning effort (#13314)` |
| vllm-ascend 包版本 | `0.19.1rc2.dev1265+g50e0ce608` | L11 `vllm_ascend/_version.py` / L12 `vllm_ascend-*.dist-info/METADATA`；浅克隆下 setuptools_scm 取到旧 tag，实际代码是上述分支 commit，以 branch/commit 为准 |
| torch | **2.10.0**（`2.10.0+cpu`） | L11 `requirements.txt` 要求 `torch==2.10.0`；L12 安装后 `torch/version.py` = `2.10.0+cpu` |
| torch_npu | **2.10.0.post2** | L11 `requirements.txt` 要求 `torch-npu==2.10.0.post2`；L12 `torch_npu/version.py` = `2.10.0.post2` |
| torchvision / torchaudio | 0.25.0+cpu / 2.10.0+cpu | L12 dist-info |
| triton / triton_ascend | 3.2.0 / 3.2.1 | L12 安装 / dist-info（`triton` 后安装 `triton-ascend==3.2.1`） |
| Mooncake | 0.3.11.post1 | 镜像 build ARG `MOONCAKE_TAG=0.3.11.post1`（源码构建） |
| memfabric_hybrid / memcache_hybrid | 1.1.3 / 1.1.3 | L12 dist-info |
| transformers | 5.14.1 | L11 `requirements.txt` |
| CANN | 9.0.1 | 镜像 env（`CANN_VERSION` 未设，路径 `/usr/local/Ascend/cann-9.0.1`） |

> 注意：L10（安装 vllm）阶段曾装过 torch 2.13.0+cpu，L12（安装 vllm-ascend）按
> `requirements.txt` 降回 **2.10.0+cpu**；最终镜像以 L12 dist-info 为准。

## 证据的获取方式（可复现）

1. quay tag 列表 → 分组 → 代表 tag 的 manifest/config（`scripts/fetch_quay_tags.py` +
   `scripts/build_companion_matrix.py` 的 `fetch_image_config`）；
2. 从 config history 定位非空层：L9（77MB，vllm clone）、L10（505MB，vllm install）、
   L11（118MB，`COPY . vllm-ascend`）、L12（1001MB，vllm-ascend install）；
3. 下载 L9/L11/L12 的 blob，读 `requirements.txt`、`.git/refs/heads/...`、
   `vllm_ascend/_version.py`、`*.dist-info/METADATA`、`torch/version.py`、`torch_npu/version.py`；
4. GitHub API 核对 commit 日期/提交信息（vllm-ascend `50e0ce608`、vllm `752a3a504`）。

## 落地方式

- 结果写入 `config/companion_overrides.json`（仓库跟踪，不随 `data/` 丢失）；
  `build_companion_matrix.py` 重建矩阵时合并该文件（非空字段覆盖自动值）；
- `CompanionRow` 新增 `vllm_ascend_version / vllm_ascend_ref / vllm_ascend_commit`，
  `/companion` 的 `rows` 可直接看到；`/companion?component=pytorch-ascend&version=2.10.0.post2`
  可反查到该镜像行；
- 这类“源码层/dist-info 人工核对”只对仍活跃的 0day 版本做；其余历史缺口
  （v0.7~v0.12 的 CANN、旧 fork 的 pytorch）没有 build-info，按已知缺口保留即可，
  不必逐个大层下载。
