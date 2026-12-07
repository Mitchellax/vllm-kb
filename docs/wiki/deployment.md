# 部署形态

这页说明容器部署的镜像分层、挂载清单与存算分离（数据和算力分开部署）。
一键拉起的操作步骤在[快速开始](../quickstart.md)，日常更新在
[运维手册](../operations.md)。

## 镜像分层

只有两个自建镜像，其余用官方镜像：

| 镜像 | 内容 | 为什么单独分 |
|---|---|---|
| `vllm-kb/kb`（docker/kb.Dockerfile） | vllm_kb 代码 + scripts + 核心依赖 | 检索 API、审核工作台、构建流水线共用一个镜像，command 区分 |
| `vllm-kb/ppocr`（docker/ppocr.Dockerfile） | paddlepaddle CPU + paddleocr + FastAPI | paddle 链 pin numpy<2，与主镜像的 lancedb 链互斥，物理隔离后两边依赖都干净 |
| `vllm/vllm-openai`（官方） | vLLM 推理服务 | 跑 embedding（bge-m3）与 OCR 视觉模型；昇腾环境换成 vllm-ascend 镜像 |

构建期需要网络拉 pip 包；离线环境先在有网机器 `pip download -r requirements.txt
-d wheels/`，Dockerfile 里改用 `pip install --no-index --find-links wheels/`。
ppocr 镜像构建时预热下载模型权重（约 23MB）到 /models 层，运行期即可离线；
完全离线构建时把权重目录提前放进构建上下文挂到 `PADDLE_PDX_CACHE_HOME`。

## 挂载清单

`data/` 与 `config.json` 全部由宿主机挂载，镜像与容器是无状态的——重建镜像、
重建容器、快速重拉都不动数据。

| 挂载 | 容器内 | 读写者 |
|---|---|---|
| `data/`（整体） | `/app/data` | kb-build 写；kb-api 只读（审核台除外，写 review 库与覆盖层） |
| `config.json` | `/app/config.json` | 所有服务读；审核台配置中心会写（注意不要挂成只读） |
| `ppocr-models`（命名卷） | `/models` | ppocr 引擎权重缓存 |

按服务拆分看，kb-api 最小必需集是 `lancedb/ + kb.sqlite3 + code/ +
compatibility/ + graph/`（检索只用这些）；跑审核台才需要 `assets/、parsed/、
review.sqlite3、secrets.local.json`；`imports/` 只有构建机需要。单机部署不分拆，
整目录挂最简单。

两个平台细节：Kùzu 图库在 Windows 上是单文件、Linux 上是目录，跨平台搬迁数据
后重跑一次 `graph`（分钟级）；数据目录不要放在 OneDrive 等同步目录下（文件锁
会导致 LanceDB 写入报错）——容器内路径天然规避了这个问题。

## 资源与端口

kb-api / kb-review / ppocr 是纯 CPU 服务（ppocr 每 worker 约 200~400MB 内存，
`PPOCR_WORKERS` 控制并行度）；两个 vLLM 服务需要 GPU（NVIDIA 默认，昇腾换镜像
并挂 `/dev/davinci*`，compose 里有注释位）。对外端口：kb-api 8000、kb-review
8010 必须开放；embedding 8200 / ocr 8201 / ppocr 8100 仅为调试方便发布，可以
收回只留 compose 内网。

## 存算分离

知识库的数据（向量、索引、图，全量 4~6GB）可以放在独立的服务器上，使用方只
部署 skill（两个文件，约 68KB，零依赖）通过 HTTP 查询。这是 `client.py --base`
或 `VLLM_KB_BASE` 的用法，也是容器化部署的自然形态：kb-api 容器就是"存"侧。

两个辅助脚本服务这个场景：

- `scripts/deploy_remote.py`：生成去密钥的远程最小 config、打只读 API 数据包
  （可按需含 assets/imports/parsed）、打印远程部署步骤清单；
- `scripts/pack_migrate.py`：迁移打包"重嵌入最小集"（canonical + 业务数据，
  不传向量库），目标机器解包后 `build_kb.py --rebuild` 重新嵌入——用于换
  embedding 模型或向量化数据瘦身迁移。

`VLLM_KB_DATA_ROOT` 环境变量把 `data/*` 相对路径整体重定向到远程数据根，是
"API 与数据不同机"部署的开关。
