# 设计与实施：数据输入侧 adapter 层重构

状态：**已实施**（2026-12-04）。本文记录对 `vllm_kb/sources.py`（原 2460 行单文件）
的坏味道评估结论与重构方案——拆包、FileSource 中间层、拉取能力契约、配置键声明。

## 1. 评估结论（重构前）

继承结构是**扁平的单一基类**：`BaseSource` 下直接挂 7 个适配器
（github / markdown / pdf / image / excel / word / html）。工厂（`_REGISTRY` +
`register_source` / `create_source` / `build_sources`）**原本就存在**——问题不在
工厂化，在继承结构与契约。主要坏味道：

1. **pull 契约不齐**：抽象签名无参，实际三种形态（Github 五参 / 文件型死参数
   `max_issues` / ImageSource 空壳）；消费端被迫 `isinstance(src, GithubSource)`——
   能力检测被写成类型检测；
2. **BaseSource 角色混杂**（refused bequest）：文件型通用件（OCR 注入/资产登记/
   脱敏）放在基类，GithubSource 继承一堆用不到的方法；ImageSource 用空实现
   满足抽象——能力被建模成了类型；
3. **文件型五连拷贝**：pull 的"发现→复制→登记"主体、`_assets_dir` 六份、
   `_parsed_dir` 五份、`import_dir` 五份（Excel 还叫 `import_path`）；
4. **解析三胞胎**：`_write_tables` ×3、`_doc_from_extract` ×2；
5. **god module**：2460 行；Word 解析器（`_word_*` 16 个函数）事实上是独立模块；
6. **配置契约隐式**：`cfg.get("path")` 字符串键散布，`SourceCfg` extra=allow 下
   拼错键静默无效。

已经做对的（保留不动）：注册表工厂、doc_kinds 声明表 + source_files 发现骨架、
test_doc_kinds 护栏。

## 2. 实施（2026-12-04）

**拆包**（`sources.py` → `sources/` 包，对外导入路径不变）：
`base.py`（抽象基类）、`common.py`（资产缓存/复制/发现装配/标题策略/schema 位）、
`file_base.py`（FileSource 中间层）、`github.py`、`markdown.py`、`pdf.py`、
`excel.py`、`word.py`、`html.py`、`image.py`、`word_parser.py`（Word OOXML 纯函数
解析器）、`__init__.py`（注册表工厂 + 全量 re-export，`from vllm_kb.sources import
MarkdownSource` 等全部兼容）。

**FileSource 中间层**：收敛 `kind`（必填类属性）、`import_dir`（统一命名，
Excel 的 import_path 一并修）、`_assets_dir`/`_parsed_dir`、**统一 pull()**
（发现→复制→登记；子类差异 = `pull_noun` 日志名词 + `_empty_hint()` 旧格式
指向性提示覆写）。五份 pull 拷贝归一，五个子类各删 30-60 行。

**拉取能力契约**：`pull(limit)` 为唯一抽象（limit 仅网络型生效，文件型显式收下
不使用）；增量/补差/单条补拉成为**显式能力方法**——`pull_incremental(limit, since)` /
`pull_missing(limit)` / `pull_numbers(numbers, force, limit)`，BaseSource 默认实现
= `self.pull(limit)`（文件型语义：增量就是幂等重扫导入目录，保持旧行为），
GithubSource 覆写为真正的时间窗增量等。**pipeline 的 isinstance 分支全部删除**，
按调用意图直接分派（numbers > missing > incremental > 全量，与 GithubPuller 内部
优先级一致）。ImageSource 保持 BaseSource 直继承（能力源不是文档源）。

**配置键声明**：`CONFIG_KEYS: ClassVar[dict]`（key → 一句话说明）成为配置契约的
唯一权威，构造时对 extra 未知键软告警（不报错，向前兼容）。github 23 键、
image 15 键（ocr_*）、文件型 path + 各自特有键全部声明。

## 3. 验证

- 全量测试（含新增的能力契约/配置键测试）全绿；
- 仓外实测（隔离数据根）：真实 GitHub 拉 50 条 vllm-ascend issue
  （checkpoint/canonical/上限核对）+ FileSource 统一 pull 幂等（3→0→3）+
  增量能力方法真网演练——每个大步骤后各跑一轮，测后清理。

## 4. 已知遗留（记录不阻塞）

- ~~`GithubPuller` 的 raw/checkpoint 不经 `VLLM_KB_DATA_ROOT` 重定向~~
  **已修复（2026-12-07）**：GithubPuller/GithubSource/recanonicalize 透传
  `app_cfg`，提供时经 `AppConfig.resolve` 解析 raw/checkpoint（数据根重定向
  对 github 源生效，与文件型来源一致）；未提供 app_cfg 保持 project_root
  直拼的旧形态（既有调用零改动）；
- `_sha_cache_file()`（common.py）写 `PROJECT_ROOT/data/parsed/.file_sha.json`，
  同样不随数据根重定向——容器部署时缓存不跨重建共享（无害）；
- Word/Html 的 `_write_tables`、Pdf/Word 的 `_doc_from_extract` 三胞胎未收敛
  （表格 JSON 结构有差异，收敛需先 diff 结构）——收益中等，挂起待按需处理。
