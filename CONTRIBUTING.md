# 贡献指南

本仓库由多人协作维护，这页约定分支、提交与合并方法。约定追求两个目标：main
始终保持可发布（测试绿、文档同步），历史线性可回溯。

## 分支模型

- `main` 是唯一长期分支，受保护：所有变更经 Pull Request 合入，禁止 force push，
  禁止直接 push（紧急修复也不例外，走 PR 但可请求加急审查）。
- 功能开发从最新 `main` 切出短命分支，合入后删除。分支命名：

  ```
  feat/<主题>     新功能（feat/ocr-parallel）
  fix/<主题>      缺陷修复（fix/fts-tokenizer）
  docs/<主题>     纯文档
  refactor/<主题> 重构（不改行为）
  test/<主题>     测试补充
  chore/<主题>    构建、依赖、CI 等杂项
  ```

- 分支存活时间以天计，不做长期分支。需要跨人并行的大型改造，拆成可独立合入的
  小步（先合配置与接口，再合实现），而不是养大分支。

## 提交信息

遵循 Conventional Commits，描述用中文，格式：

```
<类型>(<范围>): <一句话说明改动>
```

类型取 feat / fix / docs / refactor / test / chore；范围用模块或主题名（ocr、
graph、sources、docker…）。现状示例：`fix(ocr): aarch64 paddle 3.2.x PIR 加载
segfault 规避`。分支上的中间提交可以随意，合并时会被压缩（见下节）。

## 合并方法：squash merge

约定所有 PR 一律 **squash merge**（压缩合并）进 main：

- 分支上的多个提交压成一个进入 main，提交信息取 PR 标题（遵循上面的格式），
  描述里保留关键细节与测试结论；
- main 保持线性历史，没有 merge commit，回滚用 `git revert <commit>` 精确撤销
  一次变更；
- 不用普通 merge（会产生合并节点，且把分支上的 WIP 提交带进历史）；不用
  rebase merge（多提交进入 main，回溯粒度太碎）。

合并前谁负责什么：

1. **分支作者**负责：合并前把分支 rebase 到最新 `origin/main`（冲突由作者解决，
   双人冲突协商，文档类冲突以 wiki 为权威源），确认测试绿；
2. **审查者**（至少一名其他开发者）负责：确认改动范围与声明一致、无密钥与
   数据文件混入、行为变化有对应测试或文档；
3. **合并操作**：GitHub 界面选 "Squash and merge"，或命令行等效操作
   `git merge --squash <branch>` 后按 PR 信息提交。

纯文档错别字、注释修正这类一行级改动，同样走 PR（保证审查可见），不设直推
例外。

## 提交前自测

PR 描述里附上自测结论。最低要求：

```bash
python -m unittest discover tests
```

其中文档一致性测试会提取 README / 快速开始 / 运维手册 / wiki / SKILL.md 里
bash 代码块的 `python` 命令逐条验证——改了文档里的命令示例，或改了脚本参数，
都要保证这条通过。改动涉及下列内容时同步更新对应文档：

| 改动 | 必须同步 |
|---|---|
| client.py 子命令或参数 | `skills/vllm-kb/SKILL.md`、`docs/wiki/retrieval.md`（测试强制） |
| config 字段 | `config.example.json` 注释、`docs/wiki/configuration.md` |
| 来源适配器（新增/改键/改 pull 行为） | 适配器 `CONFIG_KEYS` 声明、`config.example.json` 注释、`docs/wiki/sources.md` |
| 运维流程 / maintain 参数 | `docs/operations.md` |
| 部署拓扑 / 依赖 | `docker/`、`docs/wiki/deployment.md`、`docs/quickstart.md` |

## 数据与密钥红线

- `config.json`、`data/`、`secrets.env`、`.env`、`deploy/`（迁移打包产物）均被
  gitignore，不得以任何形式提交；样例配置用 `config.example.json`。
- 提交前确认分支上没有把大文件（快照、向量库、原始数据）加入 git。

## 报告问题

issue 里附：部署形态（compose 单栈/全栈）、`maintain.py` 或服务日志片段、复现
命令。报错原文直接贴，签名检索能力同样适用于排查本仓库自身的问题。
