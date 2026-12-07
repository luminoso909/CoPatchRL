# CoPatch-RL · AGENTS.md

先读[项目总体方案 v3](docs/项目总体方案_v3.md)（v1 旧版留存于 [项目总体方案](docs/项目总体方案.md) 仅作历史对照）。修改运行行为时，从 [CLI](src/copatch_rl/cli.py) 和 [Agent 循环](src/copatch_rl/agent.py) 追踪调用。修改训练时，核对[公共契约](src/copatch_rl/contracts.py)和[训练配置](configs/training.toml)。

## 项目范围

- Main 用 `Qwen3-1.7B` + LoRA（仅更新 Main LoRA，零工具，只输出 1 行诊断 + YAML 分层 DAG；GRPO 采样 `T=1.0`，评测/回放 `T=0`）。5 个 Sub-Agent（`searcher` / `planner` / `coder` / `reviewer` / `tester`）默认共用冻结的 DeepSeek API（`deepseek-flash`，关闭思考，`T=0`，零梯度，本地对照显式使用 `--sub vllm`），持有 `Read/Write/Edit/Glob/Grep/Bash` 6 个基础工具，在双层 Harness 下最多运行 3 轮（真绿灯早停）。
- 数据集采用 `SWE-Gym`（Train 80 + SFT 无容器文本扩增 100 + Dev 20）与 `SWE-bench Verified`（Held-out 50，封存至 Stage 6 统一揭晓）。候选容器启动前必须清理残留 Git 历史，交付补丁须在 `base_commit` 干净副本真正 `git apply` 后逐文件核验哈希。
- 实验对照为 `B0`（强手写规则流：T1 `S->C->T`，失败 T2/3 `[S,R]并行->C->T`）、`B1`（全员串行流）、`B2`（裸 1.7B 零样本动态 DAG）、`B3`（1.7B 仅 SFT，兼作冻结参考策略 $\pi_{\text{ref}}$）与 `B4`（从 `B3` 串行起训的多轮 GRPO，带拓扑级 KL 约束）；可选在 10 道 Hard 题做 `B0+API` vs `B4+API` 成对迁移对比。训练与保留集评测分开，实验记录注明题目、组别、起始权重和评分口径。

## 模块与分支

- [模型接口](src/copatch_rl/models/project.py)负责推理，[项目工作区](src/copatch_rl/execution/project.py)负责落盘与 Docker 公开检查，[训练模块](src/copatch_rl/training)负责 LoRA、采样、更新与恢复。公共契约或依赖变更需核对调用方和相关测试。
- 在同一个主题分支推进，需要隔离改动时使用独立 worktree。多人或多个 Agent 协作时，分清文件所有权。

## Python 习惯与代码质量

- Python 3.11；4 空格；双引号；Ruff 行宽 100；`snake_case` 函数变量、`PascalCase` 类。
- 可读、直接、**最小必要抽象**：有状态才用类，无状态逻辑用函数；少做多层包装、无意义继承和多余文件。
- 公共接口加类型标注；内部数据优先 `dataclass`，跨模块 Schema 用 Pydantic；使用 `pathlib.Path` 和明确异常类型。
- 标准库 → 第三方 → 包内导入；不使用通配符导入，不修改 `sys.path` 规避工程结构。
- 通过参数配置、环境变量传入路径/Key；不硬编码本机目录、密钥或模型 revision。
- 错误必须显式处理：拒绝裸 `except:`、静默 fallback、伪造成功结果；日志脱敏。
- 算法类逻辑要检查 token/mask/logprob、shape/dtype、grad 与 Checkpoint，Sub-Agent 不能接收梯度。
- 修改前先列 `files_to_change` 与 `tests_to_run`，只做与任务直接相关的最小改动，不附带全局重构。

## 测试、证据和安全

- 每次修改后运行相关 `pytest`；提交前通过 `uv run ruff check src tests`、`uv run ruff format --check src tests`、`uv run pytest -q`。
- Mock 与真实模型调用分开记录；只有实际运行过的代码、测试和训练结果才可以称为“完成”。
- 候选代码只在 Docker 隔离区执行。模型可以看到规格、候选源码和公开检查反馈。隐藏评测数据留在评分端，训练只消费评分回执。
- JSONL 保存事件事实；SQLite 保存可重建索引与任务元数据；重放和恢复必须有测试。
- 模型权重、完整缓存、私测、`.env`、SQLite 运行文件、私有轨迹不进入 Git；只共享下载命令、Manifest、修订号、hash 与相对路径。
- **禁止** 为通过测试而改 Benchmark 真值、剔除失败任务、在测试集上调超参，或用伪造日志替代真实 RL Rollout。

按[阶段安排](docs/项目总体方案_v3.md)登记实际完成的工作。公开 `tester` 双检通过、补丁真实应用校验与官方独立评分分别记录。
