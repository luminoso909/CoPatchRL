# Stage 1 完整性审查

stage / owner：Stage 1 / A 统筹；A/B/C 各自修改归属文件。

基线：`55de86356e010dd2db374b7093d83f68ec788804`。本轮起点为 A `f4ce2fc`、B `12ba149`、C `2acd611`；对应 PR #4、#3、替代 PR #5。原 PR #2 保留历史记录。

## 审查范围与修复归属

| 实施方案 | 本轮审查结论与实现 | 所有者 / 证据 |
| --- | --- | --- |
| §3–4 动态编排、三 Frozen Sub、固定/单体基线、事件与恢复 | 原实现已有状态隔离、预算、JSONL/SQLite 和恢复测试；补配置入口与内容指纹验证，单体/固定流程无需 Main 配置。 | B：`harness/`、`models/`、`tests/test_harness_*`、`tests/test_app_completeness.py` |
| §5 本地/在线适配与模型身份 | 保留本地冻结和 API 错误/用量记录；评测核对声明与实际模型、adapter、prompt、工具、用例和镜像指纹。 | B：`app/config.py`、`app/evaluation.py`、`models/local_qwen.py` |
| §6 函数/仓库执行与独立评分 | 补独立宿主 oracle 仓库路径，验证初态失败、正确修复、回归与伪造报告；Docker setup/run 使用共享期限，强制清理采用有限安全宽限。 | C：`execution/grader.py`、`sandbox.py`、`tests/test_execution_completion.py` |
| §6 / §16 快照与恢复 | 补快照原子持久化及跨进程读取；首次实际修订和最终提交快照分别保留，恢复后继续使用同一身份。 | C：`workspace.py`；B：`harness/execution.py` |
| §7 任务/SFT/GRPO 三类资产清单 | 补任务 split/引用 hash、Teacher/事件/接受记录、token/mask 与计数一致性验证。Local Teacher 原始事件可直接抽取经审核的 SFT 行；合成任务与真实模型执行分开标记。原有来源导入、补丁方向、题族/仓库族去重保留。 | B：Main 原始事件；C：`data/manifests.py`、`tests/test_data_manifests.py`、原 ingest/dedupe/validate 测试 |
| §8 Main-only SFT | 补配置驱动运行、accepted Main 决策输入、实际本地模型载入、消费游标、checkpoint 和 adapter 导出。 | A：`training/runner.py`、`tests/test_training_run.py` |
| §9 GRPO 与 §11 恢复 | 补四条新鲜独立采样的运行流程、SFT 起点核验、失败/零优势处理、更新前事实落盘和中断费用记账；冻结 Sub 权重在任务间复用。 | A/B：训练运行器与 `app/training.py`；数值/冻结/恢复测试 |
| §12 冻结对照 | 补 `evaluate` 实际装配；条件与实际内容匹配，冻结上下文与资源限制。A 导出的 lineage 绑定实际 checkpoint/adapter，B 核验 C/D 共同 SFT 起点；重试独立 episode、恢复不重复执行，Local/Hybrid 和函数/仓库分开。 | A：`training/lineage.py`；B：`app/evaluation.py`；C：`evaluation/command.py` |
| §13 指标、分母与完整费用 | 修正基础设施失败被排除在主分母、重试只算最后一次等问题；首次修订与最终独立评分进入 fix/regression，公开反馈绑定最终 code hash。 | C：`metrics.py`、`runner.py`；B 评测桥 |
| §13 行为与报告 | 从完整事件计算角色调用、token/未知用量、动作合法率、测试后再次委派和耗时；按条件/层/模式/种子输出 JSON/CSV/SVG。未观测量保持 NA。 | C：`behavior.py`、`reports.py`、`tests/test_eval_behavior.py`、`test_eval_completion.py` |
| §16–19 工程、所有权与交接 | 不改公共 Contracts 或依赖锁；各职责补丁进入各自 PR，更新三份交接及本文件。代码审查与阶段 Gate 分开记录。 | A/B/C handoffs；本轮最终集成记录 |

当前原生 GRPO 与可信仓库评分的具体选择见 [ADR 0002](../ADR/0002-stage1-training-and-grading.md)。

## 验证状态

- [x] 对照 V2.1 完成主线完整性审查，修复项按 A/B/C 文件所有权拆分；交叉审查覆盖数据来源、模型身份、评分、恢复与费用。
- [x] 三方组合无冲突；`uv lock --check`、`uv sync --locked --group train`、Ruff 和格式检查通过（102 个 Python 文件）。
- [x] 2026-11-17 全量 Docker 验收：**711 passed，0 failed，0 skipped，30 warnings，78.28 秒**。JUnit 独立核对 tests=711、errors=0、failures=0、skipped=0；测试后无遗留 `copatch-*` 容器。
- [x] `copatch`、`train`、`evaluate` 帮助入口验证通过；实际运行入口由自动化测试覆盖。
- [x] 三个 PR 已合并 main；合并后全量 711 项通过，C 真实题面修复后最终 743 项通过。
- [x] 正式模型/受控数据与镜像已登记，真实接口及最小训练兼容原型见 [Stage 1 Gate](stage1_gate.md)；保留 BF16/MPS GRPO 与 FP32/MPS 内存限制。
- [x] 真实 Main → Harness → Planner → observation/checkpoint 已通过，Stage 1 发布条件已审查；交接见 [Stage 1 Gate](stage1_gate.md)，发布以远程 `stage1-accepted` 标签确认。

以下为本轮实际受测代码版本。之后的交接结果提交只修改文档，线上最终 head 与再次核验结果以三个 PR 的说明为准。

| 成员 | PR | 受测代码提交 |
| --- | --- | --- |
| A | #4 | `160db75c982379fc8a6c4af9d0a34fc05e1e4576` |
| B | #3 | `4711878e0fc3c367977e2f22c81df9f4ce1f8def` |
| C | #5 | `52d780d21ea2a1240f0a21e492bb07becade5242` |

受测组合 commit 为 `bbe8ea351da21ee7d2a10920ab67f7f976d8069c`，文件树为 `a3e598a6e5ffc11a1a2c3f07d7e32cc90de8ccbc`。该组合提交只在本地审查副本中，复现时组合上表三个公开提交即可。此次修改保留三个线上起点的历史，C 的原始 `2acd611` 及其作者历史仍是 #5 的祖先；没有改写历史。公共 Contracts、AGENTS 和依赖锁本轮未改；A 仅补 Ruff 的包归属配置，避免独立分支与完整包导入排序不同。

实测包含真实 Docker 的函数/仓库初态、修复、回归、伪造输出、超时与清理；随机小模型的 SFT 更新/精确恢复、GRPO 数值/冻结参数检查；完整配置驱动的四条 GRPO 采样、宿主评分和 Manifest 再核验；Local Teacher 原生事件到审核 SFT 数据；评测 CLI、冻结身份、重试成本、首版评分和恢复。固定 logit 偏置的贯通用例只验证程序链路，四条同奖励轨迹不更新参数；非零优势更新另由数值测试验证。以上不证明正式模型能力或 Benchmark 成绩。

30 条警告为 Transformers 弃用提示（29）和 PEFT 的 Conv1D LoRA 配置提示（1），未当作失败或跳过。原始日志、环境与摘要 hash 见 [证据摘要](stage1_completeness_evidence.txt)。

## 可复现命令

准备已安装的 Python 3.11、uv、Docker、依赖缓存和两份开发镜像。以下命令不会拉取正式资产；离线缓存缺失时应停止并准备依赖，不把缺失项跳过后宣称全量通过。

```bash
git clone https://github.com/luminoso909/CoPatch-RL.git CoPatch-RL-stage1-review
cd CoPatch-RL-stage1-review
git switch -c codex/stage1-review 55de86356e010dd2db374b7093d83f68ec788804
git merge --no-ff --no-edit 52d780d21ea2a1240f0a21e492bb07becade5242
git merge --no-ff --no-edit 4711878e0fc3c367977e2f22c81df9f4ce1f8def
git merge --no-ff --no-edit 160db75c982379fc8a6c4af9d0a34fc05e1e4576
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
uv lock --check
uv sync --locked --group train --python 3.11 --no-python-downloads
uv run --locked --group train ruff check src tests
uv run --locked --group train ruff format --check src tests
export COPATCH_DOCKER_TESTS=1 COPATCH_B_DOCKER_TESTS=1
export COPATCH_B_DOCKER_IMAGE="$(docker image inspect --format '{{.Id}}' python:3.11-slim)"
uv run --locked --group train pytest -q -ra --junitxml=pytest.xml
```

## 合并后资产 Gate 交接

- [x] 固定 Main/Frozen Sub 模型、revision、许可、文件/模板哈希，见 [资产登记](../ASSET_REGISTRY.md)。
- [x] 受控函数/仓库小样及镜像实跑通过，包含完整 F2P/P2P、参考恢复与回归负例。
- [x] 真实 Local/Hybrid 调用、LoRA 加载/重载/反传和 CPU FP32 单 token 兼容原型已验证；不声称正式训练通过。
- [x] Native Local Main 的原生 token、模板与同模型 tokenizer revision 保留；不将 HTTP 文本重分词冒充原生 SFT 生成段。
- [x] 实际工具接线通过，具备发布 `stage1-accepted` 的条件；精确发布提交以远程标签为准。Stage 2 未启动。
