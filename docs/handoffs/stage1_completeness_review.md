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

本轮新增代码的最终全量组合验证待记录。此前的 599 项属于本轮修复前的线上组合，不能用于证明本轮新增代码通过。

## 仍属于合并后资产 Gate 的工作

- 选择并固定正式 Main/Frozen Sub 模型与不可变 revision，核验许可、文件 hash、模板和设备/dtype。
- 接入受控函数/仓库小样、镜像与 oracle 映射；验证缺陷态失败、参考恢复通过及回归覆盖。
- 执行真实 Local 与具备凭据时的 Hybrid 请求，以及 LoRA 加载、重载和最小训练接口预检。
- 核对 Local Teacher 与目标 Main 的 tokenizer、序列化输入和工具模板兼容性。现有 HTTP 适配仅保证应用调用；没有原生 token 和已登记 tokenizer 时明确拒绝 SFT 导出，不将重新分词的文本伪装成实际生成段。
- 通过后由 A 发布 `stage1-accepted`。当前未合并 main、未下载正式资产、未进入 Stage 2。
