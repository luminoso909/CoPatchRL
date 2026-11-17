# Stage 1 · B 交接

> 下文保留该成员 PR 交付时的历史状态。三个 PR 已合并；合并后的资产、真实接口、最终 743 项测试与设备限制以 [Stage 1 Gate](stage1_gate.md) 为准。

本轮最终三方组合验收已通过：**711 passed / 0 failed / 0 skipped**（全部 Docker 开关开启）；锁文件、Ruff 和格式检查通过。B 受测代码为 `4711878e0fc3c367977e2f22c81df9f4ce1f8def`，后续本交接结果提交只修改文档。三方审查矩阵、环境与复现命令见 [完整性审查](https://github.com/luminoso909/CoPatch-RL/blob/stage1/a-training/docs/handoffs/stage1_completeness_review.md)。最终线上 head 见 PR #3；尚未合并 main 或发布 Stage Gate。

本轮按 V2.1 第 3–5、16–19 章完成 B 的代码完整性审查并补齐配置入口。所有改动仍为 Stage 1 工程实现；未合并 main、下载正式资产或启动 Stage 2。三方统一审查与测试已通过；完整项目 Gate 仍需负责人合并，并按 PLAN 执行资产预检。

| 字段 | 记录 |
| --- | --- |
| stage / owner | Stage 1 / B |
| branch | PR 分支 `stage1/b-harness`；本轮审查分支 `codex/stage1-b-completeness` |
| base_commit | 本轮基于线上 B `12ba14956bba227dc93c214ebe185ff78a243719`；PR 共同 V2.1 main 基线 `55de86356e010dd2db374b7093d83f68ec788804` |
| final_commit | `git log -1 --format=%H -- docs/handoffs/stage1_b.md`；PR head 为最终依据 |
| summary | 配置驱动 train/evaluate、A 训练 runtime 装配、冻结 Condition 与实际资产核验、首版独立评分、attempt/恢复隔离、事件指标与单体/固定配置 |
| changed_files | 本轮 `app/{cli,config,training,evaluation}.py`、`harness/{execution,workflow}.py`、`models/local_qwen.py`、`tests/test_app_completeness.py`、本交接/证据和 `docs/demo.md`；以 `git diff --name-only 12ba149...HEAD` 复核 |
| tests_passed | B 独立树 227 passed / 36 skipped；专门组合 Docker 回归 80 passed / 0 skipped。命令、数量及覆盖边界见 [证据记录](stage1_b_evidence.txt)。B 单独树显式跳过未合入 A/C 的测试；独立组合树实际执行跨模块与 Docker 用例。 |
| evidence_paths | [使用与配置](../demo.md)、[新应用集成测试](../../tests/test_app_completeness.py)、[C 执行测试](../../tests/test_harness_execution_c.py)、[Docker/训练桥测试](../../tests/test_harness_execution_docker.py)、[模型测试](../../tests/test_models_local.py)、[存储测试](../../tests/test_harness_storage.py) |
| risks | 正式 Qwen 4B、在线 Hybrid、正式仓库资产与吞吐尚未验收；随机模型和手写 fixture 只证明工程机制；三方最新代码已统一复测，证据见本页顶部 |

## 完整性映射

| 实施方案要求 | 审查结果与本轮补齐 | 证据 |
| --- | --- | --- |
| 3–4：Main + 三个冻结 Sub、固定/单体基线 | 已有动态、固定、单体循环与权限隔离；补齐单体/固定 TOML 无须 Main 配置，Sub 可运行级共享权重且 episode/session 独立 | `test_harness_runtime.py`、`test_app_completeness.py` |
| 4：同条件公平比较 | 新 `evaluation_identity` 绑定实际模型内容、tokenizer/adapter、Prompt、工具/实现、解码、上下文/文件截断、执行资源、费用规则、镜像和公开/私有用例；C/D 只允许 Main LoRA 差异；校验 A 导出 sidecar 的实际 SFT 来源及 adapter 权重/config hash | Condition 变异拒绝与生效默认值归一化测试 |
| 5：Local/Hybrid 与 Main LoRA | 已有本地离线加载、精确 token/logprob/mask、冻结 Sub、HTTP 用量/重试；新增本地内容指纹用于恢复，训练桥拒绝第二处加载 Main adapter | 随机模型、LoRA 更新/重载、同路径资产变更测试 |
| 16：命令与最小抽象 | `copatch train --stage sft\|grpo --config [--resume]` 接 A 控制器；`copatch evaluate --config` 接 C 控制器；`inspect --episode-id` 可用 | CLI 委派及真实 evaluate → C Runner → B/C 执行链 |
| 17：可重建事件、恢复与错误 | 已有 JSONL/SQLite/检查点/互斥/歧义边界；补充 `env_seed`、首版 snapshot、实际资产指纹、attempt 独立身份；宿主初始化 I/O 错误以 INFRA_ERROR 进 journal | 持久化、同 attempt 恢复无额外调用、新 attempt 独立、错误脱敏测试 |
| 18：训练接线 | 新 `build_training_task` 共享 A Main/tokenizer，运行级 `client_cache` 复用冻结 Sub，每条独立 backend/workspace；私有评分在 episode 后执行 | 四条随机 Main 真实采样 + Docker 评分；已有 A GRPO/B 采样/C 评分数值更新测试 |
| 13/18：评测指标可测 | 首次修改源码的候选独立冻结并在结束后评分；终稿公开通过必须绑定相同源码；完整事件交 C 统计角色调用、tokens、合法动作、墙钟 | Docker repair 首版失败/终稿成功、恢复首版保留、C telemetry |
| 16–19：所有权与阶段 | 未修改 Contracts、依赖锁或 A/C 实现；新增对接 API 懒加载，由独立组合树验收；未下载正式资产 | Git 文件清单、Ruff、pytest 与本记录 |

## 已冻结的跨模块接口

- A CLI：`training.runner.run_training(config_path: Path, *, stage: str, resume: bool=False) -> dict`。
- B 训练桥：`app.training.build_training_task(task_path, runtime_config_path, grader_path, *, model, tokenizer, artifacts, temperature, top_p, client_cache=None) -> (TrainingAdapter, TaskSpec, RunConfig)`。A 校验 Main 资产身份与 Manifest，管理优化器、G=4、策略版本和 checkpoint；每步可更新 `policy_version` 与 seed。runtime Main 不得另设 adapter_path。Local Teacher 原生 action 的 Teacher/tokenizer 身份来自已加载客户端，C helper 要求逐条审核后导出；目标 Main tokenizer 兼容性仍须资产 Gate 核验。HTTP 缺原生 token 段时不可导出 SFT，不伪造或重分词。
- A adapter 来源：`training.lineage.load_lineage(adapter_path)` 校验 `copatch_lineage.json` 与实际权重/配置 SHA；B 再校验 Main base，并由 SFT/GRPO 导出记录推导 Condition.sft_origin，不能仅信任评测声明。
- C CLI：`evaluation.command.run_evaluation(config_path: Path) -> dict`。C 拥有任务/条件 Manifest、journal、重试与报告；B 不复制这些控制逻辑。
- B 评测桥：`build_evaluation(task_paths, runtime_path, grader_paths, artifacts, run_id) -> (harness, grader)`。harness 可接第四个 `Attempt`；其 run_id 必须与 C Runner 一致。每个 group/layer/mode 使用独立 runtime/artifacts，attempt 编号参与 episode 身份。
- C 私有 loader：`execution.grader.load_task(path)` 要求 schema_version/task_id；C `Frozen.purpose` 支持 `submission` 与 `first_revision`。私有路径/用例只供宿主，不进入 TaskSpec.public_view 或模型消息。
- C 事实统计：`evaluation.behavior.summarize_events(events)` 读取完整 B 原事件；B 把结果交 `Outcome.telemetry`，`initial_pass/public_pass` 均来自真实测量，未知保留 null。

`execution.initial_root/public_suite` 支持唯一 `{task_dir}` 占位符；其余路径仍相对 TOML，避免每条任务复制同一模型配置。训练/评测要求内置执行 loader 和不可变镜像 SHA；普通可信 `run` 保留已有工厂接口。

## 验证边界与交接顺序

本轮专门组合测试使用随机 tiny Qwen、手写函数/公开及私有 fixture、已缓存 Python Docker 镜像。实际执行了模型 forward/采样、LoRA 数值更新、C Docker 评分、首版与终稿分离、CLI 入口、恢复及新 attempt。合成客户端与随机模型记录为工程测试，不是正式 RL 或 benchmark 结果。没有付费在线调用，也没有正式模型、数据、任务镜像下载。

B 独立 PR 不混入其他成员提交；A 已统一组合 A/B/C 最新代码、运行全量 Ruff/pytest/Docker 并更新审查证据。当前用户授权只更新 PR，不合并 main、不进入 Stage 2。先前关于 C Outcome 不支持未提交/未知成本、仓库独立评分未完成、CLI 未接线的旧阻塞已由本轮 A/B/C 协作替换；正式资产 Gate 仍未执行。

Local 推理逐 token 完整前缀 forward 的正式 4B 性能待预检，内核中途不能安全强杀；HTTP DNS/初始 TCP 仍受操作系统期限约束；Docker强制清理有五秒安全宽限。运行中配置/模型资产必须冻结，重建客户端会重新校验内容。训练中的 Main 身份与 checkpoint 完整性由 A 校验，不能用 B 的声明 revision 替代正式资产登记。
