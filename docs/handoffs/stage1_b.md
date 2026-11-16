# Stage 1 · B 交接

本 PR 交付 B 的完整 Stage 1 实现与可复现验收，供 A/C 审查后集成。代码使用冻结的 Contracts v1；没有修改 A/C 所有文件。Stage 1 全项目 Gate 仍由 A 在三份 PR 合并、正式资产预检和接口验收后发布。

| 字段 | 记录 |
| --- | --- |
| stage / owner | Stage 1 / B |
| branch | `stage1/b-harness` |
| base_commit | `55de86356e010dd2db374b7093d83f68ec788804`，当前 V2.1 main 基线 |
| final_commit | `git log -1 --format=%H -- docs/handoffs/stage1_b.md`；完整提交以 PR head 为准 |
| summary | 完整 Agent Loop、三种角色与三种流程、权限/预算、事件/恢复、Local/Hybrid 模型、C 执行/评测桥、CLI/Web 与测试 |
| changed_files | `src/copatch_rl/{core,harness,agents,models,app}/`；`tests/test_harness_*`、`tests/test_models_*`、`tests/test_app_*`；`docs/demo.md` 和本交接/证据文件。完整清单：`git diff --name-only 55de86356e010dd2db374b7093d83f68ec788804...HEAD` |
| tests_passed | B：220 passed / 13 skipped；C+B（含 ML）：515 passed / 46 skipped；真实 Docker：4 passed。Ruff / format 全部通过；详见 [命令证据](stage1_b_evidence.txt)。 |
| evidence_paths | [使用文档](../demo.md)、[运行循环测试](../../tests/test_harness_runtime.py)、[C 执行集成](../../tests/test_harness_execution_c.py)、[真实 Docker](../../tests/test_harness_execution_docker.py)、[本地模型](../../tests/test_models_local.py)、[API](../../tests/test_models_api.py)、[存储](../../tests/test_harness_storage.py)、[应用](../../tests/test_app_runtime.py) |
| risks | 正式 Qwen 4B/Hybrid 凭据未接入；C 仓库评分为诊断结果；C Outcome 缺失未提交/未知成本表达；正式依赖锁与资产 Gate 需 A 完成。详见接口决策表。 |

`stage1-base` 旧标签仍指向更早 Bootstrap，故本 PR 明确采用上述 V2.1 main SHA，不移动标签。C 联调参照 [PR #2](https://github.com/luminoso909/CoPatch-RL/pull/2) 的 `c36a16ca93f58d7a4d4211b708a1c86e8e4fa73a`，只在独立本地集成树组合验证，C 的实现没有混入 B PR。

## 范围与验收对应

| B Stage 1 项目 | 已实现行为 | 验收 |
| --- | --- | --- |
| 动态 Main + 3 Sub | Main 选择工具；Planner 规划、Coder 产生候选 diff、Reviewer 审查；只有宿主执行补丁和测试 | 直接修复与失败后 Reviewer 修复两种路径；函数与仓库公开视图 |
| 固定/单体基线 | 固定顺序共用后端；单体 Coder 可用文件/测试工具，无委派权限 | 三种 workflow × 两种 demo 路径；固定 Coder 接收实际 Planner/Reviewer 内容 |
| 权限与预算 | 只读/可写路径分离；无私测工具；步数、委派、测试、修改、生成 token、墙钟限制 | 路径穿越、隐藏字段、超预算、未知 usage、超时、模型错误与恢复预算 |
| Session/Context | 父子 session，Sub 每次新上下文，共享冻结权重时无跨角色 KV；仅当前 hash 的公开证据进入上下文 | 精确输入日志、跨 episode 隔离、Reviewer 实际代码/反馈、Sub 冻结断言 |
| JSONL / SQLite | 事件 checksum 链、锁、fsync；schema migration、可重建索引；独立持久化请求去重 | 并发写、损坏/截断日志、迁移、重建、重复请求及终态保护 |
| 快照与恢复 | 原子检查点；新进程恢复源码、逻辑 ID、预算和已提交快照；歧义动作不重放 | 新 backend 恢复、配置变更拒绝、终态恢复、active-run/resume 互斥 |
| Local | 本地目录加载、Main LoRA 可注入/重载；真实生成 token/行为 logprob；Sub 完全冻结 | 随机小模型真实 forward、概率重算、LoRA SGD 仅 adapter 改变、临时资产重载 |
| Hybrid | 标准兼容 HTTP、环境变量密钥、响应模型/usage/request ID、限流与有限重试、总期限 | 可控 HTTP transport 与本机 HTTP server；脱敏、慢响应、重试/缺 usage |
| C 执行桥 | C Workspace/Executor、单文件严格 unified diff、Frozen submit、独立 Grader 接口 | 真实 C 类 + Mock 进程边界；4 项真实 C+Docker 测试 |
| 评测/训练桥 | 冻结条件校验、失败独立记账、C 事件投影、完整原始 Main 采样导出 | mode/budget/allowlist/hash 不匹配拒绝；缺失/合成/不完整采样不得进入 GRPO |
| CLI / Web | demo/run/inspect/resume/serve；同一后端；刷新只读、重复 POST 去重 | CLI、HTTP 与并发恢复测试；浏览器实测 repair 后刷新仍显示同一 completed 任务 |

## 验收记录

最终命令、退出码、通过/跳过数量及环境记录在 [stage1_b_evidence.txt](stage1_b_evidence.txt)。所有通过数量指工程测试，不能解释为 benchmark 成功率。

- 基础 B 树：锁定 Python 3.11 环境的 Ruff、格式、pytest；C 依赖尚未合入和可选 ML/Docker 项显式跳过。
- C+B 集成树：C 的实际实现与 B 的最终代码一起运行；包含额外安装的随机小模型测试依赖。
- 真实 Docker：手写函数最初失败 → 应用补丁 → 公开测试通过 → 提交 → 独立私测评分；动态委派与暂停后新 backend 恢复；慢候选执行取消。模型响应是明确合成的，执行与评分真实运行。
- 仓库路径：实际 C RepositorySuite/Workspace/Executor，进程边界为 Mock；公开只读文件、隐藏字段隔离、修改/恢复和诊断状态验证。没有将仓库诊断报告记为可信独立评分。
- HTTP：本机 HTTP server/可控响应验证，不包含付费在线请求；Local：随机小模型/临时 LoRA 验证，不包含正式 Qwen 4B 运行。

正式模型权重、正式数据、正式任务镜像下载量为零。Docker 使用本机已存在的 `python:3.12-slim` 对应不可变 ID，宿主开发 Python 为 3.11。未将权重、SQLite、私测数据、运行轨迹、密钥提交 Git。

## B 先行确定的接口，以及 A/C 后续确认事项

这些决定保持公共契约不变，可随本 PR 先提交。跨模块类型和全局配置变更通过下表交给所有者审查，不把待确认当作已经发布的新公共协议。

| 对接方 / 问题 | 本 PR 的具体决定 | 后续责任与验收 |
| --- | --- | --- |
| A：运行依赖如何传入 | `Runtime` + `bind_runtime` 注入，保留 `run_episode(task, config)`；分组/恢复走 `EpisodeRunner` | A 每条 rollout 独立 Runtime/backend，并传同组 group_id；G=4 与 Reward 不在 B 调度 |
| A：生成边界 | 记录实际输入 IDs、生成 IDs、旧 logprob、mask、seed、采样参数；不用文本重分词 | A Trainer 同温度/top-p 行为概率口径与 eval-mode dropout 重算，核验 token/mask 对齐 |
| A：冻结和 LoRA | Main base 冻结，仅保留已配置 Main LoRA 的可训练标记；Sub 独立模型实例且全部冻结 | A 注入模型/优化器后调用冻结和 optimizer 排除断言，做正式 4B 最小更新/重载预检 |
| A：模型依赖/CLI | ML 为可选懒加载；只提供实际可用 `python -m copatch_rl.app`，不改根 pyproject/uv.lock | A 审核锁定 torch/Transformers/PEFT 兼容版本，注册统一 `copatch` 命令和全局配置 |
| A：模型身份 | 显式 model_id/revision 与本地路径，禁用远程代码和隐式下载 | A 锁定正式模型、tokenizer/chat template、LoRA、文件校验和与 Prompt 版本；B 的配置指纹不能替代资产内容校验 |
| C：公开反馈 hash | 无法绑定源码的测试反馈停止为 INFRA_ERROR；不补造测试 hash；diagnostic_only 保持诊断语义 | C 保证快照/hash/反馈一一对应；仓库报告完整性与可信独立评分仍需 C 完成 |
| C：补丁与新增文件 | B 严格解析单文件 unified diff，传 C before/after；新增文件预授权，已有文件禁止隐式创建 | C 审查新建/修改/恢复权限；不把模型直接文本当作已应用结果 |
| C：提交与恢复 | 显式共享 snapshot_store，submit 注册 Frozen；B 检查点保存源文件与提交信息，新进程重新登记 | C Grader 使用同一 store；正式仓库起点、镜像、提交 hash 由 C/A 资产预检核验 |
| C：测试截止时间 | 全部 public cases 共用剩余时间，克隆 Executor、不修改共享实例；候选运行可取消 | C Docker setup/cleanup 子命令当前各有内部固定超时，需 C 提供完整生命周期 deadline/cancellation 入口 |
| C：失败/未知成本 | `HostFailure` + 可持久化 failure_sink；无提交/未知成本不会伪装成 Outcome | C Outcome 扩展这两类情况，Runner 按原分母保留失败及未知项；正式评测前必须解决，不能捕获后丢弃 |
| A/C：事件 | B JSONL 保留完整事实；`convert_events` 输出 C 可校验 action/observation 和原始生成段 | A/C 固定消费投影与原始事件，检查过期反馈、身份和策略版本，不重写采样数组 |

计费采用明确配置的 USD/百万 token 单价。缺价、缺 usage、失败尝试用量不明时成本为未知；成功重试的最后 usage 只能作为已知下界。系统在用量不明时终止后续调用，实际账单由正式运行者保留并核对。

## 提交后沟通顺序

1. 请 C 审查 `harness/execution.py`、`harness/evaluation.py` 的 Workspace/Frozen/Outcome/诊断语义，先确定失败记账与仓库可信评分的处理。
2. 请 A 审查 Runtime 注入、MainGeneration 的行为概率、冻结边界、依赖/CLI 注册；在其训练代码上跑一次 G=4 合成集成。
3. 按 C → B → A 的建议顺序审查集成，使用本文基线复测后由 A 合并。资产下载、真实 Local/Hybrid、正式模型最小训练与 Stage Gate 按项目计划执行。

## 已知运行边界

- Local 逐 token 完整前缀 forward 的吞吐和显存尚未用正式 4B 验证；单次设备 forward 不能由 Python 在内核中间强制中断，期限在 forward 边界检查。此实现不跨请求保留缓存。
- HTTP 截止器在 socket 建立后可中断慢响应头/体与 TLS 握手，结束时关闭连接并回收 Timer。系统 DNS 和初始 TCP 建连仍由操作系统管理，Python 不提供可安全强制中断 DNS 的绝对期限。
- 恢复覆盖已提交动作边界。模型/外部动作已开始而检查点未提交时保留歧义证据，不自动重试；直接嵌入 Runtime 的调用者负责同 episode 串行化。
- FakeClient 队列只是单元测试工具；应用 DemoClient 按 trace 构造响应，可跨进程恢复。合成演示/随机模型数值验证不能导出为正式 RL 结果。
- 全项目 Stage 1 接受需要 A/C 的完整 PR、统一集成和资产 Gate。本 PR 完成 B 范围，不代替全项目 `stage1-accepted`。
