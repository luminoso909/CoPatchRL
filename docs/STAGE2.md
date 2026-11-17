# Stage 2 启动计划

三人从 `stage1-accepted`（`59f9f5daf99d4dfa53e5d8098aaf9d95263dd22f`）开始，使用[资产登记](ASSET_REGISTRY.md)锁定的 Qwen3-4B-Instruct-2507 和三角色共享的 Qwen2.5-Coder-1.5B-Instruct。Stage 2 的交付是真实 Main LoRA SFT → GRPO、函数和仓库两层 Dev 对照，以及供 Stage 3 使用的冻结评测协议。当前启动提交只包含协作计划。正式任务和验收依据是 [V2.1 第 18–19 章](copatch_rl_v2.1.md#ch18)及[阶段计划](PLAN.md)。

| 成员 | 分支 | 负责范围 | 阶段交付 |
| --- | --- | --- | --- |
| A | `stage2/a-training` | 训练、公共契约、全局配置和锁、资产与集成 | SFT 与 GRPO adapter/checkpoint、版本和配置、训练诊断、预算与失败记录、评测协议 |
| B | `stage2/b-harness` | Harness、角色和上下文、模型适配与应用 | 真实 Local/Hybrid 联调、角色隔离与工具反馈、Session 恢复、超时/限流与 CLI/Web 核验、脱敏轨迹 |
| C | `stage2/c-eval` | 执行、数据和评测 | 来源审核、分割和 Manifest、独立 Grader/Reward 核对、双层 Dev 四组逐题与汇总、失败和成本、bootstrap 统计脚本 |

## 1. CUDA 就绪前，三人并行

- [ ] A 先对齐一小批函数和仓库 Train 试点。C 先交经过评分审核的任务 ID、快照和 Manifest，B 提供真实 Teacher → Frozen Sub → 工具链路的原生 Main 事件。A 用一条完整记录核对输入前缀、`input_ids/generated_ids/loss_mask`、Teacher 身份、tokenizer revision 和宿主审核引用，再扩大采集。已有原生 Local 路径优先，在线 Teacher 只有在 token 与目标模型对齐并留证后才可入库。
- [ ] A 用 [SFT 模板](../configs/sft_local.example.toml)和 [GRPO 模板](../configs/grpo_local.example.toml)准备试点配置，填写数据引用、种子、预算、输出目录、checkpoint 与恢复命令。记录计划使用的设备、dtype 和后端。把模型与依赖版本、Manifest、镜像和配置指纹接入试点记录。方案的 GPU 兼容试点预算为 ¥20，项目新增现金总上限为 ¥300。按实际吞吐、拒绝率、失败和重试成本确定规模。
- [ ] B 使用具备的推理环境验证函数和仓库任务的 Local/Hybrid、角色上下文隔离、公开测试反馈、Session 恢复、超时和限流、CLI/Web 一致性。批量运行核对未注册 `ask_user`。交给 A 可关联的输入、Action、Observation、源码哈希和 usage。
- [ ] C 核对 MBPP/MBPP+ 原始 ID、SWE-smith 起点和 F2P/P2P、许可与镜像；SWE-Gym 审核通过后才纳入。按问题族、近重复题族及跨来源仓库族划分 Train/Dev/Test，再采集。隔离 [Stage 1 已记录的 MBPP+ 暴露题族](handoffs/stage1_gate.md)。输出受审任务/SFT 清单，验证候选隔离、独立评分和 Reward 对齐。基线实验可先准备，正式 Held-out 结果留到 Stage 3。

A 的首个交付是一套可审的函数和仓库试点输入、对应真实轨迹及可填写的 CUDA 配置。准备与审核可以现在做。真实 Teacher 采样取决于当前是否有可用推理环境和 C 审核过的任务。

## 2. CUDA 就绪后，按训练依赖顺序推进

1. [ ] **A，验证环境和 SFT 小样。** 用实际训练设备核对模型和依赖，记录 GPU、驱动、PyTorch/CUDA、dtype/注意力后端。用少量已审核样本检查有效标签、仅 Main LoRA 更新、有限梯度、冻结底座和 Sub、保存/重载与恢复。实测函数和仓库路径的显存、吞吐与费用。B 复验同配置下的真实工具轨迹，C 核对评分。
2. [ ] **A，训练并锁定共同 SFT 起点。** 扩跑真实 SFT，保存 `sft_main` 的 adapter、checkpoint 和数据/配置指纹。动态 SFT 与动态 GRPO 的对照都以这份 SFT 产物为起点。
3. [ ] **A，先做 GRPO CUDA 试点，再扩跑。** 从共同 SFT 起点在同一 CUDA/dtype/backend 上新采集，核对所有有效 Main token 的旧 logprob 与可微重算（`atol=1e-3, rtol=0`）、实际前缀、采样参数和 mask。用真实同题 `G=4` 及 C 的独立评分确认非零 advantage，再执行一次实际更新并恢复非空 optimizer checkpoint。等一致性、冻结边界和成本验证通过再扩大。保留零优势组、失败、重试和费用。Stage 1 的 BF16/MPS 数值失败及 FP32/MPS 内存限制见[交接记录](handoffs/stage1_gate.md)，本次 CUDA 路径仍需实测。
4. [ ] **C，完成双层 Dev 对照。** 用 A 交付的 adapter 和 B 验证的同一 Harness 运行单 Coder、固定多 Agent、动态 SFT、动态 GRPO 四组。对齐题目、种子、工具和预算，主比较为动态 GRPO 相对动态 SFT 的增量。函数/仓库分层，Local/Hybrid 分报，保留失败、逐题评分、协作与成本。A 按 Dev 调试，C 复核分母和评分。
5. [ ] **A，集成并放行。** 三人分别提交 `docs/handoffs/stage2_a.md`、`stage2_b.md`、`stage2_c.md` 和 PR。A 按依赖审查和复测，核对真实更新、可靠 Dev 对照与费用，再冻结模型/adapter、Harness、Manifest 和 `eval_protocol.json`。协议记录四组、最终 Test ID、分母、种子、预算和失败重试策略。满足 [Stage 2 Gate](PLAN.md) 后发布 `stage2-accepted`。

B/C 可先推进环境和数据准备。共同 SFT checkpoint 是 GRPO 的前置条件，两套 adapter 是完整 Dev 对照的前置条件。所有权与交接字段见 [OWNERSHIP](OWNERSHIP.md)。训练权重、私有真值、原始轨迹和凭据保存在 Git 外。
