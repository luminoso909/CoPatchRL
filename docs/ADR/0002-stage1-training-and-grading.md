# ADR 0002：Stage 1 训练、评分与评测证据边界

- 状态：Stage 1 PR 审查候选；随三方代码审查，尚未发布 Stage Gate。
- 依据：V2.1 §6–9、§12–13、§16–19；沿用 1 Main + 3 Frozen Sub 架构与 Contracts v1。

## 决定

1. Main 训练采用当前原生 PyTorch 逐生成段实现，PEFT 提供 LoRA。旧概率来自真实采样前缀，temperature 对齐、top_p=1；每个新鲜 G=4 组至多一次优化，按 `G × completion_budget` 归一化，组内使用总体标准差，beta=0。没有额外 TRL 依赖，也不声称等同于 TRL 默认实现。每条 episode 独立工作区、Session 和随机流；不同任务可复用同配置的冻结 Sub 权重，不能复用角色上下文或 KV 状态。
2. 同进程 pytest 的报告可受候选影响，保持 diagnostic-only。可信仓库路径使用宿主保存的 oracle：逐例将调用输入送入 Docker，将实际结果与宿主预期值比较；用例表和预期结果不挂载到候选环境。必须完整覆盖固定 F2P/P2P IDs，并绑定任务和提交快照。它不自动证明任意上游 pytest 协议可信；正式资产必须审核独立 oracle 的覆盖和语义。
3. 主报告保留所有任务/种子行，包括未提交、超时和基础设施失败；另列可评分覆盖率。重试的每次费用均保留，任意未知用量使总费用保持未知。不同 seed/layer/mode 分别呈现，C/D 在相同任务与题族上配对统计。
4. 训练清单绑定原始任务、事件与内容 hash。SFT 只消费经过接受审核的 Main 决策，拒绝样本保留统计和原因；GRPO 必须从当前策略重新采样。checkpoint 记录模型/数据/配置身份和消费游标；已采样但未提交优化步骤的组仍保留事实和费用。独立 lineage 固定导出权重及配置 hash、checkpoint hash 和 GRPO 的 SFT 来源；完整 adapter 目录 hash 包含 lineage，lineage 不引用自身目录 hash，避免循环身份。
5. 资产 provenance 与模型是否 Mock 是两个维度。手写任务或随机小模型资产始终标 synthetic，可以使用实际 forward/sample/logprob 与 Docker；real 资产禁止 Mock 事件。Local Teacher 的原生生成段可经明确审核导出 SFT；HTTP 响应缺少可信 token/tokenizer 身份时拒绝导出，在线 Teacher 的独立编码协议不在当前主线实现中。

## 验证与后续边界

Stage 1 使用手写任务、随机小模型和真实 Docker 验证上述行为。正式 Qwen 4B 架构、chat/tool template、dtype 与新旧概率误差、真实模型/镜像/数据许可及 oracle 有效性，仍需合并后的受控资产预检。通过代码测试不等于 Stage Gate 已放行，亦不构成正式训练或 Benchmark 成绩。
