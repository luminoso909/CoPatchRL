# CoPatch-RL

**用多轮强化学习（GRPO）训练一个 1.7B 轻量级编排器，动态组织多角色代码修复团队。**

面对真实的开源 Python 仓库缺陷与统一的 **32,768 Token** 共享预算，系统是该全员串行、重跑搜索与审查，还是直接把失败反馈交给编码者返修？CoPatch-RL 将每一轮团队协作形式化为**分层有向无环图（YAML DAG）**，以冻结强模型工人作为隔离执行环境，通过 **SFT → 多轮 GRPO**（同基座双 LoRA 零显存 KL、无截断精确 `old_logprobs`、数学单调防刷分奖励）在真实 `SWE-Gym` Docker 容器中端到端训练调度策略，并在全程封存的 **50 题跨仓库 `SWE-bench Verified` 子集** 上完成 300/300 局成对终考。

> **[实验结项报告（MD）](docs/实验结项报告.md)** · **[离线交互结题报告（HTML）](docs/实验结项报告.html)** · **[系统总体方案 v3](docs/项目总体方案_v3.md)** · **[分机训练手册](docs/wave4_grpo_bridge.md)** · **[Dell / AutoDL 运行说明](docs/dell_remote_ops.md)**

---

## 核心工程与实验亮点

- **倒金字塔轻量编排架构**：仅训练零工具的 `Qwen3-1.7B + LoRA`（输出 1 行诊断 + YAML DAG）；5 个零重叠子角色（`searcher / planner / coder / reviewer / tester`）默认共享冻结 `DeepSeek Flash`（`T=0` 关思考、零梯度），并原生保留 `--sub vllm` 本地开源工人对照入口。
- **零误差数值护栏与同基座双 LoRA**：原始 `Qwen3-1.7B` 基座冻结并双加载未合并 `B3-v2` 适配器（策略副本更新、参考副本冻结算非负 KL），真实 GPU BF16 下零步逐 token `old_logprobs` 误差与初始 KL 均为 `0`，省去独立参考模型显存。
- **数学单调防刷分奖励与全量隔离评分**：整局单次结算（$R_{\text{code}} + R_{\text{turn}} + R_{\text{topo}}$）数学保证任意全解（$\ge 2.05$）严格高于任意部分修复（$< 1.70$）；候选沙盒启动前清理残留 Git 历史（`reflog/gc`），补丁在干净 `base_commit` 真实 `git apply` 并逐文件校验 SHA-256。
- **极致成本跑通完整 RL 闭环**：120 组（480 条有效 Train 轨迹、113 次真实参数更新）GRPO 训练 + 6 快照 Dev 选模 + 300 局封存终考全流程**可核对运行窗口实付仅 ¥68.19**，全部 619 份封存文件通过 SHA-256 核验。

---

## 50 题跨仓库封存终考结果

六组使用完全相同的 50 题 `SWE-bench Verified` 子集（覆盖 10 个未在 Train/Dev 中出现过的开源仓库）、冻结 `DeepSeek Flash (T=0)` 工人、6 个基础工具、最多 3 轮与 32,768 共享 Token 上限。**终考前已按 20 题 Dev 规则锁定主模型为 `B4-u0020`**，完整 120 组终点权重 `B4-final` 作为独立长训对照单列，不根据终考反选权重。

| 调度策略 | 训练或规则设定 | 官方解出 | 平均 F2P | 合法 DAG 轮次 | 每题平均 Token | 估算 API 费 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `B1` | 固定五角色串行（`S→P→R→C→T`） | 13/50 (26.0%) | 31.00% | 100.0% *(规则)* | 31,880 | ¥1.13 |
| `B0` | 强手写规则（T1 `S→C→T`，失败 `[S,R]→C→T`） | 16/50 (32.0%) | 37.33% | 100.0% *(规则)* | 31,610 | ¥1.30 |
| `B2` | 原始裸 `Qwen3-1.7B` 零样本 | 16/50 (32.0%) | 38.00% | 99.0% | 31,592 | ¥0.99 |
| `B3-v2` | 212 条决策样本 SFT（3 epoch，兼作 $\pi_{\text{ref}}$） | 17/50 (34.0%) | 40.33% | 81.5% | 29,950 | ¥0.93 |
| **`B4-u0020`** | **事前 Dev 锁定主模型（GRPO 第 20 次更新）** | **18/50 (36.0%)** | **46.33%** | **81.9%** | **29,651** | **¥0.88** |
| **`B4-final`** | **120 组长训对照（GRPO 第 113 次更新）** | **20/50 (40.0%)** | **48.33%** | **89.3%** | **30,643** | **¥0.97** |

- **帕累托双赢**：主模型 `B4-u0020` 相对强手写基线 `B0` 多解 2 题（+4pp）、平均 F2P 高 **+9.0pp**，同时减少 **6.2%** 每题 Token 与 **32.5%** 估算 API 费；长训对照 `B4-final` 达到 **40%（+8pp vs `B0`，+14pp vs `B1`）**，DAG 合法率较 SFT 提升 **+7.8pp** 至 **89.3%**，且是仅有的在 Hard（10 题）实现破冰的两组（`B4-u0020` 1/10、`B4-final` 2/10，其余四组 0/10）。
- **透明边界**：此为项目内 50 题成对实验，不直接等同于完整 Verified 榜单。主表覆盖 300 局（297 份有效评分回执 + 3 份第 34 题 `pylint-4604` 耦合常量 `IS_PYPY` 归因）。若仅在隔离诊断中补齐该常量，`B3-v2` 为 18/50（与主 `B4` 解题数打平，平均 F2P 仍由 `B4-u0020` 领先，`B4-final` 仍以 20/50 领跑）。详见[异常与敏感性分析](docs/实验结项报告.md#异常与敏感性)。

[![50 题终考帕累托前沿与三档难度分层](docs/assets/fig4_heldout_pareto_and_difficulty.png)](docs/assets/fig4_heldout_pareto_and_difficulty.svg)

---

## 系统架构与多轮协作机制

1. **Main 零工具动态画图**：`Qwen3-1.7B` 根据精简 Issue 卡与上轮战报 `View^(k-1)`，仅输出 1 行诊断与分层 YAML DAG；每个节点通过 `ref` 显式指向同轮更早步骤或前序已执行角色（`prev.*`）。
2. **双层 Harness 与权限隔离**：5 个角色共享冻结工人与磁盘工作区，严格权限隔离——仅 `coder` 可改源码，同层只允许只读角色并发，末层必须由 `tester` 独占执行 `Fail-on-Base + Pass-on-Candidate + 已有 pytest` 三步公开验收。
3. **补丁真实应用校验与独立评分**：非法 YAML 消耗该轮预算但保留前序合法修改；终局补丁须在干净 `base_commit` 上真正 `git apply` 并逐文件核对 SHA-256，隐藏测试留在评分端隔离执行。
4. **串行 SFT → GRPO 闭环**：每道 Train 题采样 $G=4$ 条独立轨迹（`T=1.0, top_p=1.0, top_k=0`），仅在 Main 生成 token 上反传梯度并施加非负 KL 约束（$\beta=0.04$），支持完整断点续训。

[![端到端架构与训练闭环](docs/assets/fig1_system_architecture.png)](docs/assets/fig1_system_architecture.svg)

<details>
<summary>展开查看：节点五路信息流（图 2）与六组实验对照架构（图 3）</summary>

[![节点输入与分层 DAG 示例](docs/assets/fig2_node_inputs_and_3tier_dags.png)](docs/assets/fig2_node_inputs_and_3tier_dags.svg)

[![六组实验对照架构与双线口径](docs/assets/fig3_baselines_b0_b4_and_api.png)](docs/assets/fig3_baselines_b0_b4_and_api.svg)

</details>

---

## 深入 300 局原始轨迹的 4 个核心发现

我们对全部 120 组训练日志与 300 局终考事件日志（`events.jsonl`）做了逐工具调用级别的独立审计，不满足于表面涨点，拆出了以下真实机制与诚实边界：

[![Wave 4 120 组 GRPO 训练演化与 6 快照 Dev 选模](docs/assets/fig5_grpo_training_and_dev.png)](docs/assets/fig5_grpo_training_and_dev.svg)

[![Turn 2 共享预算流向与 Coder 条件完成率](docs/assets/fig6_turn2_mechanism_and_budget.png)](docs/assets/fig6_turn2_mechanism_and_budget.svg)

1. **过度编排税 vs Turn 2 精简效应（以及严格的因果边界）**：固定 5 人串行 `B1` 在 Turn 2 仅剩 6,664 均余额且 54.5% 花在只读前置角色，Coder 调用后完成率仅 50.0%；`B0` 并行 `R+S` 亦占 41.0%（完成率 67.4%）。`B4-u0020` / `B4-final` 在 Turn 2 大量切换为紧凑的 `C→T` / `R→C→T`，将 Coder 条件完成率提升至 **86.2% / 84.4%**。**但逐事件审计同时表明**：主 `B4` 的 18/18 解出局与 `B4-final` 的 19/20 解出局均在 Turn 1 完成成功写入，因此不能将净增解题简单归功于 Turn 2 返修，后续需做固定首轮补丁的受控回放消融。
2. **GRPO 奖励信号拆解（22 vs 91）**：113 次实际更新中，**22 组**存在官方代码分差异，**91 组**仅存在轮次/拓扑辅助分差异（其中 78 组 4 条轨迹代码分全为 0）。这清晰解释了为何训练期与终考的 **DAG 合法率显著提升**（Dev `70.7% → 94.4%`，Held-out `81.5% → 89.3%`），而修复能力增益仍受限于有效代码分差样本密度。
3. **跨仓库分布与动作收缩**：终考 10 仓库中 Django 占 23 题，`B3-v2 → B4-u0020 → B4-final` 的净增（`17 → 18 → 20`）主要集中在 Django（`7 → 8 → 10`），其余 27 题均为 10 题（存在具体题目互换）。同时四个动态模型在 32k 预算与贪心解码下均未调用 `planner`（虽在 SFT 36 条与 GRPO 采样 53 轮中均出现过），说明在紧凑预算下独立规划节点的机会成本偏高。
4. **`tester` 公开早停召回率偏低**：主 `B4` 的 18 个官方成功中仅 1 个被公开绿灯提前识别（早停召回率 **5.6%**，绿灯精确率 **50%**，全局伪绿灯率 **2%**）。下一步优先为 `tester` 预留尾段预算并直接对接仓库原生测试入口模板，释放 Easy 题早停省 Token 潜力。

三个代表性逐轮案例（`django__django-13449`、`django__django-14011`、`pytest-dev__pytest-7490`）详见[实验结项报告 · 三个案例](docs/实验结项报告.md#三个案例)。

---

## 代码结构速览

| 路径 | 职责与核心内容 |
| :--- | :--- |
| [agent.py](src/copatch_rl/agent.py)、[dag.py](src/copatch_rl/dag.py) | 外层最多 3 轮动态 DAG 调度、三层 Memory、预算准入与 5 条 DAG 硬校验 |
| [execution/](src/copatch_rl/execution/) | Docker 断网工作区、Git 历史净化、真实 `git apply` 哈希核验、`tester` 双检与独立评分 |
| [contracts.py](src/copatch_rl/contracts.py)、[models/](src/copatch_rl/models/) | Pydantic 轨迹与回执契约、本地 Qwen 推理、DeepSeek API / vLLM 客户端与远端 GRPO 桥接 |
| [training/](src/copatch_rl/training/) | 单调奖励函数、SFT、同基座双 LoRA、多轮 GRPO 更新器、断点恢复与 Dev 自动选模 |
| [pipelines.py](src/copatch_rl/pipelines.py)、[scripts/](scripts/) | Stage 0–6 批量评测、分机 GRPO 训练桥接与离线 DAG 导出脚本 |
| [manifests/stage0_manifest.json](manifests/stage0_manifest.json)、[configs/training.toml](configs/training.toml)、[tests/](tests/) | 冻结 250 题清单、默认训练配置与 155+ 项回归单测 |

---

## 本地验证

需要 Python 3.11、Git 与 `uv`（在仓库根目录执行，使用微型模型与测试替身，无需 API 密钥或云 GPU）：

```bash
uv sync --locked --group train --python 3.11
uv run copatch --help
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
```

---

## 复现实验指南

1. **下载与物化冻结题单（250 题：80 Train / 100 合成来源 / 20 Dev / 50 Held-out）**

```bash
uv run --with huggingface-hub --with pyarrow python scripts/download_stage0_datasets.py \
  --from-manifest manifests/stage0_manifest.json --raw-dir datasets/raw
uv run copatch materialize-manifest --manifest manifests/stage0_manifest.json
uv run copatch verify-manifest --manifest manifests/stage0_manifest.json --prepared-dir datasets/prepared
```

2. **运行规则基线（需 Docker 与 `.env` 中的 `DEEPSEEK_API_KEY`；推荐按[分机说明](docs/dell_remote_ops.md)安装固定版本 DeepSeek 分词器以对齐预算预留）**

```bash
uv run --env-file .env python scripts/run_wave_eval.py \
  --tasks grader_assets/tasks_smoke_6.jsonl --group b0 --sub deepseek \
  --seed 42 --grade-timeout 900 --policy-version b0-smoke \
  --output-dir artifacts/reproduction/b0-smoke --pull-if-missing
```

3. **SFT / GRPO 训练与 Dev 评测**
   - 教师采集可使用同一评测入口的 `--main-backend deepseek --extract-sft`；正式 `B3-v2` 与 `B4` 分机同基座双 LoRA 训练细节见[实验结项报告](docs/实验结项报告.md)与[分机训练手册](docs/wave4_grpo_bridge.md)。
   - 持有原始基座与单适配器时，可在 CUDA + Docker 环境中按下例复跑 Dev：

```bash
uv run --group train --env-file .env python scripts/run_wave_eval.py \
  --tasks grader_assets/tasks_dev.jsonl --group b4 --policy-version update-0020 \
  --main-backend local --main-model "$BASE" --adapter "$ADAPTER" --device cuda \
  --sub deepseek --seed 42 --grade-timeout 900 --pull-if-missing \
  --output-dir artifacts/reproduction/dev-u0020
```

4. **从本地归档重建 300 局原始 DAG 表（离线）**

```bash
uv run python scripts/export_wave5_dags.py
```

*(注：模型权重、完整私有轨迹、评分私测、`.env` 与账户账单均由 `.gitignore` 隔离，不随 Git 仓库分发。)*
