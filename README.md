# CoPatch-RL (v3)

面向真实开源 Python 仓库缺陷修复（Patch Generation）的**动态分层 DAG 多智能体强化学习系统**。详见完整设计文档 [项目总体方案 v3](docs/项目总体方案_v3.md)（旧版 v1 留存于 [项目总体方案](docs/项目总体方案.md) 仅作历史对照）。

## 核心架构

- **倒金字塔模型分工（单卡 RTX 4090 · 32GB vGPU）**：
  - **Main Agent（唯一可训练参数）**：本地 `Qwen3-1.7B` + LoRA（`q/k/v/o_proj`，`r=8, alpha=16`），**零工具**，每轮只输出 1 行 `diagnosis:` + 1 个分层 YAML DAG。GRPO 采样强制覆写 `do_sample=True, temperature=1.0, top_p=1.0, top_k=0, enable_thinking=False`，评测与回放固定 `T=0`。
  - **5 个零重叠 Sub-Agent**：`searcher`、`planner`、`coder`、`reviewer`、`tester` 共享 **1 份冻结的 `Qwen3-8B-AWQ`**（`vLLM`，固定 `T=0`，零梯度），持有 `Read / Write / Edit / Glob / Grep / Bash` 6 个基础工具（严格按角色白名单隔离，仅 `coder` 可修改仓库源码）。
- **双层 Harness 与安全边界**：
  - 外层最多执行 3 轮，执行 5 条 DAG 硬校验规则（非法 YAML 耗 1 轮不调 8B、保留上轮有效源码改动），同层只读角色并发执行；
  - 候选环境启动前执行 `git reflog expire` + `git gc --prune=now --aggressive` 彻底清除未来 commit 历史；
  - `tester` 执行三步双检（`Fail-on-Base` → `Pass-on-Candidate` → 已有 `pytest` 回归），仅 `repro_verified_pass` 真绿灯触发早停；
  - 结束自动相对 `base_commit` 导出含新增/修改/删除文件的完整 `.patch`，并在干净副本上**真实 `git apply` 落盘后逐文件比对 SHA-256**（核验不一致记 `DELIVERY_FAULT`，绝不误标模型 0 分）。
- **五组实验对照与串行训练**：
  - `B0`（强手写规则流：T1 `S->C->T`，失败 T2/3 `[S,R]并行->C->T`）、`B1`（全员串行流 `S->P->R->C->T`）、`B2`（裸 1.7B 动态 DAG）、`B3`（1.7B SFT，双存 `b3_sft_lora/` 与 `b3_merged/`）与 `B4`（从 `b3_merged/` 串行起训的多轮 GRPO，使用单调整局奖励 $R_{\text{code}} + R_{\text{turn}} + R_{\text{topo}}$、按每条轨迹有效长度 $L_i$ 归一，并通过 `disable_adapter()` 零显存计算非负 Schulman KL）。

## 快速开始与命令行

需要 Python 3.11 与 `uv`：

```bash
uv sync --locked --group train --python 3.11
uv run copatch --help
```

常用子命令：

```bash
# 运行单题（示例：B0 强手写规则 + 本地 vLLM 托管的 Qwen3-8B-AWQ）
uv run copatch run --repo /path/to/repo --base-commit <sha> --issue-file issue.txt --group b0 --sub vllm

# 波次 3 评测 B2（关闭 b3_sft_lora）或 B3（开启 b3_sft_lora）
uv run copatch run --repo /path/to/repo --base-commit <sha> --issue-file issue.txt \
  --group b3 --main-model /path/to/Qwen3-1.7B --adapter /path/to/b3_sft_lora --sub vllm

# 对 SFT JSONL 样本执行 5 道质检筛子并导出 10% 抽查清单
uv run copatch filter-sft --input raw_sft.jsonl --output clean_sft.jsonl --audit-output audit.jsonl

# 汇总 EpisodeRecord JSONL 的全部 v3 指标（Resolved / F2P / 3 项拆分拓扑率 / Token）
uv run copatch summarize --episodes episodes.jsonl
```

## 本地验证与测试

本机零 GPU 即可运行全套单元测试（含真实迷你 Git 仓库净化/补丁 apply 校验、`tester` 三步防假绿灯、奖励单调性穷举验证、双产物 B3 导出与微型 Qwen3 带 KL 的 GRPO 更新恢复测试）：

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
```
