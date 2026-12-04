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
# 运行单题（示例：B0 强手写规则 + 本地 vLLM 托管的 Qwen3-8B-AWQ；--image 必填且强制 Docker 隔离）
uv run copatch run --repo /path/to/repo --base-commit <sha> --image <docker-image> \
  --issue-file issue.txt --group b0 --sub vllm

# 波次 3 评测 B2（关闭 b3_sft_lora）或 B3（开启 b3_sft_lora）
uv run copatch run --repo /path/to/repo --base-commit <sha> --image <docker-image> \
  --issue-file issue.txt --group b3 --main-model /path/to/Qwen3-1.7B --adapter /path/to/b3_sft_lora --sub vllm

# 对 SFT JSONL 样本执行 5 道质检筛子并导出 10% 抽查清单
uv run copatch filter-sft --input raw_sft.jsonl --output clean_sft.jsonl --audit-output audit.jsonl

# 汇总 EpisodeRecord JSONL 的全部 v3 指标（Resolved / F2P / 3 项拆分拓扑率 / Token）
uv run copatch summarize --episodes episodes.jsonl

# 校验 Stage 0 冻结的 250 题 Manifest 与公开视图零泄漏
uv run copatch verify-manifest --manifest manifests/stage0_manifest.json --prepared-dir datasets/prepared
```

## 上云执行流水线（Stage 0 → Stage 6）

### 1. 本机零卡准备（已完成脚本化）

```bash
# 从冻结 Manifest 复现 250 题公开/评分视图（云端开机后同样只需执行这两句）
uv run --with huggingface-hub --with pyarrow python scripts/download_stage0_datasets.py \
  --from-manifest manifests/stage0_manifest.json --raw-dir datasets/raw
uv run copatch materialize-manifest --manifest manifests/stage0_manifest.json

# 第 2.5 步：100 题无容器 SFT 文本扩增（需本地 .env 配置 DEEPSEEK_API_KEY）
uv run python scripts/generate_sft_synthetic.py --backend deepseek
```

### 2. 云端 RTX 4090（32GB vGPU）五波次运行入口

vLLM 工人在请求生成前调用同一服务的 `/tokenize`，按实际聊天模板预留输入与输出额度。如果使用反向代理，请同时转发 `/tokenize` 和 `/v1/chat/completions`。可选的外部 API 若没有分词接口，按输入字节预留，最终成本仍以服务端返回的用量为准。

```bash
# 上机第一时间核验实机显存、sm_75+、Docker、磁盘，并打印各波次 vLLM 启动命令
uv run python scripts/cloud_preflight.py --manifest manifests/stage0_manifest.json

# Stage 2：6 题轻量快检排雷（1 题校准 + 6 题 B0 + 1 组 4 局临时 LoRA 工程预检）
uv run python scripts/run_stage2_preflight.py --base-model /models/Qwen3-1.7B --pull-if-missing

# 波次 1：B0 / B1 评测与强模型代班采 50 题真跑 SFT 示范（vLLM util=0.85）
uv run python scripts/run_wave_eval.py --tasks grader_assets/tasks_dev.jsonl \
  --group b0 --policy-version b0-dev --output-dir artifacts/dev_b0 --pull-if-missing
uv run python scripts/run_wave_eval.py --tasks grader_assets/tasks_sft_real_50.jsonl \
  --group b3 --policy-version wave1-teacher --main-backend deepseek \
  --output-dir artifacts/wave1_teacher --extract-sft datasets/prepared/sft_real_raw.jsonl

# 波次 2：合并真跑+合成样本过 5 道筛子，训出 B3 并双存 b3_sft_lora/ + b3_merged/（关 vLLM）
cat datasets/prepared/sft_real_raw.jsonl datasets/prepared/sft_synthetic/sft_synthetic_filtered.jsonl \
  > datasets/prepared/sft_combined_raw.jsonl
uv run copatch filter-sft --input datasets/prepared/sft_combined_raw.jsonl \
  --output datasets/prepared/sft_combined_clean.jsonl --audit-output datasets/prepared/sft_combined_audit.jsonl
uv run python scripts/run_wave2_sft.py --samples datasets/prepared/sft_combined_clean.jsonl \
  --base-model /models/Qwen3-1.7B --output-dir artifacts/wave2_b3

# 波次 3：热切未合并 b3_sft_lora/ 评测 B2（--disable-adapter）与 B3（Held-out 加 --seal 封存）
uv run python scripts/run_wave_eval.py --tasks grader_assets/tasks_dev.jsonl \
  --group b2 --policy-version b2-dev --main-backend local \
  --main-model /models/Qwen3-1.7B --adapter artifacts/wave2_b3/b3_sft_lora --disable-adapter \
  --output-dir artifacts/dev_b2
uv run python scripts/run_wave_eval.py --tasks grader_assets/tasks_dev.jsonl \
  --group b3 --policy-version b3-dev --main-backend local \
  --main-model /models/Qwen3-1.7B --adapter artifacts/wave2_b3/b3_sft_lora \
  --output-dir artifacts/dev_b3

# 波次 4：从封存 b3_merged/ 串行启动多轮 GRPO（vLLM util=0.45，零显存算 B3 KL，自动断点续跑）
uv run python scripts/run_wave4_grpo.py --b3-merged artifacts/wave2_b3/b3_merged \
  --b3-dev-summary artifacts/dev_b3/summary.json --output-dir artifacts/wave4_b4_grpo
```

## 本地验证与测试

本机零 GPU 即可运行全套单元测试（含真实迷你 Git 仓库净化/补丁 apply 校验、`tester` 三步防假绿灯、奖励单调性穷举验证、Stage 0 冻结清单校验、双产物 B3 导出与微型 Qwen3 带 KL 的 GRPO 更新恢复测试）：

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
```
