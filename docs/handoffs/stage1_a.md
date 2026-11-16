# Stage 1 · A 交接

| 字段 | 记录 |
| --- | --- |
| stage / owner | Stage 1 / A |
| branch | `stage1/a-training` |
| base_commit | `55de86356e010dd2db374b7093d83f68ec788804` |
| final_commit | `git log -1 --format=%H -- docs/handoffs/stage1_a.md` |
| summary | 提供已校验本地资产的 Main 加载入口、Main LoRA SFT 与逐段 GRPO、独立评分接入、训练检查点及资产验证。 |
| changed_files | `src/copatch_rl/training/`、`tests/test_training_*.py`、`configs/training.example.toml`、`scripts/assets/verify.py`、`pyproject.toml`、`uv.lock` 和本交接。 |
| tests_passed | Python 3.11.16、macOS ARM64 CPU。A 分支 36 passed / 1 skipped。临时 A+B+C 副本 542 passed / 46 skipped。两套 Ruff 检查及格式检查通过。 |
| evidence_paths | [SFT 测试](../../tests/test_training_sft.py)、[GRPO 测试](../../tests/test_training_grpo.py)、[Checkpoint 测试](../../tests/test_training_checkpoint.py)、[资产测试](../../tests/test_training_assets.py)。 |
| risks | 正式 Qwen 4B、CUDA/MPS、Docker 与真实资产预检待验收。仓库可信评分和评测失败记录有跨模块缺口，见下文。 |

## 运行与接入

```bash
uv sync --locked --group train --python 3.11 --no-python-downloads
uv run --locked ruff check src tests scripts
uv run --locked ruff format --check src tests scripts
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --group train pytest -q -rs
uv run --locked python scripts/assets/verify.py --help
```

`load_training_settings` 读取 [训练配置模板](../../configs/training.example.toml)。资产预检时填入模型实际 LoRA 目标层，`prepare_training` 从已校验的本地资产加载 Main，并创建仅含 Main LoRA 的 AdamW。SFT 调用 `sft_step`，输入是逐轮 Main 的实际前缀、标签 token 和 mask。保存 SFT checkpoint 后，GRPO 用 `load_main_adapter` 读取 adapter，并以新优化器起步。同阶段续训用 `load_checkpoint`。调用方应记录用于校验的模型、tokenizer、模板、数据和配置指纹，以及 sampler 进度。

GRPO 使用 `TrainingAdapter(make_runner, grader.score)`。`make_runner(task, config, episode_id)` 每次构造独立 Runtime、工作区和 Session。B 的 `LocalModelClient` 注入同一个训练 Main 与 tokenizer，device 和 dtype 与 A 一致，并启用 `do_sample=True`、配置的 temperature 和 `top_p=1`。执行后端和 C Grader 共用候选快照索引。调用 `sample_and_update` 时每个完整组只有一次 PyTorch 更新。损失以有效 Main token 计算，按固定 completion budget 归一化，KL 与多轮更新留待实测配置。保留 `GRPOStep.group.attempts` 中的评分状态、失败与费用，按 episode ID 与 B 持久化的事件衔接。轨迹无法完整导出时保留终局评分并排除该组更新。

资产用 `COPATCH_ASSETS_ROOT` 或 `--root` 指向本地目录。校验指定资产可用 `uv run --locked python scripts/assets/verify.py --config <实际配置> --asset main_qwen`。校验比较实际 SHA-256 与登记值，revision 字段与来源由预检人员核实。本轮未下载模型权重、正式数据或任务镜像。

## 审查与阶段门槛

- 单分支跳过 1 项 B 采样接入测试。临时副本合入 B PR #3 的 `23be8b33c822551276f2b89dcd4aead8264df90f` 和 C PR #2 的 `c36a16ca93f58d7a4d4211b708a1c86e8e4fa73a` 后，该采样测试通过。测试实际使用随机小模型、手写题与 Mock 评分，隔离层验收还需运行 46 项 opt-in Docker 测试。此机器的 Docker daemon 未运行。
- C 的仓库评分当前返回诊断与 `INFRA_ERROR`，仓库任务还缺可信的成功奖励。B/C 的评测交接还需让未提交和未知费用的运行进入逐次结果并保留分母。
- B 应用 CLI 当前提供运行与回放入口。训练和资产通过本 PR 的 Python API 与资产验证脚本启动，统一 CLI 接线需和 B 对齐。正式资产合并预检应重核设备与 dtype 的新旧 logprob 误差。
