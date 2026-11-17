# CoPatch-RL

CoPatch-RL 研究如何让 Main Agent 根据公开代码执行反馈，动态调用 Planner、Coder 和 Reviewer。Main 使用固定 revision 的 Qwen3-4B-Instruct-2507，三个 Local Sub-Agent 共享独立的 Qwen2.5-Coder-1.5B-Instruct 冻结权重，详见[资产登记](docs/ASSET_REGISTRY.md)。Main 底座冻结，训练阶段仅更新 Main LoRA。Local 用于训练和主要对照，Hybrid 使用同一个 Main 和在线 Sub-Agent 进行应用演示及单独的迁移验证。

三个 Stage 1 代码 PR 已合并至 main，运行时、Docker 执行、独立评分、数据校验、训练和评测入口可在同一版本使用。资产接口 Gate 的实测、配置限制和复现命令见 [Stage 1 交接](docs/handoffs/stage1_gate.md)。正式数据规划覆盖 MBPP/MBPP+ 函数题和 SWE-smith 仓库修复，SWE-Gym 为待审核候选。接口预检不代表 Benchmark 成绩；正式 SFT/GRPO、Dev 与 Held-out 尚未执行。

## 开发环境

使用已安装的 Python 3.11 和 uv。`train` 依赖组包含数值测试需要的 PyTorch/Transformers/PEFT，不包含模型权重。以下完整验收命令用于三方集成版本；各独立 PR 的验证范围见交接文档。

```bash
uv sync --locked --group train --python 3.11 --no-python-downloads
uv run --locked --group train ruff check src tests
uv run --locked --group train ruff format --check src tests
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --group train pytest -q
```

普通测试使用手写 fixture、FakeClient 和随机小模型，无需正式权重、数据集、API 密钥或 GPU。Docker 用例默认跳过。全量容器验收需要启动 Docker，并预先缓存 `python:3.11-slim` 与仓库开发镜像 `copatch-public-pytest:dev`（linux/amd64）；测试不会自动拉取镜像。

```bash
export COPATCH_DOCKER_TESTS=1 COPATCH_B_DOCKER_TESTS=1
export COPATCH_B_DOCKER_IMAGE="$(docker image inspect --format '{{.Id}}' python:3.11-slim)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --group train pytest -q -ra
```

## 应用、训练与评测

```bash
uv run --locked --group train copatch --help
uv run --locked --group train copatch train --help
uv run --locked --group train copatch evaluate --help
```

运行与恢复使用 `run`、`inspect`、`resume`，公开手写演示使用 `demo`，本机 Web 使用 `serve`。`assets verify` 校验已登记本地资产。训练和评测命令消费明确配置的本地文件，不隐式下载模型或数据：

- `train --stage sft|grpo --config <配置文件> [--resume]`：SFT Main 标签训练，或从共同 SFT 起点执行四条独立轨迹的 GRPO；保存原始采样、失败、费用、checkpoint 和 adapter。配置模板见 [SFT](configs/sft_local.example.toml) 与 [GRPO](configs/grpo_local.example.toml)。模板需资产预检后填写，不能直接作为正式运行配置。
- `evaluate --config <配置文件>`：检查冻结条件与实际内容指纹，运行 A/B/C/D 对照，保留失败与重试费用，输出逐题结果、按层/模式/种子分组的报告和 SVG。
- 详细操作见 [应用文档](docs/demo.md)，训练数据格式见 [A 交接](docs/handoffs/stage1_a.md)，评测与可信评分边界见 [C 交接](docs/handoffs/stage1_c.md)。

仓库可信评分需要宿主登记、精确覆盖 F2P/P2P 的独立 oracle。任意同进程 pytest 报告仍是诊断数据，不自动升级成可信成功。Stage 1 已对固定 SWE-smith 小样验证完整 oracle、缺陷态、参考恢复和回归；扩大到其他样本仍需逐项审核。

## 开发入口

- [V2.1 实施方案](docs/copatch_rl_v2.1.md)（优先阅读总览、第 5–7 章和第 16–19 章）
- [功能范围与 Stage 1 接口](docs/SPEC.md)
- [阶段门槛](docs/PLAN.md)与[模块所有权](docs/OWNERSHIP.md)
- [架构决策](docs/ADR/0001-architecture.md)与[资产登记](docs/ASSET_REGISTRY.md)
- [仓库协作规范](AGENTS.md)
- [Stage 1 完整性审查与集成证据](docs/handoffs/stage1_completeness_review.md)
