# Stage 1 合并与资产接口 Gate

2026-11-17，负责人 A。**工程、资产与最小训练接口按实施方案 §18.3 的兼容原型路径验收；正式训练设备尚未验收，Stage 2 未启动。** 最终发布标识为 `stage1-accepted`。本机有 Apple M5 GPU，但 BF16/MPS 的 GRPO 数值不一致，FP32/MPS 在安全内存限制内 OOM，不能称本机已具备可用的正式训练配置。

| 交接字段 | 值 |
|---|---|
| stage / owner | Stage 1 合并、资产与真实接口 Gate / A |
| branch | `codex/stage1-assets-20261117` |
| base_commit | `309be8f81e1caa752b4e1604ceddac1e4253db76`（含 C 的 PR #6） |
| final_commit | 发布后以 `git rev-parse 'stage1-accepted^{commit}'` 取得最终 main 提交；Git 标签与 PR 保留精确历史 |
| summary | 三方代码已合并，固定模型、小样、镜像与真实接口有可复现证据；训练硬件限制见下文 |
| changed_files | README、PLAN、SPEC、资产登记与配置、来源/依赖锁、`scripts/assets/`、`docs/evidence/stage1/` 与交接文档；源码修复仅 C 的 PR #6 |
| tests_passed | 最终 743 passed / 0 failed / 0 skipped，30 warnings，52.64 秒；两组 Docker 开关均开启；Ruff、格式、锁检查见公开证据 |
| evidence_paths | `docs/evidence/stage1/`；原始证据在 Git 外 `$COPATCH_ASSETS_ROOT/gates/stage1-20261117/` |
| risks | 未验证正式 GPU 训练；BF16/MPS GRPO 明确不受支持；在线模型无不可变 revision；小样与协议探针不代表 Benchmark 成绩 |

## 验收清单

- [x] C [#5](https://github.com/luminoso909/CoPatch-RL/pull/5)、B [#3](https://github.com/luminoso909/CoPatch-RL/pull/3)、A [#4](https://github.com/luminoso909/CoPatch-RL/pull/4) 顺序合并；保留 C 原始作者和提交历史。真实题面代码块的宿主哈希审查修复经 C [#6](https://github.com/luminoso909/CoPatch-RL/pull/6) 单独审查、测试和合并。
- [x] 三 PR 合并后的基线 `c6e4bfc` 为 711 passed；加入 C 修复后最终全量 **743 passed、无失败/跳过**。公开记录 `integration_summary.json` 绑定全部受测 src/tests 文件哈希、依赖锁、原始日志与 JUnit 哈希。
- [x] 官方 Main Qwen3-4B-Instruct-2507 与 Frozen Sub Qwen2.5-Coder-1.5B-Instruct 固定 revision、许可、23 个文件哈希及目录摘要，共 11,159,891,356 bytes。AGENTS、公共 Contracts、pyproject/uv.lock 均在 Git 中，公共接口未修改。
- [x] 真实 Main 生成合法 `call_planner` JSON，并保存原生 token、mask、old logprob；三个独立角色的共享 Frozen Sub 均真实生成，参数冻结且不进入真实 Main optimizer。
- [x] 真实 Main 请求经 production Harness 执行：Main 自主生成 `call_planner` → 冻结 Planner 真实返回 → `status=ok` observation → step_complete/checkpoint 后暂停；8 项检查通过，见 `dispatch_summary.json`。这是手写协议任务，无评分和训练。
- [x] 4B Main LoRA 有限反传、Base 无梯度、adapter 实际加载/重载、零步 checkpoint 及 Torch CPU/MPS RNG 恢复；**0 optimizer steps**。CPU FP32 对固定历史序列的一个 token 完成前缀/整段可微概率及梯度兼容验证。
- [x] Hybrid 经 production HTTP adapter 发出一次真实 DeepSeek 请求，返回 `deepseek-flash`、50 输入/89 输出 tokens、889 ms；usage 来自服务端，实际账单未查询。
- [x] MBPP Train 602 与固定 SWE-smith 实例通过原始响应 revision/hash、上游提交链和逆向注错补丁验证；完整 4,623 文件参考树恢复一致。
- [x] Linux amd64 自定义 SQLFluff 3.2.5 镜像及 18 包版本/wheel hash 锁已登记；最终镜像不含干净参考源码或 wheel。
- [x] 23 次真实 Grader 调用符合预期：仓库缺陷态 4 F2P 失败/2 P2P 通过，参考恢复全部通过，P2P 回归负例被拒绝；MBPP 参考通过、负例失败。原始上游测试另经 C validate 在 Docker 复核三状态并 accept；全部 6 节点/19 条断言覆盖。
- [x] 原题面保持原文，审查记录绑定原文 SHA256 且仅留宿主；模型/原始数据/私有评分真值/checkpoint 不进入 Git。
- [x] A 已完成资产工具、所有权、证据和阶段边界审查，满足本文件限定的 Stage 1 发布条件。资产交付经 PR 合并，实际发布状态由远程 `stage1-accepted` 引用确认。

## 训练兼容性与设备限制

实施方案 §18.3 第 5 项要求“LoRA 加载/重载及最小训练路径兼容性”，并规定“缺 GPU 时先验证加载和训练接口，正式参数更新与训练成本试点在 Stage 2”；PLAN 同样允许兼容原型。本次按本机尚无已验证训练配置的情况使用这一分支。完整新鲜采样、G=4 与优化器更新属于 Stage 2，不能将额外的本机完整 GRPO 探针误升格成 Stage 1 的统一要求，也不能把失败说成通过。

证据分别保留，不能拼成一套训练配置完整通过：

| 配置 / 实验 | 实际结论 | 公开证据 |
|---|---|---|
| BF16/MPS 协议、加载、反传、重载 | 真实合法动作、三角色生成及 LoRA 反传/重载通过；训练参数未更新 | `model_bf16_mps_rejected.json`、`model_runtime_metadata.json` |
| BF16/MPS 同策略 GRPO 诊断 | **不受支持**：采样对整段重算误差 0.6102008819580078；可微前缀对采样误差 0.6100282669，阈值仍为 0.001。逐前缀或 checkpoint 的简单替换不能修复 | `model_precision_diagnostics.json` |
| CPU FP32 最小兼容原型 | 原 run2 历史序列中 index 16 的一个 token：前缀评分 -1.53087747097，整段可微评分 -1.53082966805，误差 4.7802925e-5；72 个 LoRA 张量有非零梯度，Base 无梯度，0 更新 | `model_interface_cpu_fp32.json` |
| FP32/MPS | 安全上限 high=1.0、low=0.9 下 OOM：已分配 17.66 GiB，上限 17.76 GiB，再申请 19.50 MiB 失败；未提高或关闭保护 | `model_precision_diagnostics.json` |

CPU 原型的 token 来源于先前 BF16/MPS 生成；它不是 CPU 新采样、完整序列一致性或 GRPO 更新。报告里的 `same_policy_passed` 只适用于该单 token 的两个 FP32 评分路径，不能与 BF16 的 old logprob 混比。checkpoint 实测为初始 adapter、空 Adam state、无 scheduler；不证明训练后优化器 moments 恢复。初次重载记录只实测 Torch CPU/MPS RNG；最终提交脚本另在 run3 实跑，通过 Python、Torch CPU/MPS RNG 对照。run3 总 19 项检查中 17 项通过，仅无梯度及可微重算两个概率检查失败，原样保留为 `model_final_diagnostic.json`，不将其记为 GRPO 配置通过。

生产 `grpo_step` 的固定概率一致性硬拒绝保持不变，没有放宽阈值、改写 old logprob、挑选更易通过的 Benchmark 或绕过失败。Stage 2 **开训前**须在选定 GPU/dtype/backend 验证完整真实采样及所有有效 token 的可微重算；随后执行真实 G=4、独立评分、Main-only 更新、非空 optimizer checkpoint 恢复，并记录显存、吞吐和费用。当前不启动上述正式训练。

真实工具接线的首轮 120 秒预算在 Main 已生成 80 token 时超时，记录为 `dispatch_timeout.json`。第二轮保留同一题面、seed、模型、adapter 和全部 7 个工具，仅将预算改为 600 秒、Main 上限 256、Sub 上限 96、总 token 512；Main 实际 88 token/eos，Planner 96 token/length，整体 209.87 秒。Planner 达到输出上限，截断原文保留；本次只证明真实接线，不声称完整计划质量通过。两轮均未评分或更新参数。

## 数据与结论范围

固定 SWE-smith 实例为 `sqlfluff__sqlfluff.50a1c4b6.combine_file__19akfyic`。宿主 oracle 重构公开上游测试，在固定快照覆盖全部断言；JSON 严格比较不是任意 Python `==` 的通用等价实现。原 pytest QA 会在可信源验证容器携带公开测试及 expected，独立 Grader 才把 expected 留在宿主。两者均不能称为未见私测，自建镜像也不宣称与官方 SWE 镜像等价。

调研曾读取 MBPP+ 源 ID **8、9、11、12、14** 的公开题面、参考代码和 test_list，未执行或据其调参。Held-out 冻结前必须隔离这些已暴露内容、源题和近重复题族并保留审计；不是看到失败后删题。MBPP 602 与本次 SWE-smith 样本/来源族也标记为已接触。SWE-Gym、完整规模与仓库族拆分仍待 Stage 2。

## 复验与交接

模型/数据的来源、许可、revision、摘要、相对路径及完整命令见[资产登记](../ASSET_REGISTRY.md)。原始证据保存在 `$COPATCH_ASSETS_ROOT/gates/stage1-20261117/`；可公开摘要随 Git 保存，权重、候选、参考、真值与 checkpoint 仍在 Git 外。B/C clone 后自行设置资产根，按锁定来源下载；不复用未经登记的模型版本。

```bash
uv lock --check
uv sync --locked --group train --python 3.11 --no-python-downloads
uv run --locked --group train ruff check src tests scripts/assets
uv run --locked --group train ruff format --check src tests scripts/assets
export COPATCH_DOCKER_TESTS=1 COPATCH_B_DOCKER_TESTS=1
export COPATCH_B_DOCKER_IMAGE="$(docker image inspect --format '{{.Id}}' python:3.11-slim)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  uv run --locked --group train pytest -q -ra --junitxml=stage1-gate-pytest.xml
```

Stage 1 的既有职责保持不变：A 管 Contracts、训练、根配置/锁和资产 Gate；B 管运行时、Harness、模型适配和应用；C 管执行、数据和评测。后续分支应从 `stage1-accepted` 创建；本次不创建或启动 Stage 2 开发任务。
