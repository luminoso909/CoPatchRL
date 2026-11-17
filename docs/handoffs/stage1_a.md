# Stage 1 · A 交接

> 下文保留该成员 PR 交付时的历史状态。三个 PR 已合并；合并后的资产、真实接口、最终 743 项测试与设备限制以 [Stage 1 Gate](stage1_gate.md) 为准。

本轮最终三方组合验收已通过：**711 passed / 0 failed / 0 skipped**（全部 Docker 开关开启）；锁文件、Ruff 和格式检查通过。受测版本、审查矩阵、环境、证据与复现命令见 [完整性审查](stage1_completeness_review.md)。本交接结果提交只修改文档；最终线上 head 见 PR #4。尚未合并 main 或发布 Stage Gate。

| 字段 | 记录 |
| --- | --- |
| stage / owner | Stage 1 / A |
| branch | `stage1/a-training`（完整性修复在独立 `codex/stage1-a-completeness` 目录验证后推送同一 PR） |
| base_commit | `55de86356e010dd2db374b7093d83f68ec788804`；本轮修复起点 `f4ce2fca3b6ae33bb485582ce189f6f7f052b19d` |
| final_commit | 以 PR #4 head 为准；本文件最后提交可用 `git log -1 --format=%H -- docs/handoffs/stage1_a.md` 查询 |
| summary | 完整本地 Main LoRA 训练运行器：数据溯源与资产校验、SFT/GRPO 迭代、训练状态恢复、费用与失败事实记录、PEFT adapter 导出。 |
| changed_files | 本轮仅 `training/{runner,lineage,assets,grpo_adapter}.py`、对应 A 测试、SFT/GRPO 配置模板和本交接；未改公共 Contracts/锁文件。 |
| tests_passed | 本轮 A 单分支 **60 passed / 5 skipped**，Python 3.11.16、macOS ARM64 CPU；Ruff/format 通过。跳过为缺 B 的既有采样集成、缺 C 的三个 Manifest/完整配置集成用例，以及仅在统一 Docker 验收启用的完整 GRPO 配置用例。最终三方与 Docker 证据见完整性审查记录。 |
| evidence_paths | [运行器测试](../../tests/test_training_run.py)、[SFT](../../tests/test_training_sft.py)、[GRPO](../../tests/test_training_grpo.py)、[Checkpoint](../../tests/test_training_checkpoint.py)、[资产/CLI](../../tests/test_training_assets.py)；本轮最终组合验收由 A 汇总。 |
| risks | 正式 Qwen 4B、CUDA/MPS 数值和性能、正式资产、真实 Hybrid 及训练效果尚未验收。本 PR 不发布 Stage Gate。 |

## 完整性审查与本轮补齐

| 实施方案要求 | 实现与验证 |
| --- | --- |
| §8 Main-only SFT | 逐个真实前缀和生成段计算标签；新运行器要求 C 的 SFT Manifest、Train split、Teacher/事件哈希引用、accepted/Main 记录与相同 tokenizer revision，拒绝未对齐 mask、重复决策及混合身份。 |
| §9 G=4 与新鲜 rollout | 配置驱动的 GRPO 按任务调度调用 B 的 `build_training_task`，每组四个独立 episode，共享当前 Main、冻结 Sub；每步更新 policy version，不消费离线旧 rollout 训练。 |
| §9 Reward/失败/费用 | 基础设施故障保留独立状态并按上限补采；缺组或零优势不更新。采样事实在 optimizer 前持久化；最终费用统计包含中断后重采的旧组，未知费用保持未知，并区分已提交训练进度的费用。 |
| §11 LoRA/Checkpoint | 只优化 Main LoRA；SFT→GRPO 校验 base/revision/文件/LoRA 指纹、SFT summary/checkpoint/export 相互指纹、逐个导出权重张量与 LoRA 配置，再使用新优化器；同阶段恢复 optimizer/RNG/游标。真实 tiny Qwen 验证中断后逐参数与连续训练完全一致。 |
| §16 / §18 运行入口与复现 | `run_training(config, stage, resume)` 连接数据、模型、训练循环、journal、checkpoint 和 adapter 导出；B 注册统一 `copatch train`，A 单分支保留相同命令入口。配置/任务/公开用例/初态/私有评分配置及所有训练角色模型资产纳入内容指纹。 |

本轮审查替换了旧交接中的过期状态：此前三方线上提交组合已有 599 项含 Docker 全量通过；未知费用、未提交结果、统一资产命令与 B/C 基础联调已完成。本轮新增代码的最终集成数量以对应完整性审查记录为准，不能把旧 599 项作为新代码的验证。

## 运行与配置

```bash
uv sync --locked --group train --python 3.11 --no-python-downloads
uv run --locked --group train ruff check src tests
uv run --locked --group train ruff format --check src tests
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --group train pytest -q -rs
uv run --locked copatch train --help
```

使用经过资产预检填写的 [SFT 模板](../../configs/sft_local.example.toml) 或 [GRPO 模板](../../configs/grpo_local.example.toml)。所有相对路径相对配置文件，Manifest 内数据文件相对 Manifest，任务引用相对其 JSONL。模板本身含待生成数据路径，不宣称直接可运行。

```bash
uv run --locked --group train copatch train --stage sft --config configs/sft_local.toml
uv run --locked --group train copatch train --stage sft --config configs/sft_local.toml --resume
uv run --locked --group train copatch train --stage grpo --config configs/grpo_local.toml
```

`run.max_steps` 表示计划消费的 SFT batch / GRPO group 次数；`optimizer_updates` 独立统计实际更新，零优势和无效组不冒充更新。固定种子决定每个 epoch 的排列，checkpoint 保存消费游标。`run.batch_size` 对 SFT 为决策条数，对 GRPO 必须为 1；GRPO group size 固定为 4。SFT 和 GRPO 输出使用不同目录；新运行拒绝覆盖既有结果，同配置恢复必须显式 `--resume`。

SFT Manifest `kind=sft`，每条决策包含原始 `input_ids/generated_ids/loss_mask`、task/episode/Main step、Teacher 和 tokenizer 身份、源事件引用及审核结论；C 校验哈希、源事件、所属任务和 split。Manifest 保留 accepted/rejected 全部审核记录；A 仅将 accepted 的 Main/Train 决策送入训练，全拒绝时显式报错。summary.input_counts 保留审核总数、接受数、拒绝数及有效 token 数。默认拒绝 synthetic；只有手写 Stage 1 验证配置可显式 `run.allow_synthetic=true`。

GRPO Manifest `kind=task`，每条运行清单为 `task_id/task/task_sha256/runtime/grader`；路径指向真实 TaskSpec、B 本地运行配置和 C 宿主评分配置。实际任务必须是 Local/Train/dynamic。Main 和 Sub 的 model_id/revision/path 必须与已校验资产对应；Main adapter 仅由 A 的 SFT checkpoint 注入。私有评分只进入宿主 Grader，未注册为模型工具。

输出目录包含 `checkpoint.pt`、`identity.json`、`training.jsonl`、`groups/*.json`、`summary.json` 和可供 PEFT/LocalModelClient 加载的 `adapter-step-N/`。这些是本地运行资产，不进入 Git。GRPO 的历史组只作审计证据，不重放优化。

每个 Adapter 内的 `copatch_lineage.json` 记录阶段、Base/LoRA 身份、当前 checkpoint 指纹和步数、adapter 权重/配置指纹；GRPO 另记录经核验的来源 SFT checkpoint 与完整 adapter 目录指纹。完整目录 hash 包含 sidecar，但 sidecar 不包含自身目录 hash，避免循环。B 通过无 torch 依赖的 `training.lineage.load_lineage` 核验文件，并从实际 sidecar 推导 C/D 的 `sft_origin`；来源不再只依赖评测配置声明。

C 的 GRPO Manifest 可将 `host_record_file/host_record_sha256` 直接指向 `groups/<attempt>.json`，按 episode ID 唯一选择 `attempts[].episode`，并与原始 B start/action/observation/end 事件对照。完整配置验收用例覆盖 `{task_dir}` 路径、四次实际 tiny 模型采样、Docker 评分及该引用。任务资产始终标为 synthetic；固定输出 bias 仅稳定产生合法 submit 动作，不能作为模型能力或正式训练效果证据。

## 恢复、算法和证据边界

- checkpoint 是已提交优化状态的依据；恢复不重复已提交的 batch/group。中断的 GRPO 尝试保留日志和费用，以新 attempt ID 重采当前 checkpoint 策略，避免覆盖工作区或复用旧轨迹。
- OS 文件锁防止同一输出目录多进程训练；崩溃后操作系统释放锁。JSONL 不完整尾部单独保存，完整事件保留；中部损坏显式拒绝。
- 当前原生 PyTorch GRPO 实现按 `G × completion_budget` 归一化，组内总体标准差，temperature 对齐、top_p=1，每个新组一次更新、beta=0。未声称采用 TRL 的默认实现，也没有启用 KL、多 epoch 或离线 replay。具体正式算法选择、数值容差、设备和 dtype 必须在资产预检中锁定。
- 本轮新增运行器测试使用真实随机小模型 forward/backward；GRPO 调度单测的评分/轨迹为明确手写协议 fixture。实际 B/C/Docker 证据由组合测试单列；这些测试不证明正式模型或 Benchmark 成绩。
- 未下载正式模型、数据或任务镜像，未发起付费请求。正式模型的 chat template/工具序列化、冻结 Sub 与真实仓库任务评分需资产 Gate 验收；合并 main 和 Stage 2 仍由负责人另行放行。
