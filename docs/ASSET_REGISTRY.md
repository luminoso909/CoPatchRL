# Stage 1 资产登记

2026-11-17，负责人 A。模型与受控样本已取得并校验，真实数据评分与最小训练接口兼容原型通过；最终 Stage 1 状态见 [Gate 记录](handoffs/stage1_gate.md)。本机尚无通过正式训练预检的设备配置：BF16/MPS 的 GRPO 概率不一致，FP32/MPS 在安全内存上限内 OOM。CPU FP32 仅通过固定历史序列中一个 token 的前向/反传兼容原型，不是完整 CPU Rollout。

所有逻辑路径均相对于 Git 外、由每位成员自行设置的 `COPATCH_ASSETS_ROOT`。Git 只保存脚本、来源清单、配置、哈希和可公开的预检摘要，原始题目、源码快照、评分真值、权重、轨迹与 checkpoint 留在资产根或受控证据目录。

## 模型

| asset_id / 用途 | 官方来源与不可变 revision | 许可 | 字节数 | logical_path | 已核验状态 |
|---|---|---|---:|---|---|
| `main_qwen` / Main | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)；`cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0 | 8,060,917,568 | `models/main_qwen` | 13 文件校验通过；真实 bf16/MPS 加载、动作生成、有限梯度与零更新重载已测；logprob 一致性失败 |
| `frozen_sub` / Planner、Coder、Reviewer 共享权重 | [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/tree/2e1fd397ee46e1388853d2af2c993145b0f1098a)；`2e1fd397ee46e1388853d2af2c993145b0f1098a` | Apache-2.0 | 3,098,973,788 | `models/frozen_sub` | 10 文件校验通过；三个角色均有真实响应，并排除在 Main optimizer 外 |

目录 tree SHA256：

- Main：`0d4e207e73f80935be04a13a57819764d0c4b6913675c2b53243b9ef10527c4c`。
- Frozen Sub：`16b754d0a555ce96237433272b7cef9ce370f22b8fa7e2bf7a794286ac06ccc5`。

tree hash 使用 `copatch_rl.training.assets.asset_sha256`：按相对路径排序，对“路径、NUL、文件原始 SHA256”连续求摘要，不能用压缩包 SHA256 替代。逐文件权重、config、tokenizer 和模板载体的哈希见 `checksums/main_qwen.json`、`checksums/frozen_sub.json`；它们的公开副本在 `docs/evidence/stage1/*_manifest.json`，官方文件清单在 `configs/models.stage1.sources.json`。

Main 实际加载类为 `Qwen3ForCausalLM`（`AutoModelForCausalLM`）；Sub 为 `Qwen2ForCausalLM`。LoRA 原型配置为 `q_proj/v_proj`、rank 2、alpha 4、dropout 0，仅做兼容性验证，尚未选定正式训练超参。当前锁定环境为 Python 3.11.16、PyTorch 2.15.0、Transformers 5.23.0、PEFT 0.21.3。BF16/MPS 可用于本次推理和接口探针，**不得据此启动 GRPO**；正式设备必须先通过全部真实采样 token 与可微重算的一致性检查，阈值仍为 `atol=1e-3, rtol=0`。

加载架构、参数 dtype/device、737,280 个 Main LoRA 可训练参数、Sub 0 个可训练参数及 tokenizer/chat-template hash 见 [运行时元数据](evidence/stage1/model_runtime_metadata.json)。真实 Main → Harness → Planner → observation/checkpoint 已执行通过，见 [接线证据](evidence/stage1/dispatch_summary.json)。

## 受控数据和镜像

本 Gate 只用 MBPP 原训练题 602 和下述 SWE-smith 实例做接口预检，不产生正式 benchmark 成绩。

| 资产 | 固定来源 / revision | 许可 | 相对路径与字节数 | 状态 |
|---|---|---|---|---|
| MBPP 602，`full/train` | [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c)；`4bb6404fdc6cacfda99d4ac4205087b89d32030c` | CC-BY-4.0 | `preflight/stage1-data-20261117/raw/mbpp-602.json`；1,127 bytes | 单行响应与 HTTP `x-revision` 已核验；参考 Grader 为 SUCCESS，错误负例为 TEST_FAILED |
| SWE-smith row 45500 | [SWE-bench/SWE-smith-py](https://huggingface.co/datasets/SWE-bench/SWE-smith-py/tree/77cab9055d42ab4a5c25c89a8f937096db13558e)；`77cab9055d42ab4a5c25c89a8f937096db13558e` | MIT | `preflight/stage1-data-20261117/raw/swesmith-row45500.json`；4,033 bytes | 单行响应、完整树恢复和真实 Docker 验收通过；4 F2P / 2 P2P 与回归负例符合预期 |
| MBPP+ | [evalplus/mbppplus](https://huggingface.co/datasets/evalplus/mbppplus/tree/b2d74c91837c3f2a20c1299ae98133cbe7cfa077)；`b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | Apache-2.0 | 未下载正式资产；无本地字节数或资产 hash | 仅登记来源，不纳入本次 Gate |

两个原始 API 响应的 SHA256 分别为：

- MBPP：`cd4e7ef8322b3850094297d77e32e26ae765bf2388f3e355f444d9185fa4b840`。
- SWE-smith：`20edae90e5ab51a37b6373d9756fe1c40b40a4e609c665d1d34776a9cd6c452f`。

SWE-smith 固定实例为 `sqlfluff__sqlfluff.50a1c4b6.combine_file__19akfyic`，仓库源码为 MIT。其 [官方镜像仓库](https://github.com/swesmith/sqlfluff__sqlfluff.50a1c4b6) 提交链如下；不要把数据中的注错 `patch` 当成参考修复：

| 状态 | 固定提交 | 已保存 tar.gz 字节数 / SHA256 |
|---|---|---|
| 干净镜像快照 | `aeeb06ca3b23578861bd744ff600b2c8eb3c1159` | 2,902,425 / `09dd6b191e3fdf1961c5966ef878dcb085b17a0caf63b33c7ecde301d745ce4d` |
| 缺陷态、测试仍在 | `eb76d381ef7cf2668ec5a0614f32ec8614656ed7` | 2,902,440 / `8773340cac15d49084a85a532d3f11a38f3810090b24e7eb9dffe62fe9655761` |
| 删除 F2P 测试后的实例分支顶端 | `aef0e06e8446b621fbfc529d5803fd5c76496ef8` | 2,901,987 / `ab27242a4430e108f7f61611f3a42f43a29ce3c4a48d8eef481f3b5aaffd32fd` |

原上游提交为 `50a1c4b6ff171188b6b70b39afe82a707b4919ac`。三个压缩包、恢复测试和逐文件恢复清单位于 `preflight/stage1-data-20261117/{raw,sources,host}/`。缺陷态反向应用原始注错补丁后，4,623 个文件的清单与干净镜像快照一致；这只证明静态恢复，不能替代运行评分。

已构建项目自定义 SQLFluff 3.2.5 完整依赖镜像，平台 `linux/amd64`：

- 基础镜像：`python:3.11-slim@sha256:b701198cb708b68d9413ca67d6311bd97c9389a2c5fe4da0511fc652642366cd`。
- 本机 image ID：`sha256:7e47cda5ed934bac7435e70fa1f2bbce8819983233bb536a563ae9280b1029e3`。
- 依赖锁 SHA256：`e62177beb91b47e4e79f23edede9af67ef6864475722947c0426ae3f343d4846`；Dockerfile SHA256：`3affcb7dc8ca18f03c68b3b8319cb4ae4da11dbea3008fbb86ce47f3e4f42e54`。
- 仓库冻结锁为 `configs/stage1_sqlfluff.requirements.lock`，含 18 个依赖的精确版本与 wheel SHA256，内容与本次实际构建锁逐字相同。`scripts/assets/preflight_data.py image` 默认读取此锁，下载时使用 `--require-hashes`，已有 wheel 也严格对锁，不重新解析传递依赖；Dockerfile 由同一脚本确定性生成。构建记录在 `preflight/stage1-data-20261117/image/`。此镜像不宣称与官方 SWE-smith 镜像等价；最终镜像不带干净 SQLFluff 源码或 wheel。独立重建仍须记录并核对自己的 image ID。

独立 oracle 从固定官方测试文件静态提取，覆盖 4 F2P + 2 P2P、全部 19 条断言；预期值留在宿主。它重构的是 **公开上游测试语义**，不能称为未见私测；JSON 严格比较也不宣称与任意 Python 对象的相等操作通用等价。官方题面保持原文，代码围栏由与原文 SHA256 绑定的 A 审核记录放行。真实 `ingest → validate → Grader` 已通过：23 次 Grader 调用符合预期，C `validate` 在 Docker 实跑缺陷、参考和回归三种状态并返回 accept。后者是携带公开原始测试的可信源 QA，不能作为对抗候选的私测隔离证明。结果为 `preflight/stage1-data-20261117/evidence/summary.json`，SHA256：`b325bfa5195d042c74e522ac09af5055a619dcd4bd1f5a4365c880517ac4547f`。

## Hybrid 与数据隔离记录

一次真实 DeepSeek HTTP Sub 协议请求通过：请求和返回模型均为 `deepseek-flash`，输入 50、输出 89 tokens，889 ms，1 次尝试；服务端未返回不可变模型 revision。证据为 `checksums/preflight-hybrid.json`。这只证明该在线接口可用，不代表完整 Hybrid episode 或模型质量评测；实际金额未从该报告取得。

前期公开 viewer 调研已读取 MBPP+ 源 ID **8、9、11、12、14** 的题面、参考代码和 `test_list`，未执行或据其调参。冻结 Held-out 前须将这些已暴露内容及对应源题/近重复题族隔离，不进入未见评测分母，并保留暴露审计。这是评测前的污染控制，不是观察失败后删题。MBPP 602 和本次 SWE-smith 实例也登记为已用于 Gate 的训练来源样本。SWE-Gym、正式规模、仓库族分割和三源配比留待 Stage 2 审查。

## 复现入口

以下命令在包含本次资产工具的仓库 checkout 中执行。先设置 Git 外资产根和证据工作目录；原始 Gate 证据保存在资产根的 `gates/stage1-20261117`，可公开摘要随仓库提交在 `docs/evidence/stage1/`。

```bash
export COPATCH_ASSETS_ROOT="/path/to/copatch-assets"
export COPATCH_GATE_WORK="/path/to/gate-evidence"
uv sync --locked --group train --python 3.11 --no-python-downloads
uv run --locked --group train python scripts/assets/download_models.py \
  --manifest configs/models.stage1.sources.json --root "$COPATCH_ASSETS_ROOT"
uv run --locked --group train copatch assets verify \
  --config configs/assets.stage1.toml --root "$COPATCH_ASSETS_ROOT"
uv run --locked --group train python scripts/assets/preflight_data.py fetch \
  --assets-root "$COPATCH_ASSETS_ROOT"
uv run --locked --group train python scripts/assets/preflight_data.py image \
  --assets-root "$COPATCH_ASSETS_ROOT" \
  --base-image python:3.11-slim@sha256:b701198cb708b68d9413ca67d6311bd97c9389a2c5fe4da0511fc652642366cd
# A 审阅已保存的原题面后再执行此步。
uv run --locked --group train python scripts/assets/preflight_data.py verify \
  --assets-root "$COPATCH_ASSETS_ROOT" --description-reviewed
uv run --locked --group train copatch assets verify \
  --config configs/assets.example.toml --root "$COPATCH_ASSETS_ROOT"
```

严格模型数值诊断保留为独立命令。下列 BF16/MPS 配置的预期结果是 `passed=false` 与退出码 1（概率不一致），不能把它当成训练配置验收通过。它保存实际 Main 输出、LoRA adapter 和全部检查记录，不修改任何训练参数：

```bash
uv run --locked --group train python scripts/assets/preflight_models.py \
  --assets-root "$COPATCH_ASSETS_ROOT" --output-dir "$COPATCH_GATE_WORK/model-bf16-probe" \
  --phase all --device mps --dtype bfloat16 --sub-device mps --sub-dtype bfloat16
# 对上一步真实生成的固定 token 做 CPU FP32 兼容原型；不是重新采样。
uv run --locked --group train python scripts/assets/preflight_training_interface.py \
  --assets-root "$COPATCH_ASSETS_ROOT" --run-dir "$COPATCH_GATE_WORK/model-bf16-probe" \
  --output "$COPATCH_GATE_WORK/cpu-fp32-interface.json"
# 使用上述实际保存的零更新 adapter 做一次真实 Harness 工具接线。
uv run --locked --group train python scripts/assets/preflight_dispatch.py \
  --assets-root "$COPATCH_ASSETS_ROOT" \
  --adapter-path "$COPATCH_GATE_WORK/model-bf16-probe/adapter" \
  --output-dir "$COPATCH_GATE_WORK/dispatch-repeat" \
  --docker-image "$(docker image inspect --format '{{.Id}}' python:3.11-slim)" \
  --wall-seconds 600 --main-max-tokens 256 --sub-max-tokens 96
```

需要复验在线接口时，先在环境中提供 `DEEPSEEK_API_KEY`；下面命令会发送一次真实请求：

```bash
uv run --locked --group train python scripts/assets/preflight_hybrid.py \
  --endpoint https://api.deepseek.com/chat/completions --model deepseek-flash \
  --output "$COPATCH_ASSETS_ROOT/checksums/preflight-hybrid-repeat.json"
```

模型失败证据保留在 `$COPATCH_GATE_WORK/model-gate-run2/summary.json`，CPU 原型在 `model-logprob-diagnostic1/cpu_fp32.json`。新复验使用独立目录，不覆盖失败记录。数据通过证据位于 `$COPATCH_ASSETS_ROOT/preflight/stage1-data-20261117/evidence/summary.json`。本次按实施方案 §18.3 的兼容原型路径验收工程与资产接口；正式训练设备验证仍是 Stage 2 开训前置条件。
