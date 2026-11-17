# Stage 1 B：运行、演示与接入

本分支实现 B 的完整 Stage 1 代码范围：动态 Main + Planner/Coder/Reviewer、固定与单体基线、预算与权限、事件与恢复、Local/Hybrid 适配、CLI/Web。默认演示使用手写合成模型响应和测试反馈，不执行候选 Python，也不代表真实模型成绩。实际 Docker 与随机小模型验证记录见 [B 交接](handoffs/stage1_b.md)。

## 1. 无资产演示

Python 3.11，在仓库根目录执行：

```bash
uv sync --locked
uv run python -m copatch_rl.app demo --path direct --run-id demo-direct
uv run python -m copatch_rl.app demo --path repair --run-id demo-repair
uv run python -m copatch_rl.app inspect demo-repair --events
uv run python -m copatch_rl.app serve --host 127.0.0.1 --port 8765
```

浏览器打开 `http://127.0.0.1:8765`，选择路径后运行。直接路径为 Coder → Patch → Test → Submit；修复路径增加一次失败测试、Reviewer 和第二次 Coder/Patch/Test。页面显示结果、最近检查点源码和完整事件。同一请求 ID 的重复 POST 只返回原任务，刷新仅查询；点击“新建任务”才创建新请求。浏览器会话保存当前请求 ID，服务端 SQLite 负责跨刷新、跨进程的去重。

`--workflow fixed` 使用确定顺序 Planner → Coder → Patch → Test → Reviewer → Coder → Patch → Test → Submit；`--workflow single` 只使用冻结 Coder 的工具循环。三种流程共用权限、预算、执行后端和持久化。固定流程会把真实 Planner/Reviewer 文本及当前代码版本反馈提供给下一次 Coder。

`SUBMITTED` 表示已冻结提交快照；独立 Grader 在模型循环之外评分。演示的 `grade`、`reward` 为 `null`，合成成本为 0。CLI 对提交/主动暂停返回 0，失败 episode 返回 1，配置/调用入口异常返回 2。`inspect` 成功读取返回 0，不重新调用模型。重复 ID 必须保持相同请求，否则显式报错。

应用 run ID 为 1–96 个字符，首字符为字母数字，其余仅允许字母数字、下划线和连字符。

## 2. 暂停、恢复与回放

```bash
uv run python -m copatch_rl.app demo --path repair --run-id paused-demo --pause-after-steps 2
uv run python -m copatch_rl.app resume paused-demo
uv run python -m copatch_rl.app inspect paused-demo --events
```

所有命令可传 `--artifacts DIR`，恢复时需指定同一目录。主动暂停发生在动作完成且检查点落盘之后。恢复重新构造模型/执行后端，校验配置指纹、事件链和源文件 hash，恢复预算、上下文、逻辑 workspace ID 与已提交快照；已完成任务恢复不会再次调用模型。暂停时间计入原 episode 墙钟预算。

恢复会同步 `app.sqlite3` 的结果；running/主动 paused 请求可显式恢复，failed 请求需人工核对后处理，不自动重新执行。

崩溃若留下检查点之后的未提交事件，系统无法判断外部请求或动作是否已经完成，会保留 `*-ambiguous.json` 并终止为 `INFRA_ERROR`，交由人工核对。应用执行与 CLI resume 持有同一个进程间锁。直接嵌入 `EpisodeRunner` 的宿主也必须串行化同一 episode，独立 rollout 使用独立 Runtime/backend。

产物结构：

```text
artifacts/
  traces/<episode_id>.jsonl     # 事件事实，逐条 checksum 链
  state.sqlite3                # 可从 JSONL 重建的事件/session 索引
  app.sqlite3                  # 请求去重与执行状态；不是可丢弃的事件索引
  checkpoints/<id>.json        # 原子写入的运行状态、源码与提交快照
  requests/<id>.json           # 恢复所需的宿主配置描述和请求参数
```

事件包括完整模型输入/响应、工具 action/observation、角色父子 session、预算及终态。保留实际模型返回名、revision、usage、请求元数据与代码 hash。损坏的末尾不完整行会隔离处理；完整行被篡改则拒绝读取。检查点中的源码用 Base64 编码保留原始字节，运行数据不进入 Git。

## 3. Local 与 Hybrid 配置

接入真实执行需要 C 的 `execution/`，真实 Local 推理需要 A 选定并登记的本地权重。B 分支不下载正式资产。`models` 模块懒加载 ML 库；缺包、缺权重或错误配置会显式失败。

在组合了 A/B/C 最新 PR 的审查树使用 A 锁定的训练依赖：

```bash
uv sync --locked --group train
uv run --group train pytest -q tests/test_models_local.py
```

该测试在内存构造随机模型，并在临时目录保存/重载；不下载预训练模型。独立 B 分支保留原依赖锁，不改 A 所有的锁文件；完整依赖和命令注册以 A PR 为准。

任务文件使用现有 `TaskSpec` JSON；`initial_snapshot` 和 `private_suite_id` 仅留在宿主侧，模型只接收 `task.public_view()`。以下 `runtime.toml` 是部署模板，需替换本地路径、真实 revision 和镜像 ID；普通相对路径以 TOML 所在目录为基准；`initial_root`、`public_suite` 可用唯一占位符 `{task_dir}` 指向本条任务 JSON 的目录，多任务可共用运行配置：

```toml
[run]
mode = "local"
policy_version = "policy-v1"
seed = 42
workflow = "dynamic"
artifacts = "artifacts"
context_chars = 24000
file_bytes = 128000

[main]
backend = "local"
model_id = "registered-main-model"
revision = "registered-immutable-revision"
model_path = "models/main"
adapter_path = "models/main-adapter"
device = "cpu"
dtype = "float32"
max_new_tokens = 1024
max_context_tokens = 32768
do_sample = false

[sub]
backend = "local"
model_id = "registered-frozen-sub"
revision = "registered-immutable-revision"
model_path = "models/sub"

[execution]
initial_root = "{task_dir}/initial"
root = "workspaces"
readable_files = ["solution.py", "README.txt"]
public_suite = "{task_dir}/public.json"
image = "sha256:REPLACE_WITH_REGISTERED_IMAGE_ID"
new_files = []

[execution.limits]
seconds = 2
memory_mb = 128

[prices]
# 每百万输入/输出 token 的 USD 单价；缺省表示未知成本。
# 只有确实按此口径为零时才填写 0，不用零冒充未知报价。
main = [0.0, 0.0]
```

`adapter_path` 可省略以使用冻结 Main base；正式训练策略必须由 A 提供正确 LoRA。Main 与 Sub 使用独立模型实例，三个 Sub 可共用冻结模型，但每次调用的 Prompt/Context/Session 独立。Sub 不加载 Main adapter；Main base 冻结，仅已标记可训练的 Main LoRA 参数可交给 A 的优化器。

`adapter_path` 的文件加载使用 `is_trainable=False`，用于推理。训练时由 A 将已配置可训练 LoRA 的 model/tokenizer 注入 `LocalModelClient`，客户端保留 LoRA 现有训练标记。

标准函数公开用例 `public.json` 格式：

```json
{
  "suite_id": "public-count-positive",
  "task_id": "count-positive",
  "source_path": "solution.py",
  "function": "count_positive",
  "cases": [{"case_id": "edge", "args_json": "[[-1,0,1]]", "expected_json": "1"}]
}
```

`suite_id`/`task_id` 必须匹配任务 JSON。可读文件与可修改文件分离：`TaskSpec.allowed_files` 决定修改权限，`execution.readable_files` 还可包含公开只读文件。新增文件必须同时列入 `allowed_files` 与 `new_files`；其初始读值为空，但只有以 `--- /dev/null` 开头的合法新建补丁才创建文件。普通原始文件丢失、未知路径、符号链接错误不会被当作空文件。

Hybrid 保持同一个本地 Main，只替换 `run.mode` 与 `[sub]`：

```toml
[sub]
backend = "http"
endpoint = "https://PROVIDER/v1/chat/completions"
model = "REGISTERED_SUB_MODEL"
api_key_env = "COPATCH_SUB_API_KEY"
timeout = 60
max_retries = 2
retry_delay = 0.5
max_new_tokens = 1024
```

密钥只通过命名环境变量读取，不放入 TOML/命令历史/仓库。HTTP 使用 HTTPS（本机测试允许 loopback HTTP）、拒绝跳转、限制返回大小和总重试时限。返回 usage 缺失或超时重试导致前次用量未知时，事件保留证据，成本为 `null`，不伪造 0，也不继续消耗未知总预算。

```bash
uv run python -m copatch_rl.app run --task task.json --config runtime.toml --run-id local-001
uv run python -m copatch_rl.app serve --task task.json --config runtime.toml --artifacts artifacts
```

配置 Web 时任务、配置文件由 CLI 预登记，网页不能任意指定文件路径或 Python 工厂。仅监听 loopback，POST 校验 Host、Origin 和 CSRF token。任务配置在登记后变化会拒绝执行。A PR 注册 `copatch` 命令；组合审查树可用 `copatch run`、`copatch serve`、`copatch inspect --episode-id ID`，与 `python -m copatch_rl.app` 共用实现。

## 4. A/C 的 Python 接入

保持公共 `run_episode(task, config) -> EpisodeRecord` 签名：

```python
from copatch_rl.harness.workflow import bind_runtime, run_episode

# runtime 由宿主按任务建立，含 main_client、sub_clients、backend、artifacts。
with bind_runtime(runtime):
    record = run_episode(task, config)
```

需要分组/恢复时使用 `EpisodeRunner(runtime).run_episode(..., group_id=..., episode_id=...)`；每组 4 条的调度与独立 Reward 属于 A。对真实完整动态采样可调用 `runner.trajectory(episode_id)`。返回原始 `input_ids/generated_ids/old_logprobs/loss_mask`，不从文本重新 tokenize。合成数据、无 group、缺失或失败的 Main 生成、检查点与事件不一致、贪心生成均不能导出 GRPO 轨迹。

Local `old_logprobs` 对应温度及 top-p 处理后的实际行为分布，A 重算新概率必须采用同一口径。每步 RNG 由 run seed、session、step、role 派生并记录。贪心调用保留点质量 logprob=0，同时标记 `grpo_eligible=false`；GRPO 要显式配置 `do_sample=true`。Local 使用完整前缀逐 token forward，不跨 session 保留 KV cache；这优先保证 Stage 1 的边界正确性，正式 4B 吞吐待预检评估。

内部适配器实现 `generate_limited(..., max_output_tokens, timeout)`，后端实现 `run_public_tests_limited(suite_id, timeout)`；这是 B 内部能力，没有改公共 Protocol。所有 Main/Sub 生成 token、委派次数、测试次数、修改次数、Main 步数及墙钟均由宿主记账；输入 token 保留在 usage 与费用记录中。C 测试桥在整套测试上共享剩余期限，传入 deadline/cancellation；C Docker 准备与执行共享期限，强制清理容器另有最多五秒安全宽限。

C 的 `CExecutionBackend.create(...)` 封装 Workspace/Executor；`submit` 将 `Frozen` 快照登记到显式共享的 `snapshot_store`，独立 Grader 读取同一 store。源码/快照放入 B 持久化检查点后，可在新进程恢复并重新登记。新增的内部物理目录不会改变逻辑 workspace ID。

函数与仓库任务均使用内置 C loader；仓库公开 JSON 按 `load_repository_suite` 的 `suite_id/task_id/tests/tests_hash/nodeids/image_id` 格式。公开测试与宿主独立评分分离，私有 Grader JSON 不进入模型上下文。受信 `run` 的自定义 `execution.factory` 仍可用；配置驱动的训练/评测只接受内置加载器。

`app.training.build_training_task` 为 A 返回 `(TrainingAdapter, TaskSpec, RunConfig)`。Main 注入 A 已验证的 model/tokenizer，保留 LoRA 可训练标记，拒绝 runtime 的 Main `adapter_path`。每条 rollout 独立 backend/session/workspace；调用者传运行级 `client_cache` 复用同身份冻结 Sub。A 负责 G=4、策略版本、资产 Manifest、优化器及 checkpoint。

`app.evaluation.evaluation_identity` 从实际运行文件构造冻结 Condition 的模型内容 SHA、tokenizer/adapter、Prompt、工具 Schema、实现、解码参数、公开/私有用例和不可变镜像身份；冻结后不得重算来迁就变更。C/D 动态组必须使用 A 训练导出的 `copatch_lineage.json`；A 的无 torch loader 验证 adapter 权重/配置 hash，B 核对 Main base 及实际 SFT 来源，拒绝将任意 adapter 仅凭声明标为 GRPO 后继。`build_evaluation` 在模型运行前逐项核验，并为 C `Attempt` 建立独立 episode/workspace。恢复同一 attempt 会重建宿主快照登记且不重复模型调用；协议不匹配显式失败。初始化 I/O 故障保留脱敏事件并作为 INFRA_ERROR 进入 C journal，运行期失败、未提交及未知成本也保留原分母。

首次真正改变源码的补丁单独冻结为 `first_revision`，随检查点恢复。episode 结束后宿主分别评分首版和终稿，向 C 提供 `initial_pass/public_pass` 与角色调用、token、合法动作、墙钟事实；任何私测结果都不回流 Main。`convert_events()` 保留原始 Main 生成段供 A/C 校验；`episode_start.env_seed` 绑定环境随机种子。

## 5. 配置驱动训练与评测

只在组合审查树执行手写 fixture / 随机模型验证。正式资产加载、正式训练和 Held-out 仍受阶段门槛限制：

```bash
uv run --group train copatch train --stage sft --config configs/sft.toml
uv run --group train copatch train --stage grpo --config configs/grpo.toml
uv run --group train copatch train --stage grpo --config configs/grpo.toml --resume
uv run --group train copatch evaluate --config evaluation.json
```

Local Teacher 原生 Main action 记录客户端提供的 Teacher model/revision 与 tokenizer revision，C `data.manifests.extract_sft_decisions` 从这些原事件提取，要求逐条显式审核；不允许外部 row 伪造身份或重 tokenize。Teacher tokenizer 必须与目标 Main 一致，由资产 Gate 验证。HTTP 客户端仍支持应用/Hybrid，但缺原生 token 段时不能导出可训练 SFT 轨迹。

训练入口委托 A `training.runner.run_training`；配置的 `[run]` 指定已校验输入 Manifest、输出目录、步数及 checkpoint，具体 schema 见 [A 交接](handoffs/stage1_a.md)。GRPO 输入任务行含 `task_id/task/runtime/grader`，路径相对所属 JSONL；私有 grader 路径由宿主管理。

评测入口委托 C `evaluation.command.run_evaluation`。示例配置的路径都相对此 JSON：

```json
{
  "schema_version": 1,
  "run_id": "synthetic-review",
  "output_dir": "artifacts/evaluation",
  "provenance": "synthetic",
  "max_attempts": 2,
  "tasks": [{"task_id": "fixture", "task": "task.json", "grader": "host-private.json", "family": "handwritten"}],
  "conditions": [{"path": "condition.json", "runtime": "runtime.toml"}]
}
```

每种 group/layer/mode 使用单独冻结 Condition 和对应 runtime，C 保存逐题 journal、完整协议与报告；所有尝试成本累计。单体/固定配置不需要 `[main]`。评测不得通过配置自报 `initial_pass/public_pass`；它们来自实际首版独立评分及与终稿源码绑定的公开反馈。

## 6. 验证命令

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
```

单独 B 分支会跳过 C 尚未合并的集成模块，以及默认未装的 ML 依赖。A/B/C 独立集成审查树上的全部质量检查、可选 ML 和真实 Docker 结果见交接文档。Docker 项必须显式开启，使用已存在的不可变镜像，不自动拉取：

```bash
COPATCH_B_DOCKER_TESTS=1 COPATCH_B_DOCKER_IMAGE=sha256:YOUR_EXISTING_IMAGE_ID \
  .venv/bin/python -m pytest -q tests/test_harness_execution_docker.py tests/test_app_completeness.py
```

测试用手写函数和合成模型响应，执行、源码 hash、补丁、恢复和独立评分实际经过 C + Docker；这与使用真实 Qwen/在线 Sub 的验收分开记录。
