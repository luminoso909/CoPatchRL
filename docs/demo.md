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

随机小模型测试使用过以下临时依赖版本；它们尚未写入 A 所有的根依赖锁，正式版本由 A 的资产预检决定：

```bash
uv pip install --python .venv/bin/python torch==2.8.0 transformers==4.57.1 peft==0.17.1
.venv/bin/python -m pytest -q tests/test_models_local.py
```

该测试在内存构造随机模型，并在临时目录保存/重载；不下载预训练模型。安装额外包后使用 `.venv/bin/python` 跑可选 ML 测试，避免 `uv run` 同步锁定环境时移除额外依赖。

任务文件使用现有 `TaskSpec` JSON；`initial_snapshot` 和 `private_suite_id` 仅留在宿主侧，模型只接收 `task.public_view()`。以下 `runtime.toml` 是部署模板，需替换本地路径、真实 revision 和镜像 ID；所有相对路径以 TOML 所在目录为基准：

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
initial_root = "initial"
root = "workspaces"
readable_files = ["solution.py", "README.txt"]
public_suite = "public.json"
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

配置 Web 时任务、配置文件由 CLI 预登记，网页不能任意指定文件路径或 Python 工厂。仅监听 loopback，POST 校验 Host、Origin 和 CSRF token。任务配置在登记后变化会拒绝执行。当前 `python -m copatch_rl.app` 是实际可用入口；`copatch run/demo/web` 的全局命令注册交由 A 合并工程配置。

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

内部适配器实现 `generate_limited(..., max_output_tokens, timeout)`，后端实现 `run_public_tests_limited(suite_id, timeout)`；这是 B 内部能力，没有改公共 Protocol。所有 Main/Sub 生成 token、委派次数、测试次数、修改次数、Main 步数及墙钟均由宿主记账；输入 token 保留在 usage 与费用记录中。C 测试桥在整套测试上共享剩余期限并取消运行中的候选进程；C 内部 Docker setup/cleanup CLI 的固定超时仍由 C 管理。

C 的 `CExecutionBackend.create(...)` 封装 Workspace/Executor；`submit` 将 `Frozen` 快照登记到显式共享的 `snapshot_store`，独立 Grader 读取同一 store。源码/快照放入 B 持久化检查点后，可在新进程恢复并重新登记。新增的内部物理目录不会改变逻辑 workspace ID。

仓库任务由可信宿主用 C 的 `RepositorySuite` 构造 backend，TOML 可选择 `execution.factory="your_module:build_backend"`。工厂接受命名参数 `task, run_id, config, config_dir, resume`，返回同一 ExecutionBackend 能力；预先登记公开 suite、只读/可写路径、初始 revision 与镜像，不向模型开放构造权限。当前 C 仓库 pytest 报告为 `diagnostic_only`，B 保留该状态，不把诊断全过升级为可信评分成功。

`harness.evaluation.EvaluationAdapter` 对接 C Runner，校验冻结 mode、budget、allowed_files、初始 hash 与策略版本。宿主工厂还需绑定条件中的模型、Prompt、workflow 和实现 hash。C 当前 Outcome 不能表示未提交/未知成本；B 将这些尝试写入可注入 `failure_sink` 后显式抛出边界错误，不能由调用方捕获后丢弃失败样本。正式评测前由 C 扩展失败记账。`convert_events()` 将 B action/observation 和原始 Main 生成段投影成 C 可验证事件，其余原始事件继续留存。

## 5. 验证命令

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
```

单独 B 分支会跳过 C 尚未合并的集成模块，以及默认未装的 ML 依赖。C+B 合并工作树上的全部质量检查、可选 ML 和真实 Docker 结果见交接文档。Docker 项必须显式开启，使用已存在的不可变镜像，不自动拉取：

```bash
COPATCH_B_DOCKER_TESTS=1 COPATCH_B_DOCKER_IMAGE=sha256:YOUR_EXISTING_IMAGE_ID \
  .venv/bin/python -m pytest -q tests/test_harness_execution_docker.py
```

测试用手写函数和合成模型响应，执行、源码 hash、补丁、恢复和独立评分实际经过 C + Docker；这与使用真实 Qwen/在线 Sub 的验收分开记录。
