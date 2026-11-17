# Stage 1 · C 交接

> 下文保留该成员 PR 交付时的历史状态。三个 PR 已合并；合并后的资产、真实接口、最终 743 项测试与设备限制以 [Stage 1 Gate](stage1_gate.md) 为准。

本轮最终三方组合验收已通过：**711 passed / 0 failed / 0 skipped**（全部 Docker 开关开启）；锁文件、Ruff 和格式检查通过。C 受测代码为 `52d780d21ea2a1240f0a21e492bb07becade5242`，后续本交接结果提交只修改文档。三方审查矩阵、环境与复现命令见 [完整性审查](https://github.com/luminoso909/CoPatch-RL/blob/stage1/a-training/docs/handoffs/stage1_completeness_review.md)。最终线上 head 见替代 PR #5；原 `2acd611` 与作者历史完整保留，尚未合并 main 或发布 Stage Gate。

| 字段 | 当前记录 |
| --- | --- |
| stage / owner | Stage 1 / C（execution / data / evaluation） |
| branch | `codex/stage1-c-eval-replacement`，替代已关闭的 PR #2；本轮补丁由独立 `codex/stage1-c-completeness` 工作目录提交 |
| base_commit | V2.1 基线 `55de86356e010dd2db374b7093d83f68ec788804`；本轮起点 `2acd61113f88fbc83120861c26229bfac06755ee` |
| final_commit | 对应 PR 的 head；可复核 `git log -1 --format=%H`，本文件不把自己的父提交冒称为最终 head |
| summary | 补齐宿主可信仓库 oracle、三类资产 Manifest、配置驱动评测、分层统计/图表、行为度量、持久化快照与执行期限；保留公共反馈和私有评分隔离 |
| changed_files | `execution/{grader,sandbox,workspace,fixtures}.py`、`data/manifests.py`、`evaluation/{behavior,command,metrics,reports,runner}.py`、C 专属测试与本文件 |
| tests_passed | 详见下方本轮实测；全项目最新三方 Docker 复验由 A 汇总到 PR 说明 |
| evidence_paths | `tests/test_execution_completion.py`、`tests/test_execution_sandbox*.py`、`tests/test_data_manifests.py`、`tests/test_eval_{behavior,completion,metrics,runner,reports}.py` |
| risks | 正式模型、原始数据、正式任务镜像和真实 Local/Hybrid 预检仍留在合并后的 Stage 1 Gate；本轮不发布 `stage1-accepted` |

## 一、实施方案对应与已完成范围

| 实施方案 | 实际实现与验证 |
| --- | --- |
| §6.4 / §18.3 Docker 隔离和超时 | 所有 Docker inspect/create/start/inspect 共享绝对期限和取消信号；清理保留有界安全宽限，无法确认清理就报错。只读源码、断网、非 root、资源与输出上限保持启用。预先取消可在镜像查询前结束，镜像身份记未知。 |
| §6.5–6.7 仓库独立评分 | 宿主登记的 `RepositoryCase` 精确覆盖唯一 F2P/P2P IDs，每例在 Docker 内运行一个候选调用；期望值、完整用例表和通过判定留在宿主。校验任务、冻结快照和源码 hash。多文件包验证缺陷、修复、回归及伪造 pytest 输出。 |
| §4.8 / §6.6 快照与恢复 | `save_snapshot` / `load_snapshot` 原子保存二进制安全的快照，校验 ID、路径、排序和 hash；测试另一个 Python 进程读取、篡改拒绝及写入失败保留旧版本。B 的会话恢复继续使用其已有检查点边界。 |
| §7.4 三类资产 | `AssetManifest` 独立表示 task / sft / grpo，固定许可、来源、版本、split、provenance、文件 hash 与各类计数。路径只允许相对、非链接文件。 |
| §7.4 SFT 监督追溯 | 每条 Main 决策绑定 Teacher 身份/版本、policy/tokenizer revision、事件文件 hash / event ID、接受/拒绝原因，并逐项核对原始输入、生成 token、mask、episode/task 和 synthetic 来源；accepted 与 rejected 分开计数。A 训练入口仅消费 accepted。 |
| §7.4 / §9 GRPO 追溯 | 保存的 `Trajectory` 绑定任务 Manifest 初态、旧策略、同 seed/model revisions 的四个独立 episode/workspace、原始 token/logprob/mask 和工具观察；核对起止事件、动作/反馈序列和独立宿主评分记录。登记记录不能代替当前策略重新采样。 |
| §12 / §18.7 评测入口 | `evaluation.command.run_evaluation` 读取本地 TOML/JSON，逐条件调用 B 的配置桥、Runner 和 Grader；冻结输入身份，重跑恢复已完成 attempt，拒绝同 run ID 修改配置。运行级 OS 锁阻止同一 run 并发执行；journal 追加前加锁重读，避免旧实例截断另一写者记录。 |
| §12.4 成本和重试 | 每 attempt 独立身份；所有尝试留 journal。成功重试仍累计前序成本，任一次未知成本则该 task/seed 总成本未知。按终局结果统计成功率，按全部尝试统计费用/行为。 |
| §12.7 / §13 统计 | 主 All-pass 分母包含所有 task/seed，另报 INFRA_ERROR 和测量覆盖。区分源任务数/seed/行数，逐 seed 报告；C/D 按 layer/mode/seed 严格配对做仓库/题族 bootstrap，单族只给描述性差值。 |
| §13.3–13.6 行为/报告 | 从 B 事实事件计算角色调用、token 已知/未知、合法动作、公开失败后的行为与墙钟时间；无测量保留 NA。输出逐题 JSONL、summary、CSV、失败清单、完整冻结协议及按条件/层/模式/seed 的 JSON/CSV/SVG。 |

未修改公共 `contracts.py`、依赖锁、A 训练实现或 B 应用实现；无需新增绘图依赖，静态图使用可独立查看的 SVG。旧交接中的“未与 B 联调”“未知费用未记账”“只能内存快照”等描述已由适配补丁和本轮实现取代。

## 二、可信评分的明确边界

原生 pytest 与候选代码同进程产生的报告始终标记 `diagnostic_only`。其报告内容或声称的 passed 数不能授予可信 SUCCESS。新增 trusted 路径仅接受宿主审核登记的逐项 oracle，且只有全部 F2P/P2P 独立检查通过才返回 SUCCESS。

候选返回空输出、非法 JSON、非 UTF-8 或 NaN 属于 TEST_FAILED，不会通过伪造输出变成基础设施重试；宿主注册损坏仍为 INFRA_ERROR。

正式 SWE-smith/SWE-Gym 资产接入时，需要逐项核实缺陷起点、参考修复和回归，并登记独立 oracle 映射。当前实现不宣称任意上游 pytest 都已经自动转成可信私测。不能通过放宽报告标志、删去难测项或缩小 F2P/P2P 分母绕过此门槛。

`Frozen.purpose` 区分 `submission` 与 `first_revision`：后者是 B 在首次成功修改后保存的宿主冻结副本，用于事后计算首版通过率。它不冻结活跃工作区，也不把评分细节回传模型。没有可核验的首版评分保留 NA，不能用初始缺陷状态替代首版候选。

## 三、接口与配置

- `execution.grader.load_task(path) -> Task`：宿主 JSON 注册包含 `schema_version=1`、`task_id`。函数任务为 `source_path/function/cases`；仓库任务为 `f2p/p2p/repository_cases`，每项含 `case_id/source_path/function/args_json/expected_json`。此文件不进入模型视图。
- `execution.fixtures.load_repository_suite(path)`：仅加载公开测试。字段为 `suite_id/task_id/tests/tests_hash/nodeids/image_id`，`tests` 中每项为 `path/content`；校验公开目录、固定镜像和测试文件 hash。
- `data.manifests.build_manifest` 计算清单；`verify_manifest(path, expected_kind=..., allow_synthetic=False)` 校验。SFT/GRPO 必须引用 `task_manifest={path,sha256}`；任务清单用任务文件路径时还需 `task_sha256`，防止引用内容在注册后漂移。
- SFT JSONL 行包含 Main 原生序列、Teacher、policy/tokenizer revision、`event_file/event_sha256/event_id`、`acceptance/acceptance_reason/provenance`；这些身份字段与原事件逐项一致。
- `extract_sft_decisions(directory, event_file, reviews={event_id: SFTReview(...)}, split=..., provenance=...)` 从 B 原始 Main action 提取上述字段；每条动作必须有明确接受/拒绝与原因，不能由审核者覆盖模型身份、重写事件或补造 token。Local Teacher 记录实际已登记的模型/tokenizer 身份；当前 HTTP 客户端不提供原生生成 token，不支持可训练 SFT 导出。在线 Teacher 为可选路径，Local Teacher 与目标 Main 的 tokenizer 兼容性留给资产 Gate。
- 资产 `provenance` 与事件 `synthetic` 含义不同：手写任务资产始终标为 synthetic，但可由真实本地模型采样（事件 synthetic=false）。real 资产拒绝 Mock 事件。接受前一种组合不会把手写任务、随机小模型或机制测试宣称为正式实验。
- GRPO JSONL 行为 `{trajectory, provenance, event_file, event_sha256, host_record_file, host_record_sha256}`，不作为离线 GRPO 更新输入。宿主记录可为评分后单个 EpisodeRecord，或 A 现有 `groups/<attempt>.json`（从 `attempts[].episode` 按 episode_id 唯一定位）；整个文件 hash 固定后完整比较 EpisodeRecord。B 的 episode_end 尚无 grade/reward，故仅用它核对终局非评分字段，不能要求 B 伪造评分事实。
- `Runner` 可接 `attempt_harness(condition, task, seed, Attempt)`。B 配置桥使用该入口确保重试的新工作区身份；旧三参数 harness API 保留兼容。
- `Outcome` / journal 记录宿主测得的 `initial_pass/public_pass/telemetry`，未知均保留 null。评分结果与候选报告分开。

`copatch evaluate --config <配置>` 由 B 注册，C 接受如下顶层结构（路径相对配置文件）：

```toml
schema_version = 1
run_id = "dev-check"
output_dir = "artifacts/eval"
provenance = "real"
max_attempts = 1

[[tasks]]
task_id = "registered-task"
task = "task.json"
grader = "host-grader.json"
family = "registered-family"

[[conditions]]
path = "frozen-condition.json"
runtime = "local-runtime.toml"
```

每个条件使用独立 runtime；A/B/C/D、function/repo 和 Local/Hybrid 不混合归因。B 的 `evaluation_identity` 生成可核对的实际身份字段；条件不得用未校验的口头版本号代替文件、模型和接口 hash。

## 四、实测与复现

开发与单元测试只使用手写 fixture/合成事件；Docker 实际执行候选。没有下载正式模型、数据或正式任务镜像，也没有发送付费 API 请求。

本轮 C 独立目录最终非 Docker 回归为 **314 passed / 46 skipped**，Ruff 检查与格式检查通过；中间一次 Docker 全量为 **338 passed**（43.21 秒）。随后补充的输出分类、追溯、并发和 Teacher 原始事件提取修复，均由最终三方 **711 passed / 0 skipped** 的完整 Docker 验收覆盖；338 仅是中间结果。

补齐实际 B→SFT 提取及资产/采样 provenance 区分后，C 独立非 Docker 回归更新为 **314 passed / 46 skipped**，Ruff 与格式检查通过；真实 Local action→提取接口的联合测试由 B 保存并在组合代码上验证。

```bash
uv sync --locked
uv run ruff check src tests
uv run ruff format --check src tests
COPATCH_DOCKER_TESTS=1 uv run pytest -q
```

需要本机已有 `python:3.11-slim` 和 `copatch-public-pytest:dev` 开发镜像，后者为 linux/amd64。三方完整集成还需 A 的 train 依赖、B 的 Docker 开关及不可变镜像 ID，统一命令由 A 的复验报告给出。正式模型能力、正式数据质量和真实模型训练效果不由本轮测试证明。

## 五、合并后资产 Gate：公开题面代码围栏修复

本补丁基于三方 PR 已合并的 `c6e4bfc71c42599ecad5eb6af1de5ab6bf4d0782`，修复 SWE-smith 公开题面包含缺陷代码围栏时仍被无条件拒绝的问题。上文是此前开发交接的历史记录；本节不代表资产 Gate 已通过。

| 字段 | 本次记录 |
| --- | --- |
| stage / owner / branch | Stage 1 资产 Gate 阻塞修复 / C / `codex/stage1-c-public-description` |
| base_commit / final_commit | 基线 `c6e4bfc71c42599ecad5eb6af1de5ab6bf4d0782`；最终提交为包含本节的独立修复提交，可用该分支 `git log -1 --format=%H` 复核 |
| summary / changed_files | 仅修改 `data/ingest.py`、`data/validate.py`、`tests/test_data_ingest.py`、`tests/test_data_validate.py` 与本交接；公共契约不变 |
| tests_passed / evidence_paths | 定向回归 **66 passed / 5 skipped**；全部 `test_data_*` **124 passed / 5 skipped**；非 Docker 全量 **633 passed / 60 skipped**；`ruff check src tests` 与 `ruff format --check src tests` 通过。用例证据见上述两份测试文件 |
| risks | 本轮使用手写缺陷/修复/测试 fixture 与 Fake runner；未下载资产、未运行 Docker/GPU，真实 SWE-smith 资产与完整 Gate 由 A 继续验证 |

- [x] 宿主原有 `description_reviewed=True` 仍必需；含代码围栏的题面另需 `description_code_review={description_sha256, reviewer, reason}`。哈希格式为 `sha256:<原题面 UTF-8 SHA-256>`，reviewer 与 reason 必须为非空字符串。
- [x] 审查记录只保存到 `private_index` 顶层，公开任务描述逐字保留，审查身份/原因不进入 `public_view` 或公开 Manifest。`validate` 重验同一记录，并核对原始题面与任务描述相同；缺记录、错哈希、空字段、旧审查后的改字或移除围栏均拒绝。
- [x] 审查仅允许公共代码围栏，不覆盖 diff、参考答案标记、已知答案/补丁、完整参考实现或测试泄漏的硬拒绝。新增回归覆盖公开缺陷代码、审查失效及有效审查仍不能放行参考实现/测试。
- [x] A 已按原题面填写哈希审查记录，真实 SWE-smith 三状态 Docker QA 返回 accept；见 [Gate 证据](../evidence/stage1/data_summary.json)。本补丁自身不改写正式题面或单独授予标签。

本次命令使用现有 C 虚拟环境：`UV_CACHE_DIR=<可写临时目录> uv run --no-sync pytest -q`，数据定向命令追加相应 `tests/test_data_*.py`，Ruff 同样经 `uv run --no-sync` 执行。已确认 import 指向本 C 副本源码。普通 `uv run` 被默认缓存写权限阻断，新离线缓存又缺少构建依赖，故没有重新同步依赖。首次沙箱内全量测试为 621 passed、60 skipped、6 failed、6 errors，失败均因本机回环端口绑定被禁止；获环境许可后原样重跑为上述 633 passed。所有通过命令退出码为 0，未将跳过的 Docker/可选依赖测试记为通过。
