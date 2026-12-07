# Wave 4 分机工程验证

## 正式训练与断点恢复

正式运行与下方三组冒烟分开。Dell 的 `wave4-120` tmux 会话使用
`artifacts/wave4-formal-120/`，GPU 持久盘使用
`/root/autodl-tmp/copatch-rl/wave4-formal-120/`。首次启动两端都须使用新目录。
固定 SSH 命令 `wave4-grpo-120` 在 GPU 服务端启用 `--formal-120`，
从封存 B3-v2 的两份未合并 LoRA 起跑。正式命令在 Dell 项目根目录执行。

```bash
set -a; . ./.env; set +a
export DEEPSEEK_MODEL=deepseek-flash
.venv/bin/python scripts/run_wave4_bridge.py --formal-120 \
  --run-id wave4-formal-120 --host copatch-gpu --forced-command wave4-grpo-120 \
  --expected-b3-sha256 f81e555168f42acfaffe0adc5ee7c9d5ec038e5519c1c60343f08988f51ab176 \
  --output-dir artifacts/wave4-formal-120 --workspaces-dir workspaces/wave4-formal-120
```

用 `--formal-120 --plan` 可单独查看题序。按原始 Train 文件顺序以 seed 42 连续洗牌两次，取第一遍全部 80 题和第二遍前 40 题。每组 4 条有效轨迹。每组开始独立检查镜像，空间紧张时优先移除后续不再需要或最晚才会复用的 Train 标签。D 盘低于 21 GiB 时停止继续分配，为 20 GiB 底线留出余量。

SSH 中断后最多重连 6 次。重连时核对 `latest.pt` 游标和 Dell 逐组记录，已提交但丢失回执的组只补记，尚未写出完整组的采样可能重做。进程退出后排查日志，确认没有同一任务仍在运行，使用相同入口和目录恢复。勿用冒烟目录恢复正式运行。

每 20 次实际更新导出 `snapshots/update-0020/` 等策略快照，跳过同分组时不增加更新数。夜间不评测 Dev。完成 120 组后导出 `snapshots/final/`，Dell 写入 `bridge_report.json` 后请求 GPU 执行 `/usr/bin/shutdown`。普通断线不会触发关机。另在平台设置 16 小时定时关机。最终停费以平台实例状态和账单为准。

## 三组冒烟记录

此流程先在 Mac 以玩具模型、模拟工人和评分器完成回环测试，随后于 2026-12-06 单次开卡通过真实 BF16 零步对齐和三个 Train 组的分机更新。[实机验收回执](../artifacts/wave4-bridge-smoke-ops/验收报告.md)记录了设备、逐组结果及停费账单。下文保留本次使用的命令和运行目录，再次使用同一目录会恢复已有进度。脚本不会替用户开机或关机。

## 开卡前在 Dell 确认

1. 同步经本地测试的桥接代码及上一步双 LoRA 改动到 Dell 和 GPU 的运行目录，保留已封存的 B3 推理、权重与回执。GPU 只需要代码、训练配置、原始 Qwen 和未合并 LoRA。私测、Docker、DeepSeek 密钥都留在 Dell。
2. 在 Dell 项目目录列出按 seed 42 选定的三个 Train ID 和镜像。确认 Docker 可用、所列镜像已准备好或能按组轮换、D 盘保留至少 20 GiB。无卡计划命令不连模型服务、不发 API 请求，不读取评分补丁。

```bash
cd ~/CoPatch-RL
.venv/bin/python scripts/run_wave4_bridge.py --plan --groups 3
docker info --format '{{.ServerVersion}}'
df -h /mnt/d /var/lib/docker
```

3. 原 `copatch-gpu` 受限 SSH 密钥的旧入口只接受已配置的命令。下一次部署时，在云端已有的命令白名单中单独增加固定词 `wave4-grpo-smoke`，让它只执行下列程序。保留原白名单和端口限制，不开启通用 shell，不复制 Mac 私钥。目录来自前次启动脚本，届时需在持久盘核实。这里不需要启动 vLLM 或 Docker。

```bash
ROOT=/root/autodl-tmp/copatch-rl
cd "$ROOT/repo" || exit 1
exec .venv/bin/python -m copatch_rl.training.grpo_server \
  --base-model "$ROOT/models/Qwen3-1.7B" \
  --b3-lora "$ROOT/b3-v2-pipeline/step3/b3_v2_sft_lora" \
  --config configs/training.toml --device cuda \
  --run-dir "$ROOT/wave4-bridge-smoke" --run-id wave4-bridge-smoke
```

## 一次开机完成两步

在 Dell 的 tmux 中运行下列命令。B3-v2 三轮权重文件的预期 SHA-256 沿用已有选模脚本中的封存值。若调整云端安装目录，修改受限入口的固定路径，保持同一份权重及配置。

```bash
cd ~/CoPatch-RL
set -a; . ./.env; set +a
export DEEPSEEK_MODEL=deepseek-flash
.venv/bin/python scripts/run_wave4_bridge.py \
  --host copatch-gpu --forced-command wave4-grpo-smoke \
  --expected-b3-sha256 f81e555168f42acfaffe0adc5ee7c9d5ec038e5519c1c60343f08988f51ab176 \
  --groups 3 --output-dir artifacts/wave4-bridge-smoke
```

- **第 2 小步**在同一个常驻 GPU 服务中核对 BF16、权重和配置身份，使用固定公开短前缀检查 4 个生成 token。策略与参考的逐 token 最大 logprob 差和平均 KL 必须均为零。未通过时不会调用工人或发起训练组。
- **第 3 小步**每道 Train 题采 4 条有效轨迹；基础设施重试可能增加实际尝试数。Main 使用无截断的 T=1，工人使用冻结 Flash、T=0、关闭思考，Dell 官方评分限时 900 秒。每组在 GPU 上检查行为概率、策略身份与冻结参考摘要。实际更新数查 `updates_completed`；同奖励组记录有效样本与 `updated=false`，不会强行更新或补挑题。
- **恢复**使用相同命令、run ID、题序、权重和两端目录。GPU 从 `checkpoints/latest.pt` 加载策略、优化器、游标和最后回执。Dell 在提交前保存整组；若 GPU 已提交而 SSH 回执丢失，使用组摘要核对并补记。若未采完整一组，只重跑该组，使用新的临时工作区，可能产生额外工人费用。
- **留存与停费**在 Dell 看 `artifacts/wave4-bridge-smoke/{zero_step.json,grpo_metrics.jsonl,grpo_trajectories.jsonl,bridge_report.json}`；逐组核对 4 条有效轨迹、官方回执、参考摘要和峰值显存。GPU 持久盘的 `wave4-bridge-smoke/checkpoints/latest.pt` 与 `snapshots/smoke-final/` 是恢复与单适配器交付物。命令退出或 SSH 断开不会关闭云实例。结束或阻断后立即在 AutoDL 关机，核对实例状态和停费时间。本轮验证不进入 Dev、Held-out 或长训。
