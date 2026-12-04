# Dell WSL2 与 AutoDL 分机运行

Mac 负责管理。Dell 在 D 盘的 Ubuntu 中运行 Docker、Agent、评分和日志。AutoDL 只提供模型推理。Dell 的 tmux 会话可在 Mac 断开后继续运行。保持 Windows 唤醒并联网。

## 登录与存储

Windows 已配置 Tailscale Serve，将私网 TCP 2222 转发到回环 2223。只在获准的 Tailscale 网络内使用，不向校园网开放端口。首次连接时从 Dell 本机核对 SSH 主机指纹。将下面的 DELL_HOST 换成该节点的私网地址。

```bash
ssh -t -i ~/.ssh/id_ed25519_dell -p 2222 lucius@DELL_HOST 'cd ~/CoPatch-RL && tmux new -A -s copatch'
```

Windows 当前用户登录后启动 Ubuntu。若关闭过 WSL，在 PowerShell 执行 `wsl -d Ubuntu` 并保持窗口打开。用 `tailscale serve status` 检查转发。镜像网络和回环 SSH 无需刷新 WSL IP，无需旧版脚本。Docker 拉取使用 Windows 本机代理 127.0.0.1:7897。

在 Dell 用 `df -h /var/lib/docker /mnt/d` 和 `docker system df` 查看容量。Docker 使用独立的 19 GiB 分区。Windows 侧用 `Get-PSDrive D` 复核，低于 25 GiB 停止批量预拉，至少保留 20 GiB。项目私有配置留在权限 600 的 .env，Stage 3 不需要外部 API。

## 无卡检查

在 Dell 项目根目录运行。第一条检查已安装批次，第二条列出完整 Dev 缺少的镜像。两条都不会调用模型或创建评测记录。

```bash
.venv/bin/python scripts/run_stage3.py --available
.venv/bin/python scripts/run_stage3.py
```

## GPU 可用后

1. 在 AutoDL 数据盘项目根目录（包含 repo、models 和 serve.sh）运行 `bash serve.sh`。现有启动文件使用 0.45 显存比例，为 B2 的原始 1.7B 留出空间。8B-AWQ 服务绑定回环 8000。B0、B1 不加载 Main，B2 延续 Transformers 贪心推理，记录裸权重摘要。三组可共用同一服务。
2. Dell 的 SSH 别名 `copatch-gpu` 使用独立密钥。云端受限入口仅接受固定的 B2 命令和 `sub` 数据通道。若重启后地址改变，更新 Dell 的 SSH 配置并核对主机指纹和公钥授权。Mac 的管理员密钥留在 Mac。
3. 在 Dell 用 `tmux list-windows -t copatch` 检查 model-link。若未运行，在项目根目录执行下面第一条命令。第二条应能看到 Qwen/Qwen3-8B-AWQ。

```bash
tmux new-window -d -t copatch -n model-link -c "$PWD" '.venv/bin/python scripts/stage3_link.py'
curl -fsS http://127.0.0.1:18000/v1/models
```

4. 在 Dell 的 copatch 会话设置 COPATCH_REMOTE_ROOT 为 AutoDL 数据盘项目根目录的绝对路径，与受限入口所用目录一致。然后启动当前批次。也可以只指定 b0 b1 或 b2。

```bash
.venv/bin/python scripts/run_stage3.py --available --run b0 b1 b2
```

每组在 `artifacts/stage3/<组名>/` 保留 episodes.jsonl、run_identity.json 和 summary.json。按完整冻结的 20 题生成序号和汇总，缺题仍在分母中。重复同一命令可跳过已结算题，重试工程故障。若要只运行指定题，用可重复的 `--instance-id` 替换 `--available`。

## 换批和验收

先核对三组逐题记录。只对三组均已结算、且之后暂不需要的 Dev 标签按需释放空间。保留原有 Stage 2 镜像、评分回执和日志。按完整检查列出的标签分批执行 `docker pull`，再运行当前批次。中途断开时若有未落盘的同名工作区，先另存该目录再重跑。切换批次时保持题单、权重、输出目录不变。

最终逐组确认 completed 和 total 都为 20，valid_grade_coverage 为 1，ungraded_tasks 为空，再比较解决率、token、耗时与拓扑指标。Stage 3 仅使用 Dev，Held-out 继续封存。
