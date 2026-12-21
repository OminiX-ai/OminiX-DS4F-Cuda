---
name: ds4f-cuda-run
description: 检查并前台原子运行 OminiX 的 DS4F-1214 CUDA 八卡实验，复核 C0 到 G1 的 OASP、SGLang 基线和配对证据。用于状态查询、三级漏斗实验、故障清理和里程碑验收，不用于普通 CUDA 编程或其他部署。
---

# DeepSeek-V4.1-Flash-1214 两机接手（vNext）

以 [SPEC.md](../../../SPEC.md) 为唯一现行执行契约，选手环境细节见 [ARENA.md](../../../ops/phase1/ARENA.md)。

## 现行红线

- **唯一选手入口**：仅连接 `ssh-agent.gaac.cloud`（C0: `/workspace/submission/larry_cx`）和 `ssh-gpu1.gaac.cloud`（G1: `/scratch/submission/larry_cx`），端口 `22220`，密钥 `~/.ssh/edgepod-tester1.key`。禁止运维账户或其他节点。
- **唯一目标模型**：[DeepSeek-V4.1-Flash-1214](../../../configs/models/1214.json)（修订 `1589ebaad349c28fa53ee02584ff0b48c1728522`）。
- **单 GPU 租约与前台原子运行**：仅主控 Agent 持有 G1 八卡操作权（子 Agent 严禁 SSH 到 G1）。单轮实验通过 `ops/phase1/atomic_run.sh` 在前台以硬超时 + `trap` 清理进程组的方式执行，**不再使用 90 秒 TTY `continue` 心跳**。未经用户明确授权不启动后台守护、systemd 或 tmux 队列。

## 接手与执行步骤

1. **只读巡检**：在 C0/G1 工作根执行 `bash OminiX-ds4f-Cuda/ops/phase1/arena.sh status`，并在 G1 核实 `python3 -B OminiX-ds4f-Cuda/ops/phase1/resources.py`（确认 GPU 0–7 空闲且无外部占用）。有外部占用则停止并报告。
2. **先过 Tier 0（1–3 min）**：所有脚本改动先在本地/C0 过语法和单测；通信与 CUDA 算子先用 `OminiX-Cuda` 微基准或单层 Hook 验证，未达门槛直接淘汰，严禁拉起 12 分钟整机引擎硬测。
3. **执行 Tier 1 / Tier 2（前台原子作业）**：
   - 使用 `bash OminiX-ds4f-Cuda/ops/phase1/atomic_run.sh --run-id <RUN_ID> --timeout <SEC> -- <CMD...>` 执行单轮实机任务；同配置下多组负载/诊断在单次热引擎生命周期内复用执行。
   - 核验四大常开特性（DSpark、双 CUDA 图、Radix 缓存、FP4 Indexer）实际命中与 5 例贪心一致性；失败保留轻量 `result.json` 与错误摘要，不覆盖旧记录。
   - 退出后确认 `atomic_run.sh` 已清理自有进程组且八卡显存恢复空闲。
4. **L0 / L2 归档分流**：
   - **日常 Tier 0/1 试错（L0）**：仅在 C0 保留轻量 `result.json` 并更新 [SPEC.md](../../../SPEC.md) 的 6 列看板，不重绘 HTML、不做全仓 SHA 公证。
   - **里程碑节点（L2）**：仅当阶段基线确立、优化通过 Tier 2（3 对配对全正、中位数 `≥+3%` 且超噪声、P95 `≤105%`、OASP 12 项全过）正式合入默认路径，或暂停交还环境时，同步 `G1 → C0 → Mac`，在受影响代码仓与根仓 `SYNC-LOG.md` 完成本地 Git 提交（不自动推送）。
