---
name: ds4f-cuda-run
description: 检查并前台运行 OminiX 的 DS4F-1214 CUDA 八卡实验，复核 C0 到 G1 的 OASP、SGLang 基线和配对证据。用于状态查询、故障恢复和性能验收，不用于普通 CUDA 编程或其他部署。
---

# DeepSeek-V4.1-Flash-1214 两机接手

**Mac 同步**　每次回传代码、进度、结论和测试证据后，按[同步策略](../../../CUDA-PLAN.md#mac-本地-git-与同步记录)完成本地提交，核实三仓 SHA 与根仓 SYNC-LOG.md。只在 Mac 提交，不推送。

**现行约束**　仅连接 `ssh-agent.gaac.cloud` 和 `ssh-gpu1.gaac.cloud`，端口 22220，选手密钥 `~/.ssh/edgepod-tester1.key`。只在前台执行。先查最新批次锁、独立检出和项目进程。旧计划 PAUSED 时还须检查独立诊断，严禁重复占卡。没有新的明确授权时跳过所有后台启动、续跑和托管步骤。

**当前选手容器**　按[arena-agent 与 arena-gpu1 接手步骤](../../../ops/phase1/ARENA.md)操作。C0 的 `/workspace/submission/larry_cx` 保存主副本，G1 的 `/scratch/submission/larry_cx` 为可清理副本。先用 `arena.sh status` 查询。下文涉及旧工作根、旧设备或 systemd 的操作仅适用于历史部署。

连接前核对当前选手入口、账号和密钥。两机均只用选手身份，禁止复用运维会话、运维密钥或运维跳板。仅当用户明确要求本次使用运维账户时，才可按指定范围操作。选手登录失败、身份不明或权限不足时，停止受影响的远程操作并报告，继续可独立完成的本地工作。

唯一被测模型是 [DeepSeek-V4.1-Flash-1214](../../../configs/models/1214.json)。核对清单中的 checkpoint、revision、G1 验证标记与服务身份。发现不符时记录并排除该轮，禁止换用其他模型或沿用其结果。

若 G1 计划含 `diagnosis`，按运维手册的“固定种子后的环境交叉诊断”接手。原 B0/B1 一致性失败仍保留。查看 `current`、`diagnosis.probes`、`diagnosis.comparisons` 和 `diagnosis.outcome`。使用现有 omx-plan 续跑，避免重复 arm。只有完整复现原两臂并且交叉组连续两次通过，才进行条件快筛。结果仅供诊断。

以本仓 [验收指南](../../../CUDA-PLAN.md) 和[运维手册](../../../ops/phase1/README.md)为准。先区分查询、等待、恢复和新实验。查询只读。执行前确认目标机器、当前轮次、用户约束与既有授权。

1. 在两机工作根分别运行 `bash OminiX-ds4f-Cuda/ops/phase1/services.sh c0 status` 或 `g1 status`。C0 运行 `python3 -B OminiX-ds4f-Cuda/ops/phase1/link.py ping`。G1 运行 `python3 -B OminiX-ds4f-Cuda/.agents/skills/ds4f-cuda-run/scripts/status.py`。核对用户服务自启和 Linger、调度 PID、轮次、引擎归属、外部占用。Mac 导出的报告只是快照。
2. WAIT_GPU 由队列等待八卡独占。加载期进程逐步加入，不能据此判成已通过。RUNNING 且进程健康时沿用当前作业，不启动第二个引擎。DISPATCH_STOPPED 表示进程仍在但挂起，PAUSED 是调度保存的暂停点。先核实原因与授权，按手册用 resume 恢复。调试器控制时需另查。外部占用交由管理员释放。只操作本次自有服务。
3. 失败先看 G1 的 `.phase1/records/<id>/result.json`、`gpu.jsonl` 和对应日志，再查 C0 同编号的事件及工具账本。BLOCKED 先查 omx-recheck 是否正在执行手册规定的单次同种子复验。其余情况按证据修复，保留旧记录，不能覆盖为成功。只导出已筛选的证据。工具写操作结果不明时查回执，禁止盲重放。
4. 按[测试说明](../../../tests/phase1/README.md)从快速集开始。核对 TP8/EP8、投机验证、两阶段图重放和前缀命中，比较双方的输入摘要、贪心 ID、实发数、实际并发与软件版本。用 audit.py 复算通过轮次。失败和不可比项写入报告，单轮差异不得作为正式增益。
5. 交接时记录当前轮次、已证实结果、未决风险、下一动作和预算到期时间。G1 根据记录生成[报告](../../../reports/phase1/index.html)。REVIEW 仍需独立重建、复验和签核。
6. 开发或验收时按[项目优化规则](../../../CUDA-PLAN.md#optimization-policy)区分推理、KV Cache 和韧性收益。检查 SGLang 自身缺陷及候选清单未覆盖的瓶颈。确认有效后把优化接入适用范围内的默认路径，验证无实验参数启动、实际命中和回退。低收益或负收益实现默认关闭，正确性失败立即回退。不得改写冻结基线。
