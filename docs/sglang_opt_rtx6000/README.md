# SGLang SM120 优化记录精简总结

更新：2026-12-03。供郑老师继续优化及后续提交准备使用。本页以保留的原始结果为依据；没有新增 GPU 测试。历史环境为 8 × RTX PRO 6000 Blackwell，不能直接代表比赛 16 × Max-Q 的结果。

## 1. 接手时先看这四项

- 代码：`sglang-opt/`，分支 `opt/rtx6000-20261124`，当前提交 `0958d8a`。
- R004 状态：WIP，标签 `wip/r004-fi-rsag-unvalidated-20261203`；已本地提交，完整验证未完成。
- 全部试验清单（本地或外部资料：`trials_20261203.csv`）：包含失败、污染、中断和复测，不只选取较好的成绩。
- [设计和测试协议](README_SGLang_RTX6000自动优化设计_20261124.md)：保留原始测量方法；计分聚合问题见下一节。

## 2. 收益结论与本次发现的计分问题

| 方案 | 首次记录分数 | 后续复测汇总记录 | 应如何理解 |
|---|---:|---:|---|
| A05：PCIe-IPC all-reduce + NCCL P2P read | 1.1629 | 1.1198（两次复测汇总） | 有收益，但不能把 1.1629 称为三次独立成绩中位数 |
| B01f：A05 + int8 prefill 通信 | 1.2151 | 1.1599（两次复测汇总） | 有损量化方案；存在波动，仍需正式质量回归 |
| C02：compact verify + EP4 | 1.2389 | 1.1704（另一次独立试验） | 单次高分未稳定重现，不认定为新最佳 |

核查 `scripts/sglang_opt/controller.py` 的 `leaderboard()`：它按试验记录收集 `score`，用 `scores[len(scores)//2]` 取值。首次一条记录、两次复测合成一条记录时，只有两个 score，算法选较高的一个；同时 `n_reps` 会显示 3。因此旧文档中的“已确认 1.215× / 1.163×”是历史排行榜输出，不是三次独立分数的常规定义中位数。

本次没有修改计分代码、原始 JSON 或重新计算一个替代成绩。下一步应按每次重复的原始指标，以统一基线计算独立分数，再明确定义中位数和离散度。不要直接平均上述汇总分数冒充重算结果。

原始证据：

- A05 首次（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/trials/R001_A05_pcie_ar_p2pread/result.json`） / 复测（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/trials/R001_A05_pcie_ar_p2pread_confirm/result.json`）。
- B01f 首次（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/trials/R002_B01f_int8ag_fast/result.json`） / 复测（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/trials/R002_B01f_int8ag_fast_confirm/result.json`）。
- C02 首次（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/trials/R003_C02_minbs24_ep4/result.json`） / 复测（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/trials/R003_C02b_minbs24_ep4_rep/result.json`）。

## 3. 技术尝试与保留价值

| 阶段 | 主要尝试 | 结论与证据 |
|---|---|---|
| 参数扫描 | NCCL 协议、chunk、并发、DSpark、HiCache 等 | 已记录的扫描没有形成稳定领先配置；失败启动和下降结果保留在全量清单，避免重复踩坑 |
| R001 | PCIe-IPC all-reduce、all-gather、P2P read | all-reduce/P2P read 有价值，额外 all-gather 不应默认叠加；逐轮总结（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/rounds/R001/summary.md`） |
| R002 | bf16 RS + int8 AG，compact verify | int8 通信有数值损失；质量门禁只是开发集；逐轮总结（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/rounds/R002/summary.md`） |
| R003 | compact 阈值、EP4、breakable prefill Graph、调度 | EP4 单次高分需复测；Graph 对极短输入有价值，但较长 extend 可能变慢；逐轮总结（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/rounds/R003/summary.md`） |
| R004 | FlashInfer PCIe-IPC 替代 int8 通信的 NCCL 传输 | 当前四个 eager 微基准耗时增加约 5.6%–6.7%，完整服务未验收；交接记录（本地或外部资料：`../../results/sglang_opt_rtx6000_20261124/rounds/R004/summary.md`） |

已保存的瓶颈证据主要指向：MoE rank 到达时间不均衡、PCIe 通信、小增量 prefill 的 CPU 下发开销。正式基线和优化轮次的多 rank trace 保留，不仅保留 TP0，也不因实验失败而删除关键结论。

## 4. 郑老师后续优化顺序

1. 先修正并验证重复试验的计分聚合，冻结有效基线与噪声判断规则。
2. 在目标 GPU 环境重新建立稳定基线；对 A05 与 B01f 分开做质量、性能和稳定性验证。
3. 将 R004 看作可接续的实验，不默认启用 `SGLANG_INT8_AG_ALLREDUCE_BACKEND=fi`。检查完整服务集成、Graph/超容量回退和多流正确性，再判断是否继续投入。
4. 优先定位 MoE 不均衡、短 prefill 下发开销和通信重叠；保留负结果，避免仅用单次最快成绩决策。
5. KV cache 专项仍为历史保留项；如开始，需要新增持续负载、驱逐与恢复测试。

## 5. 精简后的保留规则

保留所有试验的 `result.json`、`spec.json`、`launch.json`；保留有效试验的逐请求账本、质量结果和汇总；基线、关键候选及复测保留完整遥测，正式基线和关键优化保留 profiler。R001–R003 总结、计划、微基准与工具、R004 WIP 依据均保留。`STOP`、状态文件、队列和数据集不作为日志清除。

移出项目：完整 Agent 对话流水、重复轮次提示/上下文、旧控制器备份、污染/中断试验的大附件、早期探索性 profiler、非关键试验的体积较大详细遥测和下载缓存。它们并非全部内容重复，而是后续阅读与提交的低优先级材料；原件保存在工作区外，可恢复。

备份：`/Users/chenxiang/DeepSeek_Agent_cleanup_backup_20261203/optimization-records/`。明细与 SHA-256 见 清理清单（本地或外部资料：`cleanup_manifest_20261203.json`）。这减少项目目录体积，不等于销毁备份或释放全部磁盘空间。历史状态文件是暂停快照，本地精简副本不是可直接恢复运行的完整服务器现场。

旧阶段性 PDF 保留作历史材料，其中“已确认最佳”的表述应以上述原始结果核查为准。


> 发布说明：本页保留历史实验/研究口径；运行配置与最新验证范围见 `docs/release/REPRODUCIBILITY.md`。未随仓库分发的原件以文字路径标注。
