# R001 总结（2026-11-24，P0 通信方向）

**调查**
- 发现树内已有 FlashInfer PCIe-IPC all-reduce（`pcie_ipc_ar.py`，env `SGLANG_ENABLE_PCIE_IPC_ALLREDUCE`，默认关闭），基线 venv 的 flashinfer 0.7.4 支持，基线源码也支持。启动时会自动调优 1..768 行，即 decode 规模。
- 微基准（`rounds/R001/mb/`，8 卡）：调优后 PCIe-IPC AR 在 6 行时 5.8 us（NCCL 73 us），96 行 44 vs 101 us，768 行 368 vs 409 us。未调优的 seed 策略在 6 行时为 28 us。各 GPU 对之间 P2P 拷贝 50-54 GB/s（含跨 socket），NCCL 大消息 AR 只有约 28 GB/s busbw（8192 token 需 5.0 ms）。
- `NCCL_P2P_READ_ENABLE=1`：2048 token AR 1256→1028 us，8192 token 5025→4189 us（-17%）。CUDA_MEMCPY、P2P_LEVEL、PROTO=Simple、32 channels 均无收益或更差。
- 新 profile（`rounds/R001/dev_ag1/`）：c1 时 AR 降到 16%（25 us/次），但 kernel 最短 4.2 us、p90 57 us，说明主要时间是等慢 rank（EP8 专家负载不均），而不是传输本身。MoE/dense GEMM 已接近权重带宽 roofline。hc_mix 两个 kernel 共 10.7%。
- mt_c1 的 interactivity_p90 主要由输出短的请求的 TTFT 决定（增量 prefill 300-2000 token，约 0.1 s），因此 prefill 的 NCCL AR 很重要。

**代码改动**
- commit `7a54559`：新增 PCIe-IPC all-gather（`pcie_ipc_ag.py`，env `SGLANG_ENABLE_PCIE_IPC_ALLGATHER`，每 rank ≤4 MiB，bf16/fp32 workspace 在 graph capture 前构建），覆盖 logits 和 DSpark markov 的 gather。dev 引擎上 smoke 通过，gsm8k 0.96。

**提交的 trial 与得分（对比 B000）**
- A01 PCIe-IPC AR（env）：screen 1.077，confirm（fast）**1.112**（mt_c1 1.22，agentx_c4 1.24，mt_c16 tok 1.05，sharegpt 1.07，mt_c16 inter 1.00），当前最佳。
- A02 A01+AG（7a54559）：1.055，吞吐与 A01 相同，AG 无可测收益。
- A03 A02+P2P_READ：1.096（mt_c16 tok 1.10，sharegpt 1.105）。
- A04 A01+`--ep-size 4`：1.077，持平（mt_c1 1.235，其余持平）。
- A05 A01+P2P_READ（fast tier，无需改代码）：**1.163**（mt_c1 1.28，mt_c16 inter 1.19，mt_c16 tok 1.09，sharegpt 1.09，agentx_c4 1.16），超过 best×1.02，会自动 confirm。A06（A05+EP4）已写入 plan.json。

**失败与死路**
- hc_mix 的 split-K 增加 slice 反而更慢（M=6：80→160→320 slices 对应 12.6→25→43 us），瓶颈在 1 warp 的 reduce+sinkhorn kernel，需要真正的融合 kernel。
- 只调 exact-row 的 tuning 收益小（查表会映射到最近的已调 bucket），已回退。
- TBO 不支持 V4.1；`--ep-size 1` 无法加载（288 不是 128 的倍数）。

**下一步**：处理 rank 间等待（EPLB/冗余专家，逐层测 skew）；融合 hc_mix kernel；自写大消息 AR（P2P 带宽是 NCCL 的约 1.8 倍），目标是 prefill/TTFT。
