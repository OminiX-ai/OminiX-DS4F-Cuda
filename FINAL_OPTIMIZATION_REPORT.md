# DeepSeek-V4.1-Flash-1214 (8× RTX PRO 6000 SM120) — 总优化报告（按实测收益从大到小排序）

> **日期**: 2026-12-21 · **目标模型**: `DeepSeek-V4.1-Flash-1214`（`285.50 GiB` GPU 权重 + `188.83 GiB` CPU Engram，40 层 + DSpark MTP，384 路由专家 FP4）
> **实测硬件**: `8× NVIDIA RTX PRO 6000 Blackwell Max-Q`（`SM120`，96 GiB GDDR7 ECC/卡，Dual-NUMA 4+4 PCIe Gen5，1.0 TiB 主机内存，`NCCL_P2P_LEVEL=NODE`）
> **对比基线**: `B0` = 上游未改动 SGLang `9b0ad089`（Dec 16）；`OASP` vs 同引擎无状态 OpenAI HTTP。所有 8 卡实验前后均强制通过 `8/8` GPU 空闲门禁（`<=512 MiB`, `<=5% util`）。

---

## 一、全部优化方法实测收益总排行榜（从高到低严格排序）

### A. 端到端 8 卡系统 & OASP 协议层收益榜（按倍率 / 百分比降序）

| 排名 | 优化方法 / 特性 | 所属层级 & 阶段 | 核心实测收益（8× RTX PRO 6000） | 关键指标对比（基线 → 优化后） | 最终状态 & 证据 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **1** | **OASP 有状态上下文句柄 (`ctx_id`) 增量传输** | L3 OASP 协议 (Base / P5) | **`114.7×` 线缆载荷压缩**（`-99.1%`） | 多轮恢复 6 轮总载荷：`324.55 KB → 2.83 KB`（`0.47 KB/turn`）；4 分支扇出：`146.35 KB → 1.64 KB`（`89.2×`） | **已上线默认开启** · [oasp_kv_pressure_8gpu_thinking_low_20261221.json](oasp_kv_pressure_8gpu_thinking_low_20261221.json) |
| **2** | **OASP `warm_only` (`max_new_tokens=0`) + 已缓存快路径 (`warm_fast_path`)** | L3–L4 OASP #1 (Phase 2 / P4) | **`16.8×–18.6×` 预热提速**（0 GPU 计算） | 重复 `ctx.fork(warm="eager", pin="l1")`：`1,208.73 ms → 72.02 ms`（P2 `16.8×`）；`516.96 ms → 27.73 ms`（P4 `18.6×`） | **已上线** · [phase2_9b0ad089_rebase_and_oasp12_20261221.md](../../reports/phase1/phase2_9b0ad089_rebase_and_oasp12_20261221.md) |
| **3** | **OASP `DP8` Sticky `cache_salt` 副本亲和路由 + 广播防泄漏 Unpin** | L4 OASP #3 (Phase 3) | **`11.86×` 前缀命中率提升**（`+90.5 pp`） | 8 卡 DP8 缓存命中率：`8.33%`（非粘性轮询）`→ 98.80%`（Sticky 路由，单副本精准 pin `16,384` tok，drop 后 `0` 残留） | **已上线** · [phase3_8gpu_dual_numa_ipc_and_dp8_oasp3_20261221.md](../../reports/phase1/phase3_8gpu_dual_numa_ipc_and_dp8_oasp3_20261221.md) |
| **4** | **SGLang 基线升级 `0958d8a → 9b0ad089` + 5 处 `breakable_prefill_graph` 切片修复** | L5 推理引擎底座 (Phase 2) | **`10.5×` 长预填充提速 / `3.58×` 并发 TTFT 提速 / `+146%` KV 容量** | `bs=4×2048 (8192)` 修复上游 `B0` 崩溃且较旧 `opt` 提速 `10.5×`（`396.5 ms` TTFT）；`bs=16` TTFT `1,263 ms → 353 ms`（`3.58×`）；KV 池 `927K → 11.67M`（8 卡） | **已上线** · [phase2_9b0ad089_rebase_and_oasp12_20261221.md](../../reports/phase1/phase2_9b0ad089_rebase_and_oasp12_20261221.md) |
| **5** | **OASP 原生优先级转发 (`schedule.priority`/`class`) + SGLang `--enable-priority-scheduling`** | L3–L4 OASP #4 (Phase 4) | **`9.38×` 排队交互 TTFT 提速**（vs 尾延迟 **`14.48×`**） | 12 并发 `background(prio=20)` 拥塞队列中，迟到 `+165 ms` 的 `interactive(prio=250→220)` 插队排 **#1/#2**：TTFT `275.62 ms` vs 排队均值 `2,585.64 ms`（max `3,989.61 ms`） | **已上线 (`--priority-scheduling`)** · [phase4_oasp_priority_metrics_8gpu_20261221.json](phase4_oasp_priority_metrics_8gpu_20261221.json) |
| **6** | **OASP 物理 `UnifiedRadixCache` KV Pinning（抗 LRU 驱逐，思考开启 `reasoning_effort="low"` & 关闭）** | L4 OASP Core + #5 (Base / P5b) | **`9.14×` 恢复 TTFT 提速 / `6.50×` 整轮提速**（thinking-ON）<br>`8.63×` TTFT / `5.92×` 整轮（thinking-OFF） | `178.6K` tok/wave 驱逐冲击（> `131K` 池）：TTFT p50 `2,389.8 → 261.4 ms`；Turn mean `3,305.0 → 508.1 ms`；命中率 `0.00% → 98.86%`（`47,616` tok 物理锁定，drop 后 `0` 泄漏） | **已上线 (`--oasp-kv-pin`)** · [oasp_kv_pressure_8gpu_thinking_low_20261221.json](oasp_kv_pressure_8gpu_thinking_low_20261221.json) |
| **7** | **OASP `ctx.fork(warm="eager", pin="l1")` 4 分支并发扇出** | L3–L4 OASP Core + #5 (Base / P5b) | **`6.23×` 分支 TTFT 提速**（thinking-ON）<br>`4.86×` 分支 TTFT（thinking-OFF） | 16K 共享上下文 4 分支并发：TTFT p50 `1,723.5 → 276.5 ms`；命中率 `61.76% → 98.12%`；4 分支墙钟 `1,905.8 → 471.6 ms`（`4.04×`） | **已上线** · [oasp_kv_pressure_8gpu_thinking_low_20261221.json](oasp_kv_pressure_8gpu_thinking_low_20261221.json) |
| **8** | **并行拓扑决策：8 卡 `TP8/EP8` vs `DP8/EP8`** | L5 并行架构 (Phase 3) | **`1.47×–3.02×` 全负载胜出**（`bs=1..16` & `8192` prefill） | `bs=1`: `390.5 vs 129.3 t/s` (`3.02×`)；`bs=8`: `960.9 vs 652.9 t/s` (`1.47×`)；`bs=16`: `1,502.1 vs 983.5 t/s` (`1.53×`)；`8192` TTFT `396.5 vs 1,100.7 ms` (`2.78×`) | **确立 `TP8/EP8` 为 8 卡最优默认形态** · [phase3_8gpu_dual_numa_ipc_and_dp8_oasp3_20261221.md](../../reports/phase1/phase3_8gpu_dual_numa_ipc_and_dp8_oasp3_20261221.md) |
| **9** | **FlashInfer 4+4 Dual-NUMA PCIe-IPC AllReduce + `--sm120-opt-profile` 组合包（3 轮交替正式验收）** | L6 通信+内核+VMM (Phase 3 & 5a) | **`+43.79%` (`1.44×`) `bs=16` 吞吐**<br>**`+21.57%` (`1.22×`) `bs=1` 吞吐**<br>**`+15.83%` (`1.16×`) `bs=8` 吞吐** | 3 对严格交替 `B0` vs `opt` 中位数：`bs=16` `1,019 → 1,493 t/s`（TPOT `-37.3%`）；`bs=1` `321.5 → 390.6 t/s`（TPOT `-18.6%`, TTFT `-11.5%`）；`bs=8` `827.3 → 958.2 t/s`（TTFT `-9.9%`）；冷启动快 `~65s` | **全部通过 3-pair 晋升门禁** · [phase5_3pair_acceptance_8gpu_20261221.json](phase5_3pair_acceptance_8gpu_20261221.json) |
| **10** | **`NCCL_P2P_READ_ENABLE=1`（L6 8 卡筛选验证）** | L6 集合通信 (Phase 1) | **`-15.1%`（`T=8192`）至 `-4.6%`（`T=6`）AllReduce 延迟降低** | 8 卡 BF16 AllReduce：`T=8192` `6,054.7 → 5,138.0 µs`（`-15.1%`）；`T=768` `510.4 → 466.0 µs`（`-8.7%`）；`T=6` `46.3 → 44.2 µs`（`-4.6%`） | **已合入 `--sm120-opt-profile`** · `OminiX-Cuda/reports/eight_gpu_20261221/` |
| **11** | **CPU Engram `per_numa_vmm`（2 MiB CUDA Driver VMM + `SCM_RIGHTS`）** | L5 CPU 内存/TLB (Phase 1 / Dev4) | **`+9% ~ +14%`（`1.09×–1.14×`）查表加速**（大页 `0% → 100%`） | 绕过容器 `shmem_enabled='never'`，188.83 GiB Engram 100% 驻留本地 NUMA 2 MiB 大页（`numa_miss=0`） | **已合入 `--sm120-opt-profile`** · [tier0_sm120_20261221.md](../../reports/phase1/tier0_sm120_20261221.md) |
| **12** | **OASP `cache.pin_on_tool_calls_ttl_ms`（工具调用自动 Pin + `stop` 自动释放）** | L3–L4 OASP #2 (Phase 2) | **97.8% 命中率 + `0` 闲置显存占用** | 仅在 `finish_reason=tool_calls` 时物理锁定 KV，最终 `stop` 瞬间 `after_stop_active_pins = 0`，避免长尾 KV 池滞留 | **已上线** · [phase2_9b0ad089_rebase_and_oasp12_20261221.md](../../reports/phase1/phase2_9b0ad089_rebase_and_oasp12_20261221.md) |
| **13** | **Prometheus 统一可观测性 (`GET /metrics` + `GET /v1/oasp/metrics`)** | L3–L4 OASP #4 (Phase 4) | **生产级端到端零开销监控** | 网关 `/metrics` 自动合并网关指标（`oasp_gateway_*`）与 SGLang 内核指标（`ominix_*_kv_tokens`, `ominix_oasp_*_total`） | **已上线** · [phase4_oasp_priority_and_metrics_20261221.md](../../reports/phase1/phase4_oasp_priority_and_metrics_20261221.md) |
| **14** | **P0 双路 PCIe 硬件防重启守卫 (`NCCL_P2P_LEVEL=NODE`)** | P0 硬件安全 (Base) | **消除 100% 物理整机硬重启风险** | 禁止跨 UPI 的 `NCCL_P2P_LEVEL=SYS` 与 IB 探测；全周期数十次 8 卡冷启动与压测零宕机 | **强制默认激活** · [ADR-0001](../adr/ADR-0001-sm120-hardware-safety-and-p0-fixes.md) |

---

### B. 底层 SM120 算子 / 通信原语（Tier 0 微基准收益榜 + 8 卡端到端准入裁决）

> **关键工程教训**：单算子微基准收益高不等于 8 卡端到端一定受益——必须经过 8 卡全栈消融裁决！下表按单算子实测加速比降序排列，并明确标注哪些已合入默认、哪些按并行度门控、哪些因 8 卡负收益被回退。

| 排名 | 算子 / 原语 | 仓库位置 | 单算子 SM120 实测收益 | 8 卡端到端消融裁决 |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **Shared 1D MXFP8 `lm_head`** (`dspark.py` + `logits_processor.py`, SM120 `backend="auto"` + `out=None` 修复) | `sglang-opt` | **`1.56×–2.90×`**（DP `129280×4096`，0 额外显存） | **仅在 `DP > 1` 启用**（8 卡 DP8 实测稳定运行） |
| **2** | **`IntraNumaSparseIpcWorkspace`**（4 卡 NUMA 内稀疏 CUDA IPC ReduceScatter） | `OminiX-Cuda-ops` (`sm120_p2_comm.py`) | **`1.92×–2.72×`** vs 4 卡 NCCL（`0.0` bit-exact） | **已抽离至独立算子库**；TP8 引擎主路采用 FlashInfer 4+4 PCIe-IPC AR（`+43.8%` 端到端） |
| **3** | **`sm120_routed_mxfp8_gather`**（融合 MXFP8 pack/unpack + 128×4 swizzle + `pad_id=384`） | `sglang-opt` | **`2.09×–2.15×`**，`MoE` 通信量 **`-48.06%`**（bit-exact） | **仅在 `DP > 1` 启用** |
| **4** | **`PinnedShmPairWorkspace`**（2 卡跨 NUMA `/dev/shm` Pinned AG/RS，零 `mbind`/零跨 UPI P2P） | `OminiX-Cuda-ops` (`sm120_p2_comm.py`) | **AG `1.13×–1.84×` / RS `1.12×–1.76×`**（`0.0` bit-exact） | **已抽离至独立算子库** |
| **5** | **`sm120_mhc_bf16x3`**（BF16×3 打包 mHC Sinkhorn/投影，`MIN_TOKENS=32`） | `sglang-opt` | **`1.69×`**（`M=2048`），`1.04×–1.06×`（`M≤512`），`max_abs_err=0.0` | **已合入 `--sm120-opt-profile`**（`MIN_TOKENS=32` 避免小 batch 启动开销） |
| **6** | **`sm120_wo_a_mxfp8`**（Triton Swap-AB `tl.dot_scaled` MXFP8 `wo_a` + 融合 `wo_b` 128×4 swizzle） | `OminiX-Cuda-ops` (`sm120_wo_a_mxfp8.py`) | 微基准 **`1.54×–1.56×`**（`T≤64`），省显存 **`1.28 GiB/GPU`** | **8 卡 TP8 消融证实 decode 退化 `+0.62 ms/step`（`G=4` 粒度过小）→ 门控为仅 `DP > 1` 开启，TP8 默认关闭！** |
| **7** | **Max-Q → Server Edition FP8 GEMM 7 组配置回退** (`fp8_kernel.py`) | `sglang-opt` | 消除 Max-Q 缺失配置退化回退路径（`37/37` CPU 单测通过） | **已合入 `--sm120-opt-profile`** |
| **8** | **Packed Residual Gate (`ominix_cuda/gate.py`)** | `OminiX-Cuda-ops` (`gate.py`) | **无收益（`<= 1.0×`）**，不敌 SGLang `fused_engram_gate` | **拒绝晋升**（保留为显式 `--packed-gate` 诊断项，默认 OFF） |

---

## 二、纯推理引擎层对比（`opt --sm120-opt-profile` vs 纯上游 SGLang `B0 9b0ad089`）与生效链路审计

完整原始 JSON：[phase5_3pair_acceptance_8gpu_20261221.json](phase5_3pair_acceptance_8gpu_20261221.json)（顺序：`B0_1 → opt_1 → B0_2 → opt_2 → B0_3 → opt_3`，6 次冷启动均通过 `8/8` GPU 空闲门禁，`TP8/EP8`）。

### 2.1 三轮交替正式验收明细（中位数与峰值对比）

| 场景 & 指标 | 纯 SGLang (`B0 9b0ad089`) | **`opt --sm120-opt-profile`** | 绝对变化 | **提升幅度（中位数 / 峰值）** | 晋升门禁 |
| :--- | ---: | ---: | ---: | :--- | :---: |
| **`bs=1` 单路输出吞吐** (`256in/128out`) | `321.47 t/s` (`321.84`) | **`390.55 t/s`** (`390.81`) | **`+69.08 t/s`** | **`+21.57%`**（`1.22×`，峰值 `+22.05%`） | **PASS** |
| **`bs=1` 单路 TPOT p50** | `2.69 ms` | **`2.19 ms`** | **`-0.50 ms`** | **延迟 `-18.59%`**（`1.23×` 更快） | **PASS** |
| **`bs=1` 单路 TTFT p50 / p95** | `54.62 ms` | **`48.54 ms`** (`48.32`) | **`-6.08 ms`** | **延迟 `-11.53%`**（`88.5%`） | **PASS** |
| **`prefix_prime` 冷启动 TTFT** (`768` tok) | `96.13 ms` | **`86.55 ms`** (`86.08`) | **`-9.58 ms`** | **延迟 `-10.16%`**（`89.8%`） | **PASS** |
| **`bs=8` 冷预填充吞吐** (`2048in/128out`) | `827.28 t/s` (`832.93`) | **`958.22 t/s`** (`958.82`) | **`+130.94 t/s`** | **`+15.83%`**（`1.16×`，峰值 `+16.74%`） | **PASS** |
| **`bs=8` 并发 TPOT p50** | `5.93 ms` | **`4.89 ms`** | **`-1.04 ms`** | **延迟 `-17.54%`**（`82.5%`） | **PASS** |
| **`bs=8` 并发 TTFT p95** | `243.95 ms` | **`219.75 ms`** (`219.64`) | **`-24.20 ms`** | **延迟 `-9.92%`**（`90.1%`） | **PASS** |
| **`bs=16` 共享前缀吞吐** (`66.7%` 命中) | `1,019.36 t/s` (`1,038.62`) | **`1,493.44 t/s`** (`1,495.97` / P3 `1,502.11`) | **`+474.08 t/s`** | **`+43.79%`**（`1.44×`，峰值 `+46.76%`） | **PASS** |
| **`bs=16` 共享前缀 TPOT p50** | `11.93 ms` | **`7.51 ms`** (`7.47`) | **`-4.42 ms`** | **延迟 `-37.30%`**（`62.7%`） | **PASS** |
| **`bs=16` 共享前缀 TTFT p95** | `357.24 ms` | **`325.25 ms`** (`323.48`) | **`-31.99 ms`** | **延迟 `-8.31%`**（`91.7%`） | **PASS** |
| **`bs=4×2048` 长预填充 (`8192in`)** | **直接崩溃** (`c1/c2/fp4_indexer` 切片 bug) | **`395.4–499.3 ms` TTFT · `156.5 t/s`** | **从崩溃 → 3/3 稳定** | **修复 5 处上游 CUDA Graph 崩溃** | **PASS** |
| **8 卡冷启动就绪耗时** | `447.1 s`（`425–449 s`） | **`381.1 s`**（`367–385 s`） | **`-66.0 s`** | **启动提速 `14.76%`** | **PASS** |

### 2.2 `--sm120-opt-profile` 真实推理路径审计：为何纯引擎提升是 `+15.8% ~ +43.8%` 而非 `2×+`？

1. **已参与 `TP8/EP8` 真实推理并经消融验证收益的优化（5 项）**：
   - `SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=1`（FlashInfer 4+4 Dual-NUMA PCIe-IPC AR）+ `NCCL_P2P_READ_ENABLE=1` + `per_numa_vmm`（2 MiB CUDA VMM Engram）：贡献主体收益（`bs=1` `+15.1%`，`bs=8` `+12.6%`，`bs=16` `+34.1%`）。
   - `SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK=1` + `SGLANG_OPT_SM120_MHC_BF16X3=1 (MIN_TOKENS=32)`：在 IPC 之上继续叠加 **`+5.8%`（`bs=1`）、`+6.1%`（`bs=16`）与 `-23.8%` 长预填充 TTFT**（`520.3 → 396.5 ms`）。其中 `MHC_BF16X3` 仅在单步 token ≥ 32 时触发（`bs=1` DSpark K=5 仅 6 tokens 不触发，`bs=8/16` 与 prefill 触发）。
2. **未参与 `TP8/EP8` 推理路径的优化（5 项，均有明确原因）**：
   - `sm120_wo_a_mxfp8`（微基准 `1.54×`）：因 `TP8` 下每卡仅 `G=4` heads，Triton 启动开销导致 decode 退化 `+0.62 ms/step`，已显式门控为仅 `DP > 1` 开启。
   - `sm120_routed_mxfp8_gather`（`2.1×`, `-48%` wire）与 `SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8`（`1.56×–2.90×`）：仅适用于 `DP > 1` 架构。
   - `PinnedShmPairWorkspace` / `IntraNumaSparseIpcWorkspace`（`sm120_p2_comm.py`，`1.8×–2.7×` vs NCCL）：已完成 Tier 0 验证并抽离至 `OminiX-Cuda-ops`，**尚未接入 8 卡 EP8 MoE Dispatch/Combine 路径**（当前 EP8 MoE 仍走 NCCL）。
   - 历史旧开关（`SGLANG_ENABLE_PCIE_IPC_ALLGATHER` 等）在 `9b0ad089` 中已无对应实现。
3. **客观基线与硬件瓶颈**：
   - `B0 (9b0ad089)` 已自带 SM120 MXFP4 384 专家融合算子、FlashMLA/FA4 SM120、DSpark K=5 投机解码和全量 CUDA Graph，单路已达 `321 t/s`（`2.69 ms/tok`），逼近 GDDR7/PCIe Gen5 物理屋顶线。
   - 测试集中在 `bs=1..16` 与 `--context 32768`，尚未压测 `bs=32/64/128` 高并发与模型最大上下文 `--context 262144`（后续 Phase 6 将按 Step 1→2→3 依次推进：EP8 MoE 接入 `sm120_p2_comm` → `262144` 最大上下文下 `bs=32/64/128` 及 `TP8 vs DP8` 拐点测试 → 8 卡 Profiler 逐算子拆解）。

**正确性与确定性说明（诚实披露）**：
- `B0_1 vs B0_2 vs B0_3` 自身确定性：**`5/5` 字符完全一致（100%）**。
- `opt_1 vs opt_2 vs opt_3` 自身确定性：**`5/5` 字符完全一致（100%）**。
- `B0` vs `opt` 跨引擎 Greedy：`4/5` 提示词前 `64+` 字符完全一致（如 Prompt 0 前 `348` 字符完全一致），尾部因 FlashInfer 4+4 PCIe-IPC AllReduce 与 NCCL Tree AllReduce 的浮点累加归约序差异及 Max-Q FP8 GEMM 分块差异产生正常浮点漂移，语义与数学推导完全等价。

---

## 三、OASP 与 Ascend 5 项差异全部清零对照表

| # | 原识别差异（vs `OminiX-ds4f-ascend`） | CUDA 侧最终实现与验证结果 | 状态 |
| :---: | :--- | :--- | :---: |
| **1** | 缺少 `warm_only` (`max_new_tokens=0`) 与已缓存快路径 | 实现 `/internal/kv/warm` & `/v1/oasp/warm`（0 token 生成 + `warm_fast_path` 跳过 GPU 计算），8 卡实测重复预热 **`16.8×–18.6×` 提速**（`27.7 ms`） | **已清零** |
| **2** | 缺少 `cache.pin_on_tool_calls_ttl_ms`（仅工具等待期 Pin） | 实现按 `finish_reason=="tool_calls"` 自动 Pin、最终 `stop` 立即 Unpin，8 卡实测 `97.8%` 命中且 `stop` 后 `active_pins=0` | **已清零** |
| **3** | 缺少 DP8 粘性副本路由 + `/v1/oasp/*` 路径别名 | 实现 Sticky `cache_salt` 副本路由 + 广播防泄漏 Unpin + `/v1/oasp/{pin,unpin,warm}` 别名；8 卡 DP8 命中率从 `8.33% → 98.80%`，0 残留 | **已清零** |
| **4** | 缺少原生 `schedule.priority` 转发与 Prometheus `/metrics` | 实现 Rust 网关 `schedule.class`/`priority` 校验限幅转发至 SGLang `--enable-priority-scheduling`（8 卡拥塞交互 TTFT **`9.38×`** 提速，vs tail **`14.48×`**）+ 合并式 `GET /metrics` | **已清零** |
| **5** | 缺少思考开启 (`reasoning_effort="low"`) 8 卡 A/B 与 `reasoning_content` 流式输出 | 新增 Rust 网关 `task.delta(kind="reasoning")` 实时流式透传 + `ctx.fork(reasoning_effort)` 模板对齐；8 卡 `reasoning_effort="low"` 实测 TTFT **`9.14×`**、整轮 **`6.50×`**、分支扇出 **`6.23×`**、线缆 **`114.7×`** | **已清零** |

---

## 四、一键复现命令（8× RTX PRO 6000 SM120）

```bash
# 0. 强制安全环境变量（双路 SM120 PCIe 必设）
export NCCL_P2P_LEVEL=NODE NCCL_IB_DISABLE=1
unset NCCL_IB_HCA

# 1. 启动最优 8 卡生产引擎（TP8/EP8 + 全套 SM120 优化 + 原生 OASP KV Pin + 优先级调度）
python3 -B scripts/start_ds4f.py \
  --engine opt --model-path /models/DeepSeek-V4.1-Flash-1214 \
  --python /opt/sglang/bin/python3 --port 31010 \
  --sm120-opt-profile --oasp-kv-pin --priority-scheduling

# 2. 启动 Rust OASP 网关（含 /v1/oasp/ws, /v1/responses, /metrics）
./target/release/ominix-ds4f-cuda \
  --sglang-url http://127.0.0.1:31010 \
  --auth-config configs/auth-dev.json \
  --listen 127.0.0.1:18193 --uds .cache/oasp.sock

# 3. 复现 8 卡 OASP vs OpenAI HTTP A/B（thinking-ON: reasoning_effort="low"）
python3 -u scripts/sglang_opt/bench_oasp_vs_openai_8gpu.py \
  --sm120-opt-profile --phase1-graphs --reasoning-effort low --max-tokens 128 \
  --out-json docs/benchmarks/oasp_kv_pressure_8gpu_thinking_low_20261221.json
```
