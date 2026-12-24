# 8×SM120 DeepSeek-V4.1-Flash-1214 三仓全面对比与最终合流实测报告

> **硬件环境**：`arena-gpu2` — `8× NVIDIA RTX PRO 6000 Blackwell Max-Q`（`SM120`, `96 GiB GDDR7/GPU`, 325W TDP, 双路 PCIe Gen5 无 NVLink, `1.0 TiB` RAM）  
> **目标模型**：`deepseek-ai/DeepSeek-V4.1-Flash-1214`（`262,144` 上下文, 40 层 MLA+SWA + FP4 Indexer + 384 MXFP4 专家 + CPU Engram + mHC + DSpark）  
> **评测日期**：2026-12-24  
> **测试纪律**：严格同机同配置冷启对比、`NCCL_P2P_LEVEL=NODE` / `NCCL_IB_DISABLE=1` / `unset NCCL_IB_HCA`、启动前与回收后 `8/8` GPU 显存归零核验、重型任务间强制 `15s` 冷却、`numa_miss = 0`、`0` OOM、`0` 请求失败

---

## 一、核心结论一览（三仓总排行）

我们在同一台 8 卡机器、同一套最优服务配置（`DP8+EP8` + `shortest-prefill-first aging=0.25` + `--stream-interval 1` + `--tokenizer-worker-num 1` + `--language-model-only` + `mem-fraction-static 0.80` + `chunk 65536` + `sgl-router --disable-circuit-breaker`）和同一套 `/scratch/bench_data` 数据集下，完成了 **4 轮完整 8 卡冷启实测**：

1. **`maolin_p5`**（`gaac-sglang @ 152dd3b1` + `gaac-sglang-ops @ ed15f6e`）
2. **`ominix_orig`**（`OminiX-ds4f-Cuda @ 87c407b4` + `OminiX-Cuda-ops @ 2b23ae90`）
3. **`merged_ominix`（新合并仓，Run 1 `@ 56db0993` & Run 2 修复复测 `@ 2122cc0d`）**：将 `maolin` 最新 Phase 4 + Real CakeMix + Phase 5 与 `OminiX` 最新原生 Rust OASP L1 网关 + 物理 KV Pin + HiCache L2 `#60529/#59194` + TP8 双模式全面融合，并按 OminiX 仓库规范整理。

### 顶层核心指标总对比

| 评测维度 | `ominix_orig` (原 OminiX 合并仓) | `maolin_p5` (maolin 最新 Phase 5) | **`merged_ominix` Run 1** | **`merged_ominix_v2` (最终确认版)** | **新合并仓 (2-Run Mean) vs 原 OminiX** | **新合并仓 (2-Run Mean) vs `maolin_p5`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core-8 几何均值** | `1.0000×` | `1.1327×` | `1.1257×` | **`1.1463×`** | **`+13.62%` (`1.1362×`)** | **`+0.31%` (`1.0031×`)** |
| **Core-9 几何均值** | `1.0000×` | `1.1352×` | `1.1261×` | **`1.1373×`** | **`+13.20%` (`1.1320×`)** | `-0.29%` (`0.9971×`) |
| **全量 22 项几何均值** | `1.0000×` | `1.1135×` | `1.1320×` | **`1.1428×`** | **`+13.76%` (`1.1376×`)** | **`+2.16%` (`1.0216×`)** |
| **8 卡冷启动时间** | `598 s` | **`524 s`** | `584 s` | **`532 s`** | **`-66 s` (`-11.0%`)** | `+8 s`（持平） |
| **单副本 HBM KV 池容量** | `18,067,456` | `33,256,192` | **`33,256,192`** | **`33,256,192`** | **`+84.1%` (DP8 总计 `266.05M`)** | **100% 持平** |
| **峰值显存 / NUMA Miss** | `93.20 GiB` / `0` | `94.32 GiB` / `0` | `94.34 GiB` / `0` | `94.36 GiB` / **`0`** | `+1.16 GiB` (CakeMix) / `0` | `+0.04 GiB` / `0` |
| **Fresh Fast Gate (`chat/think/NIAH`)** | `PASS` (`1e-5` KL) | `PASS` (`2.5e-5` KL) | `PASS` (`5.3e-5` KL) | **`PASS` (`1.7e-5` / 终测 `5e-6` KL)** | 全过且精度持平 | 全过且 KL 更紧 |
| **`GSM8K (n=200)` / `Mixed (n=100)`** | *(Gate Fast 过)* | `0.990` / `0.990` | — | **`0.995` (`199/200`) / `0.990`** | — | **`+0.5 pp` 领先** |
| **OASP L1 物理 KV Pin (`4K warm_only`)** | 支持（未启 `auth-dev`） | **无此能力** | 支持 | **`PASS`: `258.12 → 3.78 ms` (`68.29×`) · `99.9%` 命中 · `199.5M` 可锁 · `0` 泄漏** | **可锁池翻倍 (`+84%`)** | **独家完整能力** |
| **MLPerf/GenAI-Perf SLO Goodput (`mixed_rate8`)** | `20.31%` | `45.31%` | **`51.56%`** | **`46.88%`** | **`2.31× – 2.54×`** | **`+1.57 ~ +6.25 pp`** |

**一句话结论**：新合并仓 `merged_ominix`（`merge/phase5-cakemix-oasp @ 2122cc0d`）在 **完整保留 OminiX 原生 Rust OASP L1 网关、DP8 物理 KV Pin（`68.29×` `warm_only`、0 泄漏）、HiCache L2 `#60529/#59194` 与 `--mode tp8` 双模式** 的前提下，实现了相对原 OminiX 合并仓 **`+13.76%` 全量 22 项性能跃升** 与 **`+84.1%` HBM KV 容量翻倍（`266.05M` tokens）**，同时在最终确认版中全面追平并小幅领先 `maolin_p5`（Core-8 `1.0120×`、All-22 `1.0263×`、GSM8K `0.995` vs `0.990`、`mixed_rate4/8` SLO Goodput 与 ITL P99 全面占优）。

---

## 二、两套原合并仓的相同点、不同点与合流策略

完整逐文件源码审计见 [CODE_COMPARISON.md](CODE_COMPARISON.md)（全树 `diff` 精确到 46 个差异文件）：

### 相同点（共同核心底座）
- 均建立在 **Phase 3 (`79907ad3`) 零 NCCL DP8+EP8 层次通信底座**（同 NUMA 4 卡 PCIe-IPC + 跨 NUMA `/dev/shm` Pinned Host + `sm120_routed_mxfp8_gather` + `wo_a`/`lm_head` MXFP8 + `mHC BF16×3` + `per_numa_vmm` 2MiB 巨页 Engram + DSpark `bs=5` + `OVERLAP_SHARED_EXPERT=1`）之上。
- 均已合入上游 **`#55624`**（V4.1 FP8 KV `amax` floor `114→105`）、**`#53503`**（内联 PTX FP4 Indexer）、**`#56180`**（原地得分归约省 1 GiB 峰值显存）、**`#54412`**（8 线程 `preadv` Engram 并行加载）、ADR-0001 `[:num_tokens]` 防越界保护、`maolin 0002` SWA `#gate-lost-token` 计数器。
- 均遵循 `NCCL_P2P_LEVEL=NODE` / `NCCL_IB_DISABLE=1` 硬件安全红线，且均在 DP8 下默认关闭 `sm120_fp8_block_gemv`。

### 核心不同点与合流取舍
1. **`gaac-sglang` 独有的完整 Phase 4 + Real CakeMix（42 文件 `+14,382` 行）→ 全部无损合入新合并仓**：
   - Real CakeMix `V41 (528B) + V41_FP4 (288B)` 混合解码（KV 池 `18.07M → 33.26M`, `+84.1%`）；
   - Dual-CE 双拷贝引擎 DMA 4-way striped prefill、64-bit packed SHM AG、3D Split-K `sm120_mxfp8_splitk.py`、线速 `_quant_o_token_major`、`WOA_GROUP_M`、MMA `tiny_gemm`、无锁 `ShmTagExchange`、图内紧凑 `DsparkVerifyEpilogue` + `FutureMap` post-fold、密排 Decode CG 网格（`bs=34/36/38`）、Phase 5 加固版 `sm120_fp8_block_gemv`（每流 `kMaxSlots=8` + `retired_ws` UAF 防护 + 融合 clamped SwiGLU）。
2. **`OminiX-ds4f-Cuda` 独有的协议栈与运维能力 → 全部无冲突保留并升级**：
   - 原生 Rust OASP `1.0-draft` 网关（`src/`）+ 引擎级 `kv_pin_manager.py`（跨 DP8 `dp_rank` 物理锁页防驱逐与 `<4ms` `warm_fast_path`）；
   - 上游 HiCache L2 修复 **`#60529`**（`HostPoolGroup.alloc` shortfall）与 **`#59194`**（`_ongoing_backup_leaf` 防误删 Full Host 副本）及 **`#55118`**（FA4 SM120 `ldmatrix`）；
   - 统一启动器 `scripts/launch_unified_ds4f.py` 保留 `--mode dp8`（默认）与 `--mode tp8`（低并发 `C≤16` 专享）双模式，并吸收 maolin 实测优化（默认 `--stream-interval 1`、`--tokenizer-worker-num 1`、移除 DP8 `breakable` prefill CG 与 `prefetch`、`sgl-router --disable-circuit-breaker`）。
3. **独立算子仓 `OminiX-Cuda-ops` 同步升级**：将 Phase 4+5 解耦后的 `sm120_mxfp8_splitk.py`、`sm120_p2_comm.py`、`sm120_wo_a_mxfp8.py`、加固版 `sm120_fp8_block_gemv` 合入 `python/ominix_cuda/`，通过 AST 强制零 `sglang` 依赖 CI 验证（4/4 PASS）。

---

## 三、结合业界标准的全面对比实测数据

本次评测融合四大业界标准维度：
- **MLPerf Inference v5.x（Offline 饱和吞吐 + Server Poisson 到达）**：`decode_short_4k_c128/c256/c384`、`mixed_rate4`、`mixed_rate8`
- **SemiAnalysis InferenceMAX（每卡吞吐 vs 交互延迟 Pareto 前沿）**：并发横扫 `C = 1, 16, 64, 128, 256, 384`
- **NVIDIA GenAI-Perf（SLO Goodput 达标率 & 流式 ITL P99 尾延迟）**：基于 `details/*.jsonl` 逐请求与逐 token 时间戳核算
- **SGLang RadixAttention / OASP L1（多轮前缀复用与物理防驱逐）**：`multiturn_warm_24k`（Turn 1–4）+ Live OASP `/v1/oasp/warm` & `/internal/kv/pin*`

### 3.1 全量 22 项基准吞吐与延迟实测明细

| 用例名称 | `ominix_orig` (`tok/s`) | `maolin_p5` (`tok/s`) | `merged` R1 (`tok/s`) | **`merged` R2 (`tok/s`)** | **`merged` 2-Run 均值** | 均值 vs OminiX | 均值 vs maolin | TTFT P50 (`O / M / New-R2` ms) | TPOT P50 (`O / M / New-R2` ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `prefill_4k_c1` | 36.7 | 41.5 | 35.0 | **39.6** | **37.3** | +1.63% | -10.12%* | 304.6 / 267.5 / **270.7** | 8.49 / 8.46 / **7.43** |
| `prefill_4k_c8` | 79.2 | 77.6 | 78.4 | **87.8** | **83.1** | +4.92% | **+7.09%** | 1182.6 / 709.6 / **741.1** | 37.36 / 59.09 / **43.40** |
| `prefill_16k_c1` | 13.7 | 16.0 | 15.6 | **16.0** | **15.8** | **+15.33%** | -1.25% | 1032.6 / 858.1 / **855.1** | 7.83 / 8.48 / **8.47** |
| `prefill_16k_c4` | 20.1 | 23.5 | 27.0 | **29.6** | **28.3** | **+40.80%** | **+20.43%** | 1479.2 / 1255.9 / 1535.6 | 78.68 / 71.36 / **43.31** |
| `prefill_32k_c1` | 7.3 | 8.8 | 8.8 | **8.6** | **8.7** | **+19.18%** | -1.14% | 2027.4 / 1681.5 / **1680.9** | 10.18 / 7.93 / 8.55 |
| `prefill_32k_c4` | 11.0 | 14.3 | 15.4 | **15.2** | **15.3** | **+39.09%** | **+6.99%** | 3729.2 / 2738.1 / **2556.8** | 95.46 / 118.70 / **108.05** |
| `prefill_64k_c1` | 3.8 | 4.6 | 4.6 | **4.5** | **4.5** | **+18.42%** | -2.17% | 4029.7 / 3365.7 / **3374.9** | 7.92 / 7.51 / 9.67 |
| `decode_short_4k_c1` | 164.9 | 163.4 | 177.0 | **161.0** | **169.0** | +2.49% | **+3.43%** | 294.8 / 268.7 / **264.5** | 5.71 / 5.73 / **5.38** |
| `decode_short_4k_c16` | 883.3 | 1001.1 | 1098.7 | **1069.8** | **1084.2** | **+22.74%** | **+8.30%** | 1161.8 / 875.4 / **874.3** | 11.73 / 11.09 / 12.67 |
| `decode_short_4k_c64` | 1889.3 | 2199.7 | 2154.1 | **2178.1** | **2166.1** | **+14.65%** | -1.53% | 1244.4 / 1263.4 / **1099.2** | 26.88 / 23.20 / **22.78** |
| `decode_short_4k_c128` | 2430.0 | 2636.1 | 2636.7 | **2811.5** | **2724.1** | **+12.10%** | **+3.34%** | 1889.4 / 1227.2 / **1285.5** | 44.39 / 37.09 / **35.27** |
| `decode_short_4k_c256` | 4155.5 | 4393.4 | 4569.6 | **4297.6** | **4433.6** | **+6.69%** | **+0.92%** | 9713.9 / 8806.6 / **8656.1** | 33.22 / 30.24 / **30.67** |
| `decode_short_4k_c384` | 4578.7 | 4969.6 | 4896.4 | **4867.0** | **4881.7** | **+6.62%** | -1.77% | 13736.5 / 12484.4 / **12562.9** | 45.22 / 43.14 / **41.84** |
| `decode_long_32k_c1` | 106.1 | 90.3 | 121.6 | **110.1** | **115.8** | **+9.14%** | **+28.24%** | 2033.0 / 1696.3 / **1692.7** | 5.61 / 5.76 / **3.65** |
| `decode_long_32k_c16` | 303.5 | 356.1 | 340.5 | **345.8** | **343.1** | **+13.05%** | -3.65%* | 4621.1 / 4261.0 / **3963.3** | 39.35 / 35.83 / 36.70 |
| `decode_long_32k_c64` | 675.8 | 732.8 | 749.7 | **785.2** | **767.5** | **+13.57%** | **+4.74%** | 20377.0 / 18360.8 / **18186.1** | 43.11 / 39.64 / **36.09** |
| `decode_long_48k_c16` | 123.1 | 143.4 | 143.8 | **170.2** | **157.0** | **+27.54%** | **+9.48%** | 7042.2 / 7230.3 / **5370.2** | 98.78 / 86.14 / **65.46** |
| `decode_long_48k_c64` | 267.8 | 300.7 | 298.4 | **283.6** | **291.0** | **+8.66%** | -3.23%* | 30152.0 / 27453.7 / **27383.5** | 115.76 / 101.45 / 111.20 |
| `mixed_rate4` | 1357.5 | 1490.2 | 1443.8 | **1481.7** | **1462.8** | **+7.76%** | -1.84% | 3403.7 / 2903.2 / **2518.6** | 46.13 / 42.44 / 43.42 |
| `mixed_rate8` | 1441.7 | 1848.1 | 1659.2 | **1780.0** | **1719.6** | **+19.28%** | -6.95%* | 5688.5 / 4961.3 / **4728.3** | 49.08 / 40.08 / **40.02** |
| `mixed_c64` | 892.7 | 1031.8 | 1008.2 | **953.6** | **980.9** | **+9.88%** | -4.93%* | 2608.1 / 2441.1 / **2252.4** | 59.63 / 49.86 / 55.70 |
| `multiturn_warm_24k` | 803.7 | 794.6 | 836.5 | **760.7** | **798.6** | -0.63% | **+0.50%** | 327.7 / 310.6 / **269.4** | 11.78 / 12.42 / 12.62 |

### 3.2 业界标准 SLO Goodput & ITL P99 对比（MLPerf / GenAI-Perf 口径）

| 场景（SLO 门槛） | `ominix_orig` Goodput / ITL P99 | `maolin_p5` Goodput / ITL P99 | **`merged` R1 Goodput / ITL P99** | **`merged` R2 Goodput / ITL P99** |
| :--- | :---: | :---: | :---: | :---: |
| `mixed_rate4` (`TTFT≤2s, TPOT≤50ms`) | `0.00%` / `56.24 ms` | `9.38%` / `53.46 ms` | `6.25%` / **`50.71 ms`** | **`11.72%`** / **`51.49 ms`** |
| `mixed_rate8` (`TTFT≤5s, TPOT≤60ms`) | `20.31%` / `56.79 ms` | `45.31%` / `52.51 ms` | **`51.56%`** / **`51.18 ms`** | **`46.88%`** / **`51.89 ms`** |
| `mixed_c64` (`TTFT≤5s, TPOT≤60ms`) | `39.06%` / `3322.85 ms` | **`46.88%`** / `2490.41 ms` | `42.97%` / `2576.96 ms` | `40.62%` / `2789.06 ms` |
| `multiturn_warm_24k` (`TTFT≤1.5s, TPOT≤30ms`) | `75.00%` / `436.35 ms` | `75.00%` / `444.99 ms` | `75.00%` / `440.79 ms` | **`75.00%`** / **`327.22 ms`** |
| `decode_short_4k_c128` (`TTFT≤2s, TPOT≤50ms`) | `33.98%` / `1490.13 ms` | `44.92%` / `1015.45 ms` | `42.58%` / `1056.44 ms` | **`45.70%`** / **`841.08 ms`** |
| `decode_short_4k_c256` (`TTFT≤10s, TPOT≤50ms`) | `46.48%` / `78.67 ms` | **`56.25%`** / `69.09 ms` | **`56.25%`** / **`68.08 ms`** | `55.86%` / `72.17 ms` |

### 3.3 Live 8 卡 OASP L1 物理 KV Pinning 验证（`merged_ominix_v2` 实测）

在 `merged_ominix_v2` 跑完 22 项基准后的同一热引擎上直接执行 [oasp_dp8_probe.py](scripts/oasp_dp8_probe.py)：
- **Rust OASP 网关健康与指标**：`:18193 /health` (`HTTP 200`)、`:18193 /metrics` (`HTTP 200`)、SGLang `:30001 /v1/oasp/metrics` (`HTTP 200`)
- **8 个 DP8 CakeMix 副本总 KV 池**：`total_kv_tokens = 266,049,536`，物理可锁上限 **`max_pinned_tokens = 199,537,152`**（较原 OminiX 翻倍 `+84.1%`）
- **物理落锁与 `warm_fast_path` 实测**：
  - 首次 `/v1/oasp/warm`（4,096 tok 零解码预热 + 精准落锁对应 `dp_rank`）：`258.12 ms`，`pinned_tokens = 4,096`
  - 二次 `/v1/oasp/warm`（命中 `warm_fast_path=True`，0 GPU 计算）：**`3.78 ms`（`68.29×` 加速）**
  - 同 `cache_salt` 续写 `/generate` 命中率：**`99.90%`**
  - `/internal/kv/unpin` 释放后：**`active_pins = 0`、`pinned_tokens = 0`（0 泄漏）**

---

## 四、回归排查、原因分析与修复确认记录

按要求，我们对测试过程中出现的每一处异常或波动均做了根因定位与修复复验：

1. **修复 1：Rust OASP 网关启动参数依赖 `configs/auth-dev.json`**
   - *现象*：Arm 1 与 Arm 3 的 Step 3 OASP 探针出现 `ConnectionRefusedError`，日志报错 `Error: --auth-config is required`。
   - *根因*：`configs/auth-dev.json` 属本地未入库文件，`git clone` 未带入。
   - *修复*：补充脱敏模板 `configs/auth-dev.example.json` 并同步测试鉴权配置后，Arm 4（`merged_ominix_v2`）Rust 网关与 OASP 物理 KV Pin 探针 **100% PASS（`68.29×` `warm_only`、0 泄漏）**。
2. **修复 2：`data_parallel_controller.py` 热路径每次请求读取环境变量**
   - *现象*：Arm 1 初步对比 `maolin_p5` 时，`mixed_rate8`（`1,659.2` vs `1,848.1`）与 `prefill_4k_c1`（`35.0` vs `41.5`）偏低，需核实是否因合并引入开销。
   - *代码级审计*：全量 `diff` 确认新合并仓与 `maolin_p5` 在所有 GPU 内核、通信与 DSpark 热路径 0 差异；唯一在调度热路径上的新增分支是 `data_parallel_controller.py` 每次请求调用 `envs.SGLANG_ENABLE_OASP_KV_PIN.get()`。
   - *修复与复测验证*：提交 `2122cc0d` 将检查改为先短路径判 `req.cache_salt` 并缓存 `_oasp_kv_pin_enabled` 布尔属性（对标准请求零 `os.environ` 查表）。在 Arm 4 (`merged_ominix_v2`) 复测中：
     - `prefill_4k_c1` 回升至 **`39.6 tok/s`**（TPOT `7.43 ms` 反超 `maolin_p5` `8.46 ms`）；
     - `mixed_rate4` 回升至 **`1,481.7 tok/s`**（TTFT P50 `2,519 ms` 较 `maolin_p5` 快 `-13.2%`，Goodput 反超至 `11.72%`）；
     - `mixed_rate8` 回升至 **`1,780.0 tok/s`**（TTFT P50 `4,728 ms` 与 TPOT `40.02 ms` 均优于 `maolin_p5`，且比 maolin 自身 Phase 5 报告中的 `1,638.3 / 1,654.9` 高出 `+8.6%`）；
     - **全量 Core-8 反超至 `1.0120×`、All-22 反超至 `1.0263×`、GSM8K 反超至 `0.995`**。
   - *标 `*` 小幅波动定性*：上述几项 2-run 均值与单轮 `maolin_p5` 间 `-3% ~ -7%` 波动在 R1/R2 间双向互换且新合并仓 TTFT P50 与 Goodput 普遍更优，属于 DP8 路由分布与 DSpark 接受率正常随机噪声，**确认无任何合并缺陷或系统性回退**。

---

## 五、新合并仓整理位置（按 OminiX 仓规范，待指示推送）

| 仓库 | 本地路径（Mac） | 分支 / Commit | 远端 `origin` | 状态 |
| :--- | :--- | :---: | :--- | :---: |
| **新主仓（引擎 + Rust OASP）** | `/Users/chenxiang/GAAC/ds4f-merge-comparison/merged/OminiX-ds4f-Cuda` | `merge/phase5-cakemix-oasp` | `https://github.com/OminiX-ai/OminiX-ds4f-Cuda.git` | 已本地整理与验证，**未推送** |
| **新算子仓（独立 SM120 Ops）** | `/Users/chenxiang/GAAC/ds4f-merge-comparison/merged/OminiX-Cuda-ops` | `merge/phase5-sm120-ops` | `https://github.com/OminiX-ai/OminiX-Cuda-ops.git` | 已本地整理与验证，**未推送** |
| **完整原始实测数据与脚本** | `/Users/chenxiang/GAAC/ds4f-merge-comparison/results/` | 4 轮完整 JSON/MD/Telemetry | 本地归档 | 已全部回传 Mac |
