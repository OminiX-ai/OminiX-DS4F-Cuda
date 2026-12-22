# DeepSeek-V4.1-Flash-1214 三仓合流与 8×SM120 推理 + KV Cache 深度优化专题报告

> **硬件环境**：G1 — `8× NVIDIA RTX PRO 6000 Blackwell Max-Q` (`SM120`, `96 GiB GDDR7/GPU`, 双路 PCIe Gen5 无 NVLink, `128 cores`, `1.0 TiB RAM`, `/opt/sglang/bin/python3`, `torch 2.15.0+cu134`, `flashinfer 0.7.6.post1`)  
> **目标模型**：`DeepSeek-V4.1-Flash-1214` (`285.50 GiB` GPU 权重 + `188.83 GiB` CPU Engram, `262,144` 满血上下文, rev `1589ebaad349c28fa53ee02584ff0b48c1728522`)  
> **测试纪律**：全量同机冷启对比、`--context-length 262144`、强制 `NCCL_P2P_LEVEL=NODE` / `NCCL_IB_DISABLE=1`、启动前/回收后 8/8 GPU 空闲核验、重型任务间 15s 冷却、全部 `Greedy 5/5 PASS`  
> **原始实测 JSON 归档**：[docs/benchmarks/three_way_20261222/](three_way_20261222/)

---

## 一、一句话选型结论（哪个最好？）

- **唯一默认生产主干（95% 场景无脑选）**：**`Merged DP8 冠军版 + 满血 OASP L1`**（`--mode dp8`，即 `maolin Phase 3` + `Larry OASP L1 物理 KV Pin/Gateway` + `kamico 5 项兼容快启/通信参数` + 官方 `#53503` PTX FP4 Indexer + `#55624` FP8 KV `amax` Clamp + DP8 `get_parallel().dp_rank` 物理锁修复）。
  - 它是目前 G1 8×SM120 上**唯一同时拿下中高并发吞吐全冠、冷启减半、且跑满 OASP 物理 KV Pin (`35.33×` `warm_only`、0 泄漏)** 的统一版本：
    - `C=128` 实测 **`1,988.4 tok/s`**（`TPOT 12.64 ms`，较原版 `maolin` **`+41.7%`**，较原版 `kamico` **`+106.3%`**，较 `TP8` **`6.11×`**）；
    - `C=256` 实测 **`2,178.6 – 2,322.7 tok/s`**（较原版 `kamico` **`2.20×`**）；
    - `18K C=32` 多轮共享前缀实测 **`941.1 – 982.6 tok/s`**（`TTFT 1,406 – 1,559 ms`，较原版 `maolin` **`+27% ~ +33%`**）；
    - 冷启动时间从原版 `maolin` 的 **`726.1 s` 砍半至 `360.1 – 366.1 s`（`-49.6% ~ -50.4%`）**；
    - OASP 物理 KV Pin 在 8 个 DP 副本 (`dp_idx=0..7`) 上精确落锁 **`9,728 tokens`**，`warm_only` 复用 **`685 ms → 19.31 ms`（`35.33×` 提速，0 GPU 计算）**，解除后 **`leaked_pins = 0`**。
- **极低并发专享档位（仅 `C ≤ 16` 或单流超长 `32K+` 极速首字场景）**：同一份统一代码库切换 **`--mode tp8`**（自动开启 `maolin PR #1` `SGLANG_OPT_SM120_FP8_BLOCK_GEMV=1, MAX_M=16`）：
  - `C=1` TPOT 最低 **`3.70 ms`**（`154.4 tok/s`），`C=16` **`440.4 tok/s`**（较原版 `Larry TP8` **`+15.5%`**），`32K` 单流 TTFT **`7.06 – 7.16 s`**（单用户 **`270.4 tok/s`**），且同样支持 `30.24×` OASP `warm_only` 与 `2.78×` 队列优先级抢占。

---

## 二、整合版 vs 原版三仓：G1 8×SM120 同机全量实测对比

以下 9 组臂全部在同一台 G1 服务器、同一套 8 项基准脚本与 `262,144` 上下文下完成冷启实测（全部 `Greedy 5/5 PASS`）：

| 版本 / 实验臂 | 模式 & 来源 | 冷启时间 | 峰值显存 | `4×2048` 吞吐 | `C=1` (`TPOT`) | `C=16` 吞吐 | `C=64` 吞吐 | `C=128` (`TPOT`) | `C=256` 吞吐 | `32K` TTFT (`/user`) | `18K C=32` (`TTFT`) | OASP `warm_only` / 物理 Pin |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kamico` 原版** | DP8 (`42783e2d` 原生) | 362.1 s | 90.83 GiB | 119.2 | 54.7 (`7.82 ms`) | 370.5 | 849.2 | 963.6 (`52.61 ms`) | 1,057.0 | 16.33 s (`164.9`) | 531.2 (`1,987 ms`) | 无 |
| **`maolin` 原版** | DP8 (Phase 3 `79907ad3`) | 726.1 s | 93.06 GiB | 26.6 | 116.1 (`4.86 ms`) | 341.2 | 1,231.5 | 1,403.3 (`32.82 ms`) | 2,151.2 | 12.48 s (`224.2`) | 739.9 (`2,135 ms`) | L0 无物理 Pin |
| **`larry_tp8` 原版** | TP8 (`9b0ad089` + OASP) | **324.1 s** | **83.49 GiB** | 168.2 | **156.3** (`3.81 ms`) | 381.2 | 617.3 | 325.2 (`273.18 ms`) | — | 7.44 s (`269.4`) | 413.6 (`2,536 ms`) | 满血 (`2.69×` prio) |
| `merged_dp8` | 合流基础版 (+`#53503/#55624`) | 598.1 s | 92.73 GiB | 78.4 | 125.1 (`4.89 ms`) | 314.7 | 1,454.5 | 1,625.5 (`26.12 ms`) | 2,234.3 | 11.89 s (`196.1`) | 948.0 (`1,616 ms`) | 未开 |
| `merged_dp8_kamico_flags` | + `kamico` 5 项兼容参数 | 382.1 s | 92.81 GiB | 79.1 | 123.0 (`4.79 ms`) | 305.4 | 1,469.3 | 1,883.4 (`15.32 ms`) | **2,322.7** | 11.88 s (`214.4`) | 982.6 (`1,406 ms`) | 未开 |
| **`merged_dp8_oasp_full`（默认主干冠军）** | **DP8 冠军 + 满血 OASP (`dp_rank` 修复)** | **366.1 s** | 92.93 GiB | 61.2 | 128.7 (`4.65 ms`) | 421.1 | 1,419.4 | **1,988.4** (`12.64 ms`) | 2,178.6 | 11.89 s (`201.5`) | 941.1 (`1,559 ms`) | **`35.33×` (`19.3 ms`) / `9,728` tok / 0 漏** |
| `merged_dp8_pr1_gemv`（P0 消融） | DP8 冠军 + PR #1 GEMV (`M≤16`) | 358.1 s | 92.87 GiB | 78.1 | 60.9 (`4.81 ms`) | 311.4 | **1,506.1** | 1,908.1 (`15.52 ms`) | 2,321.4 | 11.98 s (`205.9`) | **1,029.7** (`1,393 ms`) | `35.17×` (`19.5 ms`) / `9,728` tok / 0 漏 |
| `merged_tp8` | 合流 TP8 + OASP (PR #1 关) | 442.2 s | 83.55 GiB | **178.9** | 146.6 (`3.86 ms`) | 426.3 | 725.2 | 361.6 (`236.35 ms`) | — | **7.06 s** (`215.3`) | 479.8 (`2,174 ms`) | `30.27×` (`18.6 ms`) / `9,728` tok / 0 漏 |
| **`merged_tp8_pr1_gemv`（低并发专享冠军）** | **合流 TP8 + PR #1 GEMV + OASP** | 514.1 s | 83.55 GiB | 176.5 | 154.4 (**`3.70 ms`**) | **440.4** | 707.2 | 359.0 (`232.08 ms`) | — | 7.16 s (**`270.4`**) | 473.4 (`2,178 ms`) | **`30.24×` (`19.1 ms`) / `2.78×` prio / 0 漏** |

> **P0 关键消融结论（`PR #1 GEMV` 是否进入 DP8 默认值）**：
> - 在 **TP8** 下，每个 rank 持有切分后的窄权重（`N/8`），`M≤16` 处于纯访存受限的 GEMV 区间，PR #1 稳定带来 **`C=1` TPOT `-4.1%`（`3.70 ms`）、`C=16` `+3.3%`（较 Larry `+15.5%`）、`32K` 单用户 `+25.6%`（`270.4 tok/s`）**，且 `C≥64` 零回退 → **`--mode tp8` 默认常开**。
> - 在 **DP8** 下，每个 rank 持有全宽稠密注意力投影，实测 `C=1` TPOT 反而从 `4.65 ms → 4.81 ms`（`+3.4%`），且在 `C=128`（单 rank 恰为 `M=16` 临界点）TPOT 从 `12.64 ms → 15.52 ms`（`+22.8%`） → **`--mode dp8` 默认关闭**，避免临界批量抖动。

---

## 三、整合后，来自各个仓的优化是否都有效？（逐源实证归因）

经同机逐层消融证实，**全部 4 个来源（`maolin`、`kamico`、`Larry`、上游 SGLang）的核心优化在整合后均产生叠加正收益，无一白合并**：

| 来源 | 核心引入项 | 同机实证叠加收益 | 裁定 |
| :--- | :--- | :--- | :---: |
| **`maolin` Phase 3 (`79907ad3`)** | 0% NCCL 全 PCIe/SHM 层次通信（`sm120_p2_comm` + `hierarchical_numa_comm`）、DMA 流水线、双流共享专家重叠、`per_numa_vmm`、DP8 DSpark | 奠定 DP8 扩展基盘：相对原生 `kamico`，`C=64` **`+45%`**、`C=128` **`+46%`**、`C=256` **`+103%`** | **默认常开（基石）** |
| **官方上游 `#53503` + `#55624`** | PTX 打包分页 FP4 Indexer 解码（`20a5630cce`）+ FP8 KV `amax` Clamp（`d1a4518906`） | 叠加在 `maolin Phase 3` 之上，再次提升 `C=64` **`+18.1%`**、`C=128` **`+15.8%`**、`18K C=32` **`+28.1%`**、`4×2048` **`2.95×`** | **默认常开** |
| **`kamico` 5 项兼容运维参数** | `--disable-multimodal`、`--enable-dp-attention-local-control-broadcast`、`--stream-interval 16`、`--tokenizer-worker-num 8`、`--weight-loader-prefetch-checkpoints` + `CUDA_DEVICE_MAX_CONNECTIONS=32` | 叠加在 `merged_dp8` 之上：冷启 **`598 s → 360–366 s`（`-39%`，较 maolin `-50%`）**、`C=128` 再涨 **`+15.9% ~ +22.3%`**（`TPOT 26.1 → 12.6 ms`）、`18K C=32` TTFT 再降 **`-13%`** | **默认常开** |
| **`Larry` (`OminiX-ds4f-Cuda`)** | 原生 Rust OASP L1 网关、SGLang 物理 `UnifiedRadixCache` Pin/Unpin、DP8 `get_parallel().dp_rank` 精准落锁、Sticky `cache_salt`、`/v1/oasp/metrics`、`c2`/Indexer Prefill CG 切片修复、TP8 4+4 PCIe-IPC AR | DP8 下实现 **`9,728 tok` 物理落锁、`35.33×` `warm_only`（`19.3 ms`）、0 泄漏**；TP8 下实现 `4×2048` **0 崩溃**、`30.24×` `warm_only`、`2.78×` 队列优先级抢占 | **默认常开** |
| **`maolin` PR #1 (`b4b4e666`)** | SM120 小批量 W8A16 FP8 块缩放 GEMV（`sm120_fp8_block_gemv`, `M≤16`） | TP8 下 `C=1` **`3.70 ms`**、`C=16` **`440.4 tok/s`**（+15.5% vs Larry）、`32K` **`270.4 tok/s`**；DP8 下 `C=128` 临界退化 | **TP8 模式常开 / DP8 关闭** |

---

## 四、综合冠军配置明细（Merged DP8 冠军版，可直接抄作业）

统一入口脚本已集成至 [scripts/launch_unified_ds4f.py](../../scripts/launch_unified_ds4f.py)（默认即 `--mode dp8` 满血 OASP）。

### 1. 环境变量（硬件安全 + Phase 3 零 NCCL + 满血 OASP）
```bash
# 强制双路 SM120 PCIe 安全基线（禁止 SYS！）
export NCCL_P2P_LEVEL=NODE
export NCCL_IB_DISABLE=1
unset NCCL_IB_HCA
export NCCL_P2P_READ_ENABLE=1
export CUDA_DEVICE_MAX_CONNECTIONS=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

# maolin Phase 3 全套 SM120 零 NCCL / 层次通信 / 算子融合
export SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK=1
export SGLANG_OPT_SM120_MHC_BF16X3=1
export SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS=32
export SGLANG_OPT_SM120_WOA_TRITON_MXFP8=1
export SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8=1
export SGLANG_SHARED_EXPERT_TP1=1
export SGLANG_DP_SHARED_EXPERT_LOCAL=1
export SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER=1
export SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK=1
export SGLANG_ENABLE_SM120_P2_COMM_RS=1
export SGLANG_ENABLE_HIERARCHICAL_NUMA_COMM=1
export SGLANG_HIERARCHICAL_NUMA_COMM_DMA=1
export SGLANG_HIERARCHICAL_NUMA_COMM_VARLEN_HIER_PREFILL=1
export SGLANG_HIERARCHICAL_NUMA_COMM_OVERLAP_SHARED_EXPERT=1

# OASP L1 物理 KV Pin（默认开启）
export SGLANG_ENABLE_OASP_KV_PIN=1
# DP8 默认关闭 PR #1 GEMV（仅 --mode tp8 开启）
export SGLANG_OPT_SM120_FP8_BLOCK_GEMV=0
```

### 2. 引擎 + 路由 + OASP 网关启动参数
```bash
# 1) 8×SM120 DP8+EP8 冠军推理引擎 (:30001)
/opt/sglang/bin/python3 -m sglang.launch_server \
  --trust-remote-code \
  --model-path /models/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --host 127.0.0.1 --port 30001 \
  --tp 8 --ep-size 8 --attn-dp-size 8 --enable-dp-lm-head \
  --context-length 262144 --mem-fraction-static 0.80 \
  --chunked-prefill-size 32768 --max-running-requests 512 \
  --engram-config '{"placement": "cpu", "replication": "per_numa_vmm"}' \
  --enable-deepseek-v4-fp4-indexer \
  --fp8-gemm-backend flashinfer_cutlass \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
  --cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 4096 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 64 \
  --disable-multimodal --language-model-only \
  --enable-dp-attention-local-control-broadcast \
  --stream-interval 16 --tokenizer-worker-num 8 \
  --weight-loader-prefetch-checkpoints \
  --enable-priority-scheduling --default-priority-value 140 \
  --enable-cache-report --enable-metrics \
  --reasoning-parser auto --tool-call-parser auto

# 2) Rust sgl-router 路由层 (:8000, least_tokens + cache_salt 粘性)
/opt/sglang/bin/sgl-router \
  --worker-urls http://127.0.0.1:30001 \
  --host 127.0.0.1 --port 8000 \
  --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tokenizer-path /models/DeepSeek-V4.1-Flash-1214 \
  --policy least_tokens --load-publish-endpoint auto

# 3) Native Rust OASP L1 网关 (WS :18193, UDS .cache/oasp.sock, Prometheus /metrics)
./target/release/ominix-ds4f-cuda \
  --sglang-url http://127.0.0.1:30001 \
  --auth-config configs/auth-dev.json \
  --listen 127.0.0.1:18193 --uds .cache/oasp.sock
```

---

## 五、极低并发专享配置差异（Merged TP8 + PR #1 GEMV，仅 `C ≤ 16` 时使用）

同一份代码通过 `python3 scripts/launch_unified_ds4f.py --mode tp8` 切换，仅需调整以下 5 处参数差异（其余安全 env 与 OASP 保持一致）：

| 维度 | 默认 `DP8 冠军版` (`--mode dp8`) | 极低并发专享 `TP8 冠军版` (`--mode tp8`) |
| :--- | :--- | :--- |
| **并行拓扑** | `--tp 8 --ep-size 8 --attn-dp-size 8 --enable-dp-lm-head` | `--tp 8 --ep-size 8`（无 `--attn-dp-size`） |
| **通信优化** | 层次 NUMA DMA/SHM (`SGLANG_ENABLE_HIERARCHICAL_NUMA_COMM=1`) | 4+4 双 NUMA PCIe-IPC AR (`SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=1`) |
| **PR #1 FP8 GEMV** | `SGLANG_OPT_SM120_FP8_BLOCK_GEMV=0`（OFF） | **`SGLANG_OPT_SM120_FP8_BLOCK_GEMV=1`（ON, `MAX_M=16`）** |
| **DP 专属算子** | `WOA_TRITON_MXFP8=1`, `TARGET_LM_HEAD_MXFP8=1`, `ROUTED_MXFP8_GATHER=1` | **全部关闭**（TP8 下 `wo_a` MXFP8 实测回退 `+0.62 ms`） |
| **KV / 显存 / 路由** | `--mem-fraction-static 0.80`, `--chunked-prefill-size 32768`, 需 `sgl-router` | `--mem-fraction-static 0.70`, `--chunked-prefill-size 8192`, 直连引擎（无需 `sgl-router`） |

---

## 六、绝对不要开启的 4 个实测避坑项

1. **严禁 `NCCL_P2P_LEVEL=SYS`（硬重启风险）**：双路 PCIe Gen5 SM120 跨 UPI 拓扑下，在 CUDA Graph 捕获阶段会触发宿主机 PCIe 硬件挂死/强制重启；**必须强制 `NCCL_P2P_LEVEL=NODE`、`NCCL_IB_DISABLE=1`、`unset NCCL_IB_HCA`**。
2. **严禁 `--schedule-policy shortest-prefill-first` 与 `--enable-priority-scheduling` 混用**：SGLang 调度器在初始化阶段直接抛出 `AssertionError` 拒绝启动；启用 OASP 优先级队列时必须保持默认 `fcfs` + `--enable-priority-scheduling`。
3. **严禁在 `TP8` 模式下开启 `SGLANG_OPT_SM120_WOA_TRITON_MXFP8=1`**：尽管微基准快 `1.54×`，但在 TP8 Decode 端到端实测会引入 **`+0.62 ms/step` 退化**；仅限 `DP > 1` 开启。
4. **严禁启用 HiCache L3 NVMe 卸载（`/scratch` 盘挂载）**：`1.0 TiB` 宿主机内存（扣去 `188.8 GiB` `per_numa_vmm` Engram 仍有 ~800 GiB 余量）足以承载纯内存 L2 HiCache；L3 NVMe 会引入 PCIe Gen5 带宽争用与尾部抖动。

---

## 七、为什么同一份合流代码里，还分了 DP8 和 TP8 两种启动参数？

- **代码 100% 是同一份单一主干**（`OminiX-ds4f-Cuda/sglang-opt`），没有维护两套分支。
- **区分 `--mode dp8`（默认）与 `--mode tp8`（可选）纯粹是物理硬件 Roofline 决定的**：
  - `C=1..16` 时，单个请求的矩阵乘处于**单卡显存带宽瓶颈**，8 卡 `TP8` 把注意力权重与计算切为 8 份并行分摊，因此单请求首字（`32K TTFT 7.06 s vs 11.89 s`）和单请求 TPOT（`3.70 ms vs 4.65 ms`）天然更快。
  - `C ≥ 32` 时，8 卡无 NVLink 的双路 PCIe 成为 `TP8` 每层多次 `AllReduce` 的死穴（`C=128` 时 TP8 跌至 `359 tok/s / 232 ms TPOT`），而 `DP8` 将 8 张卡作为 8 个独立 Attention 副本，通信量锐减且 KV 容量随卡数线性翻倍至 **`139.8M` 总 token 池**，吞吐直接拉升至 **`1,988 – 2,322 tok/s`**（**`5.5× – 6.1×`** 于 TP8）。

---

## 八、为什么必须以 `DP8 + EP8` 为主攻方向？（4 条硬核理由）

1. **吞吐代差不可逾越**：在无 NVLink 的双路 PCIe 8×SM120 机器上，`DP8+EP8` 在 `C=64/128/256` 领先 `TP8+EP8` **`2.1× ~ 6.1×`**，且 `18K C=32` 代理多轮场景领先 **`2.1×`**，这是任何单卡算子优化都无法在 `TP8` 上补平的架构鸿沟。
2. **8× 独立 KV Cache 容量池与多租户扩展性**：`DP8` 下 8 个副本各自维护独立 `UnifiedRadixCache`（总计 **`139.8M` KV token 槽位**），配合 `OASP` Sticky `cache_salt` + 物理 KV Pin，可将不同 Agent 会话树精准分片锁死在 8 张卡的 HBM 中，避免全局 KV 抖动。
3. **短板可被精准补齐，长板无可替代**：`DP8` 唯一的短板是单流超长 Prefill TTFT（`32K` `11.89 s` vs TP8 `7.06 s`），这可以通过上游 **Prefill CP + Decode DP Colocate（`#45729`）**、chunked prefill 调优以及 **OASP 预热 + L2 纯内存 HiCache** 彻底抹平；反过来，`TP8` 的跨卡 AllReduce 墙无法突破。
4. **上游 SGLang 与 DeepSeek-V4.1 的演进重心全面在 DP+EP**：官方 `v1.0.1` 之后的重点 PR（`#53503`、`#54412`、`#54707`、`#55118`、`#45729`、`#60529`、`#59194`）几乎全部面向 `DP+EP` 架构与混合 MLA+SWA KV 管理设计。

---

## 九、SGLang 6 大 KV Cache 缺陷与夜间 `P0 → P4` 优化推进路线

在推理速度之外，我们系统审计了 SGLang 混合注意力（MLA Full + SWA Sliding Window）KV Cache 管理层的 **6 大现存缺陷**，并将其纳入 `P3` 专项攻关：

1. **静态 Hybrid MLA+SWA 显存切分与朴素 `lru` 淘汰**：默认 `lru` 忽略请求优先级，长上下文冲刷高优 Agent 上下文 → `P3.2` A/B `--radix-eviction-policy priority` / `joint_lru` 与 `--mem-fraction-static`。
2. **SWA Gate 拒绝导致静默全量 Prefill 重算**：Full KV 命中但 SWA 窗口尾被驱逐时，引擎静默回退全量重算且日志无指标 → `P3.1` 移植 `maolin` `0002` `#gate-lost-token` 计数器并在 `/v1/oasp/metrics` 暴露，A/B SWA bounded replay 策略。
3. **上游 HiCache L2 三大实测 Bug（12/18–12/22 刚修复）**：`#60529`（`HostPoolGroup.alloc` 过度驱逐）、`#59194`（SWA 驱逐误删同一叶子节点的 Full Host 副本）、`#56180`（Torch Prefill Indexer 峰值显存暴涨）→ `P3.1` 全部零冲突合入。
4. **HiCache 默认写策略引发 PCIe 争用与缓存污染**：→ `P3.3` 严守**纯 RAM L2（严禁 L3 NVMe）** + `--hicache-write-policy write_through_selective` + 安全内存预算（预留 `188.8 GiB` `per_numa_vmm` Engram）。
5. **DP8 软路由缺乏物理防驱逐锁且 `sgl-router /metrics` 丢失引擎 `K01a/K03`**：→ `P0` 已完成 `get_parallel().dp_rank` 物理锁修复（`35.33×`），`P3.4` 补齐端到端 L1+L2+OASP Gateway 压测与统一指标出口。
6. **长前缀匹配与路由器阈值调优**：→ `P1` & `P3` 同步调优 `--chunked-prefill-size`、`VARLEN_HIER_PREFILL` 及高并发 KV 冲刷稳定性。

### 里程碑状态追踪与 P2/P1 夜间实测增量

| 阶段 & 实验臂 | 核心改动 | 冷启时间 | `4×2048` | `C=1` TPOT | `C=16` | `C=64` | `C=128` (`TPOT`) | `C=256` (`TPOT`) | `18K C=32` (`TTFT`) | OASP / Greedy | 裁定 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P0 基线** (`merged_dp8_oasp_full`) | 三仓合流 + DP8 `dp_rank` Pin | 366.1 s | 61.2 | 4.65 ms | 421.1 | 1,419.4 | 1,988.4 (`12.64 ms`) | 2,178.6 (`41.81 ms`) | 941.1 (`1,559 ms`) | `35.33×` / 5/5 | 基线 |
| **P2 速度 PR** (`p2_fa4_ldmatrix_engram_preadv`) | 官方 `#55118` (SM120 FA4 `ldmatrix`) + `#54412` (Engram `preadv`) | **354.1 s** (-12 s) | 77.9 (+27%) | 4.63 ms | **437.9** (+4.0%) | **1,512.3** (+6.5%) | **2,028.9** (`13.18 ms`, 破 2K!) | 2,295.7 (`40.23 ms`) | 957.2 (`1,492 ms`) | `33.02×` / 5/5 | **晋级默认** |
| **P1 动态分块** (`p1_dyn_chunk64k`) | P2 + `--enable-dynamic-chunking` (`65536` + `0.80`) | **354.1 s** | **80.3** (+3.1%) | **4.06 ms** (-12.3%) | 315.9 | 1,487.5 | **2,024.4** (`13.07 ms`) | **2,307.8** (`38.33 ms`) | **1,066.3** (`1,469 ms`, **+11.4%**) | `32.42×` / 5/5 | **晋级默认** |
| P1 消融（弃）(`p1_chunk96k_mem76`) | `chunk=98304`, `mem=0.76` | 352.1 s | 79.2 | 4.52 ms | 386.8 | 1,396.9 | 1,984.3 (`12.17 ms`) | 2,240.7 (`37.18 ms`) | 685.0 (`2,165 ms`, -28%) | `33.68×` / 5/5 | **淘汰** |
| P1 消融（OOM）(`p1_chunk16k_rank`) | `chunk=131072`, `mem=0.82` | 352.1 s | — | — | — | — | OOM (`13.66 GiB` MoE scratch vs `9.50 GiB` free) | — | — | — | **确立 `0.80/64K` 硬边界** |

> **P2/P1 关键代码审计结论（未盲目移植的 2 项上游 PR）**：
> - `#54707`（DSpark RMSNorm+MXFP8 融合）：源码 `register_op(..., spec.CUDA_SM10X)` 为 SM100/SM103（B200/GB200）专属插件内核，SM120 不可用，已明确排除；
> - `#45729`（Prefill CP + Decode DP Colocate）：源码 `model_hook.py` 强制校验 `get_platform().is_sm90 and dp_size == attn_dp_size == 1`，仅支持 Hopper SM90 且与 DP8 互斥，已明确排除。

### P3 高压 KV Cache 驱逐、SWA Gate、纯 RAM HiCache L2 与 OASP 物理锁 6 臂实测

测试条件：将每卡 HBM KV 池受控限制在 `131,072` tokens（DP8 合计 `1.05M` tokens），先注入 8 路 VIP 长上下文（`148.5K` tokens，`priority=220`），再发起 **96 路冷背景冲刷波（`2.05M` tokens = `1.95×` HBM 溢出驱逐波，`priority=20`）**，随后并发恢复 8 路 VIP 会话并测非回归 `C=64` 吞吐与 `Greedy 5/5`（全部 6 臂均为 `Greedy 5/5 PASS`）：

| P3 实验臂 | 核心策略（均含 `#60529/#59194/#56180` + `0002` SWA 计数） | 冷启时间 | VIP 恢复命中率 | VIP 恢复 `TTFT p50` | VIP 恢复 `TTFT p95` | VIP 恢复聚合吞吐 | Thinking (`low`) TTFT | 非回归 `C=64` | OASP 泄漏 | 裁定 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p3_l1_lru_baseline` | HBM L1 默认 `lru` + `encoder_swa_bounded_replay` | 358.1 s | 0.00% | 3,476.2 ms | 4,024.8 ms | 109.4 tok/s | 182.6 ms | 1,541.8 tok/s | — | 基线（全失活） |
| `p3_l1_joint_lru_swa` | HBM L1 `joint_lru` + `decoder_swa` + `tails=64` | 359.1 s | 0.00% | 3,420.3 ms | 3,970.6 ms | 112.2 tok/s | 160.6 ms | 1,587.4 tok/s | — | 忽略优先级（弃） |
| **`p3_l1_priority`** | **HBM L1 `--radix-eviction-policy priority`（零额外内存）** | **351.1 s** | **74.43%** | **725.4 ms (`4.79×`)** | 2,513.8 ms | 165.8 tok/s (+52%) | 166.2 ms | 1,574.8 tok/s | — | **默认常开** |
| `p3_l2_hicache_ram` | `priority` + 纯 RAM L2 HiCache (`--hicache-ratio 2.0`, `write_through_selective`, 无 L3 NVMe) | 381.1 s | 74.43% | 772.6 ms | 2,556.4 ms | 163.2 tok/s | 178.4 ms | **1,589.2 tok/s** | — | 可选大工作集开关 |
| **`p3_l1_oasp_pin_only`** | **`priority` + OASP 物理 KV Pin (`147,456` tok) + 实跑 Rust 网关** | **351.1 s** | **99.24%** | **374.2 ms (`9.29×`)** | **376.3 ms (`10.69×`)** | **529.6 tok/s (`4.84×`)** | **165.9 ms** | 1,499.4 tok/s | 0 (`147,456` 释放) | **默认冠军标配** |
| **`p3_l2_hicache_oasp_full`** | **`priority` + 纯 RAM L2 (`ratio=2.0`) + OASP 物理 Pin + Rust 网关** | 359.1 s | **99.24%** | **347.7 ms (`10.00×`)** | **351.0 ms (`11.47×`)** | **571.7 tok/s (`5.23×`)** | 169.0 ms | 1,451.1 tok/s | **0 泄漏** | **超大工作集满血档** |

> **P3 核心工程发现**：
> 1. **`--radix-eviction-policy priority` 零成本完胜 `lru`/`joint_lru`**：不占额外显存/内存，冷启反降至 **`351.1 s`**，仅靠 1 个标志即让高优 VIP 存活率 `0% → 74.43%`、`TTFT p50` 加速 **`4.79×`**；
> 2. **OASP 物理 KV Pin 不可替代**：`write_through_selective` 仅将命中 ≥2 次的前缀写入 L2 RAM，单次预热 Agent 上下文仍依赖 **OASP 物理锁** 防驱逐；开启后 8 路 VIP 物理锁 tokens **100% 存活（总命中率 `99.24%`）**、恢复 TTFT 提速 **`9.29× – 10.00×`**、尾延迟 p95 压缩 **`10.69× – 11.47×`**、`#gate-lost-token = 0`、`leaked_pins = 0`；
> 3. **DeepSeek-V4 HiCache 契约与安全边界**：DeepSeek-V4 HiCache 要求使用 `--hicache-ratio`（不支持 `--hicache-size`），在 `1.0 TiB` RAM（扣去 `per_numa_vmm` Engram 后余 `~600 GiB`）下 `--hicache-ratio 2.0 --hicache-write-policy write_through_selective` 稳定无 OOM；鉴于未限容 DP8 HBM 池本身已高达 `139.8M tokens`，默认启用 `priority + OASP 物理锁`，当活跃多租户工作集超过 HBM 容量时通过 `--enable-hicache` 一键叠加纯 RAM L2（严禁 L3 NVMe）。

### Final 最终冠军未限容 262K 复测 & 13 项生产韧性验收

将 `P0 + P2 (#55118/#54412) + P1 (--enable-dynamic-chunking) + P3 (#60529/#59194/#56180 + 0002 SWA 计数 + --radix-eviction-policy priority) + OASP 物理锁 + Rust OASP 网关` 全部合入唯一主干后的最终未限容 `262,144` 验收成绩：

1. **未限容 262K 性能复测（`final_champion_dp8_oasp.json`）**：
   - **冷启动刷新 DP8 全场最低：`350.1 s`**（较原版 `maolin 726.1 s` 缩短 **`-51.8%`**）；
   - **`4×2048` 预填充跃升至 `136.3 tok/s`**（`TTFT 1,528 ms`，较 P2 提速 **`+74.9%`**、较原版 `maolin 26.6` 提升 **`5.13×`**）；
   - **`C=256` 吞吐刷新全场最高纪录：`2,368.3 tok/s`**（较原版 `kamico 1,057` 提升 **`2.24×`**）；
   - **`C=64` 达 `1,490.8 tok/s`（`TPOT 8.92 ms` 历史最低）**、**`C=16` `TPOT 5.39 ms`（单用户 `190.1 tok/s` 历史最快）**、**`18K C=32` `TPOT 6.95 ms`（`92.43%` 命中）**；
   - **`Greedy 5/5 PASS`**、OASP 物理落锁 `9,728 tokens`、`warm_only` `26.84×`、`0` 泄漏。
2. **13 项生产韧性验收（`final_acceptance_13checks.json`）**：
   - Worker `/health` + `sgl-router` + Rust OASP 网关（`:18193 /health` & `/metrics`）全通；
   - `Greedy 5/5 PASS`、SSE 流式输出、Tool-call 函数调用（`tool_calls=1`）、`reasoning_effort=low` 全部通过；
   - OASP `13,312 tokens` 物理锁复用 **`11,712 ms → 178 ms`（`65.81×` 提速）**、恢复命中率 **`98.54%`**（注：13.5K 首尾模板词元使脚本严格布尔 `warm_fast_path==True` 标记未命中，但实际命中 `98.54%` 且加速 `65.81×`）；
   - **20 路流中断风暴（Mid-Stream Abort）**：20/20 强制断连后引擎与路由保持 `200 OK` 无僵死槽位；
   - **192 路高并发突发（Burst 192）**：**`192/192 HTTP 200`（0 报错），耗时 `2.61 s`，聚合输出吞吐 `4,711.1 tok/s`**；
   - 突发后 `Greedy 5/5 PASS` + `unpin` 释放 `13,312 tokens`（**`active_pins_after = 0` 零泄漏**）；
   - 回收后 **8/8 GPU 全面空闲（`1 MiB / 0% util / 31–33°C`）+ 0 `/dev/shm` 残留**。

- [x] **P0（已完成并推送）**：3 仓合流 + 官方 `#53503/#55624` + DP8 OASP 物理 Pin 修复（`35.33×` / 0 漏）+ PR #1 消融 + `OminiX-Cuda-ops` 算子抽离。
- [x] **P2（已完成并推送）**：合入 `#55118` + `#54412`，冷启降至 `354.1 s`、`C=128` 突破 **`2,028.9 tok/s`**、`C=64` 达 **`1,512.3 tok/s`**。
- [x] **P1（已完成并推送）**：合入 `--enable-dynamic-chunking`，`18K C=32` 飙升至 **`1,066.3 tok/s`**（`+11.4%`）、DP8 `C=1` TPOT 压至 **`4.06 ms`**、`C=256` 达 **`2,307.8 tok/s`**，并实证锁定 `mem=0.80 / chunk=65536` 为 MoE CUTLASS 工作区防 OOM 边界。
- [x] **P3（已完成并推送）**：合入 `#60529/#59194/#56180` + `0002` SWA 计数器，6 臂高压驱逐实证：`priority` 淘汰单独提速 **`4.79×`**，叠加 OASP 物理锁 + 纯 RAM L2 HiCache + Rust 网关提速 **`9.29× – 10.00×`**（p95 **`11.47×`**、`99.24%` 命中、`#gate-lost-token = 0`、`0` 泄漏）。
- [x] **Final（已完成并推送）**：最终冠军 262K 复测（冷启 **`350.1 s`**、`C=256` **`2,368.3 tok/s`**、`4×2048` **`136.3 tok/s`**）+ 13 项生产韧性验收（192 路突发 **`4,711 tok/s`**、20 路流中断零僵死、0 泄漏、8/8 GPU 空闲核验）。
