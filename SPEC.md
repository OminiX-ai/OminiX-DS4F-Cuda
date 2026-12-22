# DS4F-1214 执行契约（SPEC v1.0）

> 唯一现行精简执行契约。历史全文（含五例编码 ID 与 v0.5–v0.9.2 记录）归档于 [CUDA-PLAN-v0.9.2.md](docs/archive/CUDA-PLAN-v0.9.2.md)。

## 1. 不可妥协红线

- **唯一选手入口**：仅连接 `ssh-agent.gaac.cloud`（C0: `/workspace/submission/larry_cx`，持久主副本）与 `ssh-gpu1.gaac.cloud`（G1: `/scratch/submission/larry_cx`，可清理副本），端口 `22220`，`root` + `~/.ssh/edgepod-tester1.key`。禁止运维入口或其他节点。
- **唯一目标模型**：`deepseek-ai/DeepSeek-V4.1-Flash-1214`（修订 `1589ebaad349c28fa53ee02584ff0b48c1728522`，见 [1214.json](configs/models/1214.json)）。
- **前台原子执行**：使用 [atomic_run.sh](ops/phase1/atomic_run.sh) 在前台受控运行单轮任务（硬超时 + `trap` 清理进程组并核实八卡空闲），**不再使用 90 秒 TTY `continue` 心跳**；未经明确授权不启后台守护/tmux 队列。
- **单 GPU 租约持有者**：同一时刻只允许主控 Agent 操作 G1 八卡；任何子 Agent 严禁连接 `ssh-gpu1` 或启动引擎。
- **重型 8 卡任务冷却间隔（强制）**：每次 8 卡整机/重型任务结束并确认 `8/8` GPU 归零后，强制执行 **15 秒热/供电冷却间隔（`10–15s`）**再启动下一轮 8 卡任务，降低连续峰值瞬态功耗触发双路 PCIe 链路（尤其 `GPU6 0000:AB:00.0` / `GPU7`）掉卡风险。
- **三仓职责**：`OminiX-Cuda`（SM120 通用算子与通信）· `OminiX-ds4f-Cuda`（1214 引擎、调度、OASP 网关与评测）· `OminiX-ds4f-SGLang-base`（纯上游 B0 锁 `main-99420f1a.json`）。

## 2. 正确性门禁与常开特性

- **常开四特性**：DSpark + Prefill/Decode 双 CUDA 图 + Radix 前缀缓存 + FP4 Indexer 必须全程开启并核验运行时命中，禁止静默降级。
- **正确性门禁**：`5 例` 1214 编码与贪心 ID 全对（Tier 1 必过）；`12 项` C0→G1 OASP 真实沙箱工具任务全过（Tier 2 必过）。正确性失败立即回退隔离，不覆写失败记录。

## 3. 自底向上优化路线（P0 → L6 → L5 → L4–L1）

1. **P0 锚点与定案**：① 5 分钟 8 卡通信微基准（`OminiX-Cuda/benchmarks/eight_gpu.py`，不加载大模型）；② 限时 `≤2 轮` 单层 4 节点 Hook 定位 DP8 第 0 层分歧（可修则纳入双并行底座，否则果断封存专攻 TP8）；补全纯上游 `99420f1a` 基准锚点。
2. **Phase 1（L6 通信与 SM120 真热点）**：优先攻克实测占比最高的两项——**双 NUMA PCIe 八卡通信**（Prefill 62.2% / Decode 31.9%，先复验 `#17 NCCL P2P Read`，再做双 NUMA 分层 AllReduce）与 **`mHC` 融合算子**（Prefill 9.3%+ / Decode 8.2%）。暂缓低占比 Engram 预打包（0.29%）。
3. **Phase 2（L5 调度、DSpark 与 262K 泛化）**：联调 `--prefill-decode-interval` 与 Chunk 消除 7.2s TTFT / 7.04s 停顿；对比 DSpark `Static` vs `Compact Verify`；阶梯验证 `64K→262K` 与通用动态图桶。
4. **Phase 3（L4–L1 OASP 协同与交付）**：Phase 1–2 期间冻结现有零损耗 Release Rust Gateway；Phase 3 解冻做 Token ID 直传、Prefix/DP 亲和路由、`ctx.pin` 与干净容器 `start.sh` 冷启动验收。

## 4. 三级漏斗与 L0 / L2 归档解耦

| 级别 | 范围与动作 | 晋级 / 止损门槛 | 归档要求 |
| :--- | :--- | :--- | :--- |
| **Tier 0（1–3 min）** | 本地单测 + 8 卡微基准 / 单层 Hook | Kernel 加速 `≥15%` 且数值/图重放全过；否则直接淘汰，**禁止上整机** | **L0 轻量**：仅存 `result.json` + 更新看板一行 |
| **Tier 1（~10 min）** | G1 本机直连快筛（热引擎复用多组测试） | 贪心 `5/5`、单轮增益 `≥2%` 且无 P95 明显退化 | **L0 轻量**：仅存 `result.json` + 更新看板一行，**不重绘 HTML / 不触发四仓提交** |
| **Tier 2（晋级验收）** | 3 对同机交替配对 + C0 OASP 12 项 + 无参默认启动复验 | 3 对全正、主指标中位数 `≥+3%` 且超自比噪声、TTFT/E2E P95 `≤105%` | **L2 里程碑**：合入默认路径 → 同步 `C0 → Mac` → 受影响仓 + 根仓 `SYNC-LOG.md` 本地提交（不自动推送） |

> 仅三类节点触发 **L2 里程碑同步提交**：① 阶段基线确立；② 优化通过 Tier 2 合入默认路径；③ 暂停/交还测试环境。

## 5. 精简实验看板（6 列）

| ID | 层级 | 假设与改动 | Tier 0/1 实测 | Tier 2 结论 | 默认状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tp8-01` | P0 | 纯上游 `99420f1a` TP8+EP8 基线 | 8K/C16: 229.74 tok/s；Prefill AllReduce 62.2% | 直连基线锚点 | 对照 |
| `#17` | L6 | `NCCL_P2P_READ_ENABLE=1` | 单轮 253.67 tok/s（+12.10%），贪心 5/5 | 待 Tier 2 复验 | 关闭 |
| `dp8` | P0 | Attention DP8 + DP LM Head | 2/5 贪心；已合入 B 仓 Bug #1（DP8 shared-expert CG 双执行）与 `c2.cuh:476` slice 修复 | 待 8 卡恢复后复验 | 隔离 |
| `sm120-t0` | L6 | 卡数无关 SM120 算子/通信/Engram VMM（1/2/4 卡） | `wo_a` 1.54–1.56×(-1.28GiB)、`lm_head` DP 1.56–2.90×、`mHC` 1.04–1.69×、`routed_mxfp8` 2.09–2.15×(-48% wire)、`PinnedShm` 1.13–1.84×、`IntraNumaIpc` 1.92–2.72×、`per_numa_vmm` 1.09–1.14×（见 [tier0_sm120_20261221.md](reports/phase1/tier0_sm120_20261221.md)） | Tier 0 全部通过；8 卡 Tier 2 待验 | `--sm120-opt-profile`（opt-in） |
| `oasp-pin` | L4–L3 | 物理 KV Pin（`KvPinManager` + `/internal/kv/pin*` + Rust 网关自动探测） | 单测 72/72、Rust 7/7、网关 12/12；G1 实机 `HTTP 200`（`max_pinned_tokens=131048`） | 待 8 卡 OASP 12 项验收 | `SGLANG_ENABLE_OASP_KV_PIN=1` |
| `dev-4gpu` | L5/L6 | G1 7 卡期 4 卡 NUMA-0（`GPU 0..3`, TP4/EP4）端到端配对 | `bs=1` Decode **+7.3%**（310.29 vs 289.17 tok/s, TPOT -8.3%, -578 MiB/GPU, `per_numa_vmm` 2MiB 巨页）；暴露大 batch Prefill 4.17–8.4× 回退与 `0958d8a→9b0ad089` KV 池 2.46× 代差（见 [dev4gpu_sm120_20261221.md](reports/phase1/dev4gpu_sm120_20261221.md)） | 非提交开发验证；待 G1 恢复后消融 Prefill 回退并 rebase 至 `9b0ad089` | `--dev-4gpu`（非默认） |
