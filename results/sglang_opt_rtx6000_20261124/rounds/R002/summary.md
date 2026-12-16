# R002 总结（2026-11-24）

**调查**
- 重新分析 R001 的 c1 decode trace（`sglang-opt/dev_ag1/profile_c1_64k`）：hc_mix 在副 stream（tid 609）上，与主 stream 重叠，只造成约 0.2 ms/10 step 的主 stream 空闲；所有 stream 同时空闲仅约 3%。R001 估计的"融合 hc_mix 可省 10%"不成立，因此降为低优先级。
- 冷 prefill profile（16K，`rounds/R002/prof_prefill_int8`）：TP 的 RS+AG 约占 prefill GPU 时间的 40%；hc_mix、mhc_post、MoE 都已接近带宽上限。
- 增量 prefill（35K 已缓存前缀，`rounds/R002/prof_inc`）：300/1000/2000 token 的 TTFT 为 0.095/0.11/0.12 s，有约 90 ms 的下限；RS 每次 417 us（理论约 280 us，多出的部分是在等 MoE 负载不均的慢 rank）。
- 微基准（`rounds/R002/mb_*.json`）：NCCL all_to_all 在这台 PCIe 机器上比 RS 慢 11 倍；NCCL p2p send/recv 每跳只有 17.7 GB/s（collective 约 35 GB/s）；PROTO=Simple 与默认相同，LL128 慢 30%。

**代码改动**
- commit `cafe665`：`int8_ag_allreduce.py`（env `SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS=769`，**有损**）。做法是 bf16 NCCL reduce-scatter，再接 int8（每 128 元素 absmax 量化）all-gather，只用于 ≥769 行（eager prefill）；decode 仍走精确的 PCIe-IPC。1024/2048/8192 token 的 AR 从 525/1025/4179 降到 426/814/3206 us（-22%）。≤768 行时无收益。
- 启用树内已有的 DSpark ragged verify（`SGLANG_RAGGED_VERIFY_MODE=compact`）。它使用 checkpoint 自带的 confidence head（`mtp.2.confidence_head`），外加本机 profile 出的 SPS 表 `rounds/R002/sps/dspark_sps.json`（脚本 `run_sps.sh`）。这是无损的自适应验证长度，对应 roadmap P1 的"自适应投机深度"。SPS 表：bs128 时验证一半窗口为 12.6 step/s，全窗口为 9.9 step/s。

**提交的 trial 与得分**
- B01（A05 + int8 AG，screen）：4 项指标得分 1.144（A05 同 4 项约 1.095）。
- B01f（同配置，fast tier）：**1.215**（mt_c1 1.23，mt_c16 inter 1.20，mt_c16 tok 1.17，sharegpt 1.13，agentx_c4 1.37），超过 best×1.02，自动 confirm（R002_B01f_int8ag_fast_confirm）在本轮结束时仍在运行。gsm8k 0.965，needle 6/6。
- B02（B01 + compact verify，screen）：dev 上 sharegpt_c128 3045 tok/s（1.22×B000），mt_c16 591 tok/s（1.17×），mt_c1 inter 136.8（1.235×），gsm8k 0.965，needle 6/6。正式结果在本轮结束时仍在排队。
- B03（A05 + compact，无损，baseline 源码，fast）：用来分离 compact 的收益，在排队中。

**失败与死路**：int8 all-to-all RS 和 NCCL p2p ring RS 都不可行（见上）。SPS profiler 要求服务端同时设置 compact、`SGLANG_DSPARK_ENABLE_SPS_RECORD=1` 和 `SGLANG_SIMULATE_ACC_LEN=1.0`，为此多重启了两次引擎。

**下一步**：更细的 SPS 表（更多 bs 和 frac，repeats 2）以及 STS 校准；处理 MoE EP 负载不均导致的 rank skew（decode 和 prefill 都受影响）；在 B02 基础上继续叠加优化。
