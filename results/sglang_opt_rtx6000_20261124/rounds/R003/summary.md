# R003 总结（2026-11-24）

**调查**
- 增量 prefill trace（`rounds/R002/prof_inc`，8 个 rank）：约 10 token 的小 prefill 墙钟 64 ms，GPU 实际只忙 9.8 ms（约 2200 个 kernel、每次 launch 20-25 us），属于 CPU launch bound；TP4 有一次 9 ms 的 CPU 卡顿，其余 rank 都在 PCIe-IPC AR 里等它。1.2K token 的增量 prefill（35K 前缀）是 GPU bound（82 ms）。
- B02 / B03 的正式结果：compact verify 让 sharegpt 升到 1.22 / 1.20，但 mt_c1 降到 1.13 / 1.17（不开 compact 的 B01/A05 约 1.21）。
- 全 rank decode profile（C01 配置，`rounds/R003/dev_profile_c01`，脚本 `rounds/R003/skew.py`）：MoE 段之后各 rank 到达 AR 的时间差 p50 在 c1 为 62 us/层（MoE 计算约 87 us），c16 为 120 us/层（约 380 us）；attention 段之后只有 4-7 us。最后到达的 rank 是随机的，说明 EP8 每步的专家负载不均，每步损失约 1.5-3 ms。
- mt_c16 中 p90 附近的请求：TPOT 约 42 ms（中位数 13 ms），TTFT 只占 e2e 的 25%。

**代码改动**
- `19da331`：强制开启 DSV4 的 breakable prefill CUDA graph 所需的修复（low-ratio compress 的 eager break 中 out_loc 只取 live 行；int8 RS+AG 在 capture 时改走 pynccl）。结果正确（gsm8k 0.965），短冷请求 TTFT 从约 65 ms 降到 20 ms。但图内 1-2K token 的 extend 反而更慢：RS/AG 和 hc_mix 的耗时约为 eager 的 2 倍。dev 上 mt_c1 inter 122.9，不开为 125.2，因此**未提交**。
- `4d9239e`：`SGLANG_DSPARK_COMPACT_MIN_BS`，decode 请求数小于 N 时验证完整 block。
- `1ffd7d7`：`SGLANG_DECODE_ACTIVE_CHUNK_SIZE`，有 decode 在跑时限制 chunk 大小。dev 上 mt_c16 无改善（TPOT p90 41.5 ms，inter 20.8）。`--prefill-decode-interval 2` 让 TPOT p90 降到 34 ms，但 TTFT p90 升到 3.4 s，inter 降到 16.2，结果更差。

**提交的 trial 与得分**
- R003_C01（B02 + MIN_BS=24，fast）：**1.1955**，门禁全部通过（gsm8k 0.97，needle 6/6）。各项：mt_c1 1.115，mt_c16 inter 1.153（历史最好），mt_c16 tok 1.158，sharegpt 1.221（最好），agentx_c4 1.343。仍低于 best 1.215，拖后腿的是 mt_c1。
- R003_C02（C01 + `--ep-size 4`，针对上面测到的 rank skew，fast）：**1.2389，新最好**（mt_c1 1.269，mt_c16 inter 1.213，mt_c16 tok 1.164，sharegpt 1.221，agentx_c4 1.333），门禁全部通过（gsm8k 0.965，needle 6/6）。比 best×1.02（1.2394）只低一点，没有自动 confirm，因此另外提交了同配置复测 R003_C02b（本轮结束时在排队）。和 C01 比，EP4 让 mt_c1 +14%、mt_c16 inter +5%，与 skew 分析的预期一致。

**本轮共用 3 个 trial（C01、C02、C02b）。**

**结论与下一步**：以 C02 为新基线。所有开 compact 的 trial，mt_c1 平均约 1.14；不开 compact 的约 1.21。由于 bs=1 时 planner 本来就会验证全部 draft，c1 的损失应来自 compact verify graph 路径本身，而不是 budget 裁剪。下一步：在 bs < MIN_BS 时回落到 static verify graph。另外，rank skew（EP 负载不均）是 decode 剩下最大的可消除等待。
