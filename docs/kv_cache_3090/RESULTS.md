# 实测数值表

由 `scripts/kv_cache_3090/analyze.py` 从真实 GPU 原始记录生成。解释与限制见 REPORT.md。

| 实验 | 重放 token | 中位耗时 ms | 对整段前向的 KL | 对整段前向 top-1 一致率 | 匹配分段对照 KL |
|---|---:|---:|---:|---:|---:|
| full_recompute | 0 | 103.841 | 0.000000 | 100.00% | — |
| exact_prefix | 0 | 80.809 | 0.000750 | 100.00% | — |
| exact_full_context_reuse | 0 | 27.830 | 0.000788 | 95.83% | — |
| same_context_reuse | 0 | 27.930 | 0.001174 | 100.00% | — |
| kv_int8_roundtrip | 0 | 27.904 | 0.001763 | 95.83% | 0.001444 |
| boundary_replay | 0 | 29.300 | 0.005668 | 95.83% | 0.005541 |
| boundary_replay | 32 | 54.317 | 0.003670 | 95.83% | 0.004303 |
| boundary_replay | 64 | 54.224 | 0.002071 | 95.83% | 0.002565 |
| boundary_replay | 128 | 54.181 | 0.002053 | 95.83% | 0.001701 |
| boundary_replay | 256 | 67.817 | 0.001438 | 100.00% | 0.000966 |
| boundary_replay | 384 | 99.318 | 0.001185 | 91.67% | 0.000000 |

same_context_reuse 的参考为 A+B+Q；其余为 C+B+Q。各自不应混作一个质量排名。

| 服务状态 | 请求数 | TTFT 中位 ms | 端到端中位 ms | 估算 TPOT 中位 ms |
|---|---:|---:|---:|---:|
| cold | 5 | 234.510 | 662.027 | 13.797 |
| warm | 5 | 23.308 | 446.149 | 13.623 |

校验结果：PASS: completeness, finite timings, full replay control, KV scaling, cache hits
