# Phase 2: `sglang-opt` Base Alignment (`0958d8a` → `9b0ad089`) & OASP Gaps #1/#2 (`DeepSeek-V4.1-Flash-1214`)

- **Date:** 2026-12-21
- **Hardware:** `G1` — 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`96 GiB/GPU`, `SM120`, dual-socket PCIe Gen5, `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`). All 8 GPUs verified idle (`1 MiB / 0%`) pre-start and post-teardown.

---

## 1. Key Engineering Changes

1. **Full Rebase of `sglang-opt` from `0958d8a` (Dec 3) onto `9b0ad089` (Dec 16 `B0`)**:
   - Ported all 35 SM120 & OASP custom modules/patches cleanly onto `9b0ad089` (`73/73` Python unit tests + `35/35` SM120 pytest + `7/7` Rust tests + OASP gateway tests passing).
   - Fixed 4 upstream `9b0ad089` breakable-prefill CUDA-Graph slice mismatches (`c1_decode_norm_rope_store`, `c2_decode_norm_rope_store`, `c2_prefill_norm_rope_store`, `index_k_norm_rope_pack_store`, `index_q_rope_pack_weights`) so arbitrary/long prompts (e.g., `4×2048=8192`) run cleanly where upstream `B0` crashes at `c1.cuh:285` / `c2.cuh:476` / `fp4_indexer_rope.cuh:475`.
   - Tuned `SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS=32` inside `--sm120-opt-profile`.
2. **OASP Gap #1 — Zero-Decode `warm_only` (`max_new_tokens=0`) + Cached Fast-Path (`POST /internal/kv/warm`, `/v1/oasp/warm`)**:
   - Checks `UnifiedRadixCache` first; if prefix is already cached (within 128-tok page alignment), pins immediately with **zero GPU prefill/decode (`warm_fast_path=True`)**.
   - On cold miss, runs `max_new_tokens=0` prefill-only warmup + inline `TreeLock` pin in a single gateway round-trip (`src/sglang.rs:warm_kv`).
3. **OASP Gap #2 — Speculative Auto-Pin on `tool_calls` Only (`cache.pin_on_tool_calls_ttl_ms`)**:
   - Keeps HBM pin only when `finish_reason == "tool_calls"` (agent entering tool-wait); on final `stop` (`EndTurn`), immediately releases any parent pin and leaves `0` active pins.

---

## 2. 8-GPU Live Verification Results (`TP8/EP8`, `chunk=8192`, `--phase1-graphs`, `seed=1214`)

| 8-GPU Workload | Old `opt` (`0958d8a`) | `B0` (`9b0ad089`) | `opt9b_plain` (`9b0ad089`) | **`opt9b_sm120` (`9b0ad089` + SM120)** | **Win vs `B0` / Old `opt`** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| KV Pool (`kv_tokens`) | `10,867,968` | `11,820,288` | `11,820,288` | **`11,668,736`** | `+800.8K` vs old `opt` |
| `prefix_prime` (`768` cold TTFT) | `96.16 ms` | `96.78 ms` | `96.30 ms` | **`87.81 ms`** | **`-9.3%` vs `B0`** |
| `bs=8` cold (`2048` in) TTFT p50 | `425.35 ms` | `239.83 ms` | `240.02 ms` | **`219.28 ms`** | **`-8.6%` vs `B0` (`1.94×` vs old `opt`)** |
| **`bs=16` shared (`66.7%` hit) `output_tok_s`** | `744.32 t/s` | `1,055.43 t/s` | `1,039.40 t/s` | **`1,160.74 t/s`** | **`+10.0%` vs `B0` (`+55.9%` vs old `opt`)** |
| **`bs=16` shared TTFT p50 / TPOT p50** | `1,263.12 / 10.91 ms` | `353.11 / 11.64 ms` | `353.59 / 11.43 ms` | **`328.13 / 10.54 ms`** | **`-7.1%` TTFT / `-9.5%` TPOT vs `B0` (`3.85×` TTFT vs old `opt`)** |
| **`bs=4` long cold (`8192` in) TTFT p50** | `4,169.30 ms` | *(crashed `fp4_indexer_rope.cuh`)* | *(before fix)* | **`526.40 ms`** (`151.58 t/s`) | **`7.92×` vs old `opt` & fixes `B0` crash** |
| `bs=1` (`256in/128out`) | `328.24 t/s` (`2.64 ms`) | `320.44 t/s` (`2.70 ms`) | `321.17 t/s` (`2.70 ms`) | `284.23 t/s` (`3.11 ms`) | Tracked for Phase 3 (`MAXQ_FALLBACK` M=1 tuning) |

## 3. Live 8-GPU OASP #1 & #2 Verification

| Check | Measured Result | Verdict |
| :--- | :--- | :---: |
| Cold `ctx.fork(warm="eager", pin="l1")` (`16.6K` tok, `max_new_tokens=0`) | `1,208.73 ms`, `warm_fast_path=False`, `pinned_tokens=16,640` | **PASS** |
| Repeat `ctx.fork(warm="eager", pin="l1")` on cached `16.6K` tok | **`72.02 ms`**, **`warm_fast_path=True`**, `pinned_tokens=16,640` (**`16.8×` faster**, 0 GPU compute) | **PASS** |
| `task.submit(cache.pin_on_tool_calls_ttl_ms=60000)` ending in `stop` | `cache_hit_pct=97.8%`, **`after_stop_active_pins=0`**, **`final_active_pins=0`** | **PASS** |
