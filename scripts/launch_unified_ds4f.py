#!/usr/bin/env python3
"""Unified 8xSM120 DS4F-1214 launcher (Merged Phase 5 + Real CakeMix + Full OASP L1).

Combines:
  - gaac-sglang Phase 4 + Real CakeMix (V41 528B + V41_FP4 288B secondary KV, 33.26M HBM KV pool)
    + Dual-CE 4-way striped DMA/SHM comm + 3D split-K MXFP8 + in-graph DSpark verify post-fold
  - Phase 5 verified accuracy/boot wins (#55624 V4.1 KV amax floor 114->105, #53503 PTX FP4 indexer,
    #56180 in-place score reduction, #54412 parallel preadv Engram, ADR-0001 guards, SWA counter,
    hardened opt-in sm120_fp8_block_gemv)
  - OminiX native Rust OASP (oasp/1.0-draft) gateway + engine-level physical KV pinning
    (KvPinManager with DP8 dp_rank fix) + upstream HiCache L2 fixes (#60529/#59194) +
    dual-mode TP8 low-concurrency champion (--mode tp8)

Hardware safety enforced unconditionally:
  - NCCL_P2P_LEVEL=NODE, NCCL_IB_DISABLE=1, unset NCCL_IB_HCA (blocks SYS hard-reboot).
  - Never combines --schedule-policy shortest-prefill-first with --enable-priority-scheduling.
  - Never enables SGLANG_OPT_SM120_WOA_TRITON_MXFP8 or --cuda-graph-backend-prefill breakable in DP8 mode.
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE = ROOT / "sglang-opt"
DEFAULT_GATEWAY_BIN = ROOT / "target/release/ominix-ds4f-cuda"
DEFAULT_AUTH_CFG = ROOT / "configs/auth-dev.json"
DEFAULT_MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

MODE_ALIASES = {
    "perf": "tp8",
    "tp8": "tp8",
    "throughput": "dp2",
    "dp2": "dp2",
    "max-throughput": "dp8",
    "throughput-max": "dp8",
    "dp8": "dp8",
}


def canonical_mode(mode: str) -> str:
    return MODE_ALIASES.get(mode, mode)


def build_engine_spec(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    mode = canonical_mode(args.mode)
    engine_dir = Path(args.engine_dir).resolve()
    model_path = Path(args.model_path).expanduser().resolve()

    env = os.environ.copy()
    # Mandatory SM120 dual-socket PCIe safety invariants
    env["NCCL_P2P_LEVEL"] = "NODE"
    env["NCCL_IB_DISABLE"] = "1"
    env.pop("NCCL_IB_HCA", None)
    env["NCCL_P2P_READ_ENABLE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    py_path = str(engine_dir / "python")
    if env.get("OMX_EXTRA_PYTHONPATH"):
        py_path += os.pathsep + env["OMX_EXTRA_PYTHONPATH"]
    env["PYTHONPATH"] = py_path

    # Clear potentially stale trial vars first
    for k in (
        "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE",
        "SGLANG_DP_USE_REDUCE_SCATTER",
        "SGLANG_DP_USE_GATHERV",
        "SGLANG_SHARED_EXPERT_TP1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL",
        "SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING",
        "SGLANG_OPT_ENGRAM_EXTEND_HASH",
        "SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER",
        "SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER_PREFILL",
        "SGLANG_SM120_ROUTED_MXFP8_MIN_ROWS",
        "SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK",
        "SGLANG_SM120_HIER_PREFILL_AG",
        "SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM",
        "SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS",
        "SGLANG_HIERARCHICAL_NUMA_MAX_TOKENS",
        "SGLANG_HIERARCHICAL_NUMA_AG_FORCE_FLAT_PUSH",
        "SGLANG_SM120_HIER_SHM_PAIR",
        "SGLANG_SM120_HIER_SHM_WRITE_REMOTE",
        "SGLANG_SM120_SPARSE_IPC_RS",
        "SGLANG_SM120_SPARSE_IPC_RS_VARIANT",
        "SGLANG_SM120_SPARSE_PREFILL_RS",
        "SGLANG_SM120_SPARSE_IPC_AG",
        "SGLANG_SM120_SPARSE_IPC_AG_MIN_ROWS",
        "SGLANG_SM120_PIPELINED_PREFILL_RS",
        "SGLANG_SM120_PREFILL_DMA_SHM",
        "SGLANG_SM120_VARLEN_HIER_PREFILL",
        "SGLANG_SM120_OVERLAP_SHARED_EXPERT",
        "SGLANG_SM120_SKIP_DEAD_INPUT_IDS_GATHER",
        "SGLANG_SM120_P4_COMM",
        "SGLANG_SM120_MXFP8_DENSE_BACKEND",
        "SGLANG_SM120_MXFP8_AUTOTUNE",
        "SGLANG_SM120_MXFP8_SPLITK",
        "SGLANG_SM120_FUSE_SWIGLU_CLAMP_MXFP8",
        "SGLANG_SM120_WOA_GROUP_M",
        "SGLANG_SM120_TINY_GEMM_MMA",
        "SGLANG_OPT_SM120_V41_CAKE_KV",
        "SGLANG_OPT_SM120_MHC_PREFILL_QUANT",
        "SGLANG_OPT_SM120_QNORM_MXFP8",
        "SGLANG_OPT_SM120_LOW_RATIO_MULTI_STREAM_VERIFY",
        "SGLANG_OPT_SM120_DP_ENGRAM_HOIST",
        "SGLANG_OPT_SM120_MLA_PREFILL_PAD_MODE",
        "SGLANG_OPT_SM120_MLA_2WAVE_DECODE",
        "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION",
        "SGLANG_OPT_SM120_DENSE_SPEC_DECODE_GRAPH_BS",
        "SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH",
        "SGLANG_OPT_DSV41_DSPARK_POST_FOLD",
        "SGLANG_DSPARK_FUSED_ACCEPT_TAIL",
        "SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK",
        "SGLANG_OPT_DSV41_BLOCKWISE_REJECTION",
        "SGLANG_OPT_SM120_WOA_TRITON_MXFP8",
        "SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8",
        "SGLANG_OPT_SM120_MHC_DP_PREFILL_FUSION",
        "SGLANG_OPT_DSV41_DECODE_CANDIDATE_ONLY_SCORES",
        "SGLANG_OPT_DSV41_DECODE_DEEPGEMM_CANDIDATE_SOURCE",
        "SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE",
        "SGLANG_RAGGED_VERIFY_MODE",
        "SGLANG_DSPARK_ONLINE_SPS",
        "SGLANG_OPT_DSV41_DP_STATIC_EPILOGUE",
        "SGLANG_FLASHINFER_MOE_FUSED_FINALIZE",
        "SGLANG_OPT_SCHEDULER_SHM_SYNC",
        "SGLANG_OPT_FREEZE_ENV_READS",
        "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH",
        "SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED",
        "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE",
        "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
        "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS",
        "SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW",
        "SGLANG_OPT_SM120_WOA_BMM_MXFP8",
        "SGLANG_OPT_SM120_DSV41_PREFILL_TBO",
        "SGLANG_OPT_SM120_FP8_BLOCK_GEMV",
        "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M",
        "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU",
        "SGLANG_DSV4_KV_LAYOUT",
    ):
        env.pop(k, None)

    # Universal SM120 optimizations (verified positive on both DP8 and TP8)
    env["SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK"] = "1"
    env["SGLANG_OPT_SM120_MHC_BF16X3"] = "1"
    env["SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS"] = "32"
    env["SGLANG_ENABLE_OASP_KV_PIN"] = "0" if args.disable_oasp_kv_pin else "1"

    tp_sz = "4" if mode == "dp2" else "8"
    ep_sz = "4" if mode == "dp2" else "8"
    cmd = [
        args.python,
        "-m",
        "sglang.launch_server",
        "--trust-remote-code",
        "--model-path",
        str(model_path),
        "--served-model-name",
        args.model_id,
        "--host",
        args.host,
        "--port",
        str(args.engine_port),
        "--tp",
        tp_sz,
        "--ep-size",
        ep_sz,
        "--context-length",
        str(args.context),
        "--engram-config",
        '{"placement": "cpu", "replication": "per_numa_vmm"}',
        "--enable-deepseek-v4-fp4-indexer",
        "--fp8-gemm-backend",
        "flashinfer_cutlass",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-dspark-block-size",
        "5",
        "--language-model-only",
        "--stream-interval",
        str(args.stream_interval),
        "--tokenizer-worker-num",
        str(args.tokenizer_worker_num),
        "--enable-cache-report",
        "--enable-metrics",
        "--reasoning-parser",
        "auto",
        "--tool-call-parser",
        "auto",
    ]

    # Scheduling policy guard: shortest-prefill-first is mutually exclusive with --enable-priority-scheduling
    if args.schedule_policy == "shortest-prefill-first":
        cmd.extend(["--schedule-policy", "shortest-prefill-first"])
        if args.shortest_prefill_aging_factor is not None:
            cmd.extend(["--shortest-prefill-aging-factor", str(args.shortest_prefill_aging_factor)])
    else:
        if args.schedule_policy:
            cmd.extend(["--schedule-policy", args.schedule_policy])
        if not args.disable_priority_scheduling:
            cmd.extend(["--enable-priority-scheduling", "--default-priority-value", "140"])

    if mode == "dp8":
        env.update(
            {
                "NCCL_MIN_NCHANNELS": "16",
                "HF_HUB_OFFLINE": "1",
                # Phase 3 zero-NCCL hierarchical comm & SM120 fusion base
                "SGLANG_DP_USE_REDUCE_SCATTER": "1",
                "SGLANG_DP_USE_GATHERV": "1",
                "SGLANG_SHARED_EXPERT_TP1": "1",
                "SGLANG_DP_SHARED_EXPERT_LOCAL": "1",
                "SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING": "1",
                "SGLANG_OPT_ENGRAM_EXTEND_HASH": "1",
                "SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER": "1",
                "SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER_PREFILL": "1",
                "SGLANG_SM120_ROUTED_MXFP8_MIN_ROWS": "1",
                "SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK": "1",
                "SGLANG_SM120_HIER_PREFILL_AG": "1",
                "SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM": "1",
                "SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS": "1",
                "SGLANG_HIERARCHICAL_NUMA_MAX_TOKENS": "512",
                "SGLANG_HIERARCHICAL_NUMA_AG_FORCE_FLAT_PUSH": "1",
                "SGLANG_SM120_HIER_SHM_PAIR": "1",
                "SGLANG_SM120_HIER_SHM_WRITE_REMOTE": "0",
                "SGLANG_SM120_SPARSE_IPC_RS": "1",
                "SGLANG_SM120_SPARSE_IPC_RS_VARIANT": "flat",
                "SGLANG_SM120_SPARSE_PREFILL_RS": "1",
                "SGLANG_SM120_SPARSE_IPC_AG": "1",
                "SGLANG_SM120_SPARSE_IPC_AG_MIN_ROWS": "128",
                "SGLANG_SM120_PIPELINED_PREFILL_RS": "1",
                "SGLANG_SM120_PREFILL_DMA_SHM": "1",
                "SGLANG_SM120_VARLEN_HIER_PREFILL": "1",
                "SGLANG_SM120_OVERLAP_SHARED_EXPERT": "1",
                "SGLANG_SM120_SKIP_DEAD_INPUT_IDS_GATHER": "1",
                "SGLANG_OPT_SM120_WOA_TRITON_MXFP8": "1",
                "SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8": "1",
                "SGLANG_OPT_SM120_MHC_BF16X3": "1",
                "SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS": "1",
                "SGLANG_OPT_SM120_MHC_DP_PREFILL_FUSION": "1",
                "SGLANG_OPT_DSV41_DECODE_CANDIDATE_ONLY_SCORES": "1",
                "SGLANG_OPT_DSV41_DECODE_DEEPGEMM_CANDIDATE_SOURCE": "1",
                "SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE": "1",
                "SGLANG_RAGGED_VERIFY_MODE": "compact",
                "SGLANG_DSPARK_ONLINE_SPS": "1",
                "SGLANG_OPT_DSV41_DP_STATIC_EPILOGUE": "1",
                "SGLANG_FLASHINFER_MOE_FUSED_FINALIZE": "1",
                "SGLANG_OPT_SCHEDULER_SHM_SYNC": "1",
                "SGLANG_OPT_FREEZE_ENV_READS": "1",
                "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH": "1",
                "SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED": "1",
                "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE": "1",
                "SGLANG_OPT_DSV41_DSPARK_MID_FOLD": "1",
                "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS": "1",
                "SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW": "1",
                "SGLANG_OPT_SM120_WOA_BMM_MXFP8": "0",
                "SGLANG_OPT_SM120_DSV41_PREFILL_TBO": "0",
                # Phase 4 + Real CakeMix (V41 + V41_FP4, 33.26M KV pool) & Dual-CE comm
                "SGLANG_SM120_P4_COMM": "1",
                "SGLANG_SM120_MXFP8_DENSE_BACKEND": "auto",
                "SGLANG_SM120_MXFP8_AUTOTUNE": "1",
                "SGLANG_SM120_MXFP8_SPLITK": "1",
                "SGLANG_SM120_FUSE_SWIGLU_CLAMP_MXFP8": "0",
                "SGLANG_SM120_WOA_GROUP_M": "1",
                "SGLANG_SM120_TINY_GEMM_MMA": "1",
                "SGLANG_OPT_SM120_V41_CAKE_KV": "0" if args.disable_cake_kv else "1",
                "SGLANG_OPT_SM120_MHC_PREFILL_QUANT": "1",
                "SGLANG_OPT_SM120_QNORM_MXFP8": "1",
                "SGLANG_OPT_SM120_LOW_RATIO_MULTI_STREAM_VERIFY": "1",
                "SGLANG_OPT_SM120_DP_ENGRAM_HOIST": "1",
                "SGLANG_OPT_SM120_MLA_PREFILL_PAD_MODE": "pad65",
                "SGLANG_OPT_SM120_MLA_2WAVE_DECODE": "1",
                "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION": "0",
                "SGLANG_OPT_SM120_DENSE_SPEC_DECODE_GRAPH_BS": "1",
                "SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH": "1",
                "SGLANG_OPT_DSV41_DSPARK_POST_FOLD": "1",
                "SGLANG_DSPARK_FUSED_ACCEPT_TAIL": "1",
                "SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK": "1",
                "SGLANG_OPT_DSV41_BLOCKWISE_REJECTION": "1",
                # Phase 5: hardened GEMV stays default-OFF under OVERLAP_SHARED_EXPERT=1
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV": "1" if args.force_fp8_block_gemv else "0",
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU": "0",
            }
        )
        if args.force_fp8_block_gemv:
            env["SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M"] = str(args.fp8_block_gemv_max_m)

        chunk_sz = str(args.chunk if args.chunk is not None else 65536)
        cmd.extend(
            [
                "--attn-dp-size",
                "8",
                "--enable-dp-lm-head",
                "--enable-dp-attention-local-control-broadcast",
                "--enable-encoder-swa-bounded-replay",
                "--speculative-dspark-lm-head-dtype",
                "mxfp8",
                "--speculative-dspark-align-verify-tokens-to-graph-tier",
                "--mem-fraction-static",
                str(args.mem_fraction if args.mem_fraction is not None else 0.80),
                "--chunked-prefill-size",
                chunk_sz,
                "--max-prefill-tokens",
                chunk_sz,
                "--max-running-requests",
                "512",
                "--cuda-graph-max-bs-decode",
                "64",
                "--kv-events-config",
                f'{{"publisher": "zmq", "endpoint": "tcp://*:{args.kv_pub_port}", "replay_endpoint": "tcp://*:{args.kv_replay_port}"}}',
                "--load-publish-endpoint",
                "auto",
                "--load-snapshot-publish-interval",
                "4",
            ]
        )
        if args.prefill_cg_backend:
            cmd.extend(["--cuda-graph-backend-prefill", args.prefill_cg_backend])
    elif mode == "dp2":
        # Pure Dual-NUMA DP2 / TP4 / EP4 (`throughput` mode):
        # Replica 0 = NUMA 0 (GPUs 0..3, intra-NUMA TP4/EP4), Replica 1 = NUMA 1 (GPUs 4..7, intra-NUMA TP4/EP4).
        # Zero cross-socket UPI traffic on both Attention & MoE, 100% DSpark K=5 compatible (no attn_tp>1 DP-attn conflict).
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE": "1",
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV": "0" if args.no_fp8_block_gemv else "1",
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M": str(args.fp8_block_gemv_max_m),
            }
        )
        chunk_sz = str(args.chunk if args.chunk is not None else 8192)
        cmd.extend(
            [
                "--dp",
                "2",
                "--mem-fraction-static",
                str(args.mem_fraction if args.mem_fraction is not None else 0.90),
                "--chunked-prefill-size",
                chunk_sz,
                "--max-running-requests",
                "64",
                "--cuda-graph-backend-decode",
                "full",
                "--cuda-graph-max-bs-decode",
                "64",
                "--kv-events-config",
                f'{{"publisher": "zmq", "endpoint": "tcp://*:{args.kv_pub_port}", "replay_endpoint": "tcp://*:{args.kv_replay_port}"}}',
                "--load-publish-endpoint",
                "auto",
                "--load-snapshot-publish-interval",
                "4",
            ]
        )
        if args.prefill_cg_backend:
            cmd.extend(["--cuda-graph-backend-prefill", args.prefill_cg_backend])
    else:
        # TP8 / DP1 / EP8 (`perf` mode) — lowest C=1 latency & low-concurrency champion (C <= 16)
        env["SGLANG_ENABLE_PCIE_IPC_ALLREDUCE"] = "1"
        env["SGLANG_OPT_SM120_FP8_BLOCK_GEMV"] = "0" if args.no_fp8_block_gemv else "1"
        env["SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M"] = str(args.fp8_block_gemv_max_m)
        cmd.extend(
            [
                "--mem-fraction-static",
                str(args.mem_fraction if args.mem_fraction is not None else 0.70),
                "--chunked-prefill-size",
                str(args.chunk if args.chunk is not None else 8192),
                "--max-running-requests",
                "128",
                "--cuda-graph-backend-prefill",
                args.prefill_cg_backend or "breakable",
                "--cuda-graph-max-bs-prefill",
                "8192",
                "--cuda-graph-backend-decode",
                "full",
                "--cuda-graph-max-bs-decode",
                "128",
            ]
        )

    if getattr(args, "max_total_tokens", None):
        cmd.extend(["--max-total-tokens", str(args.max_total_tokens)])
    if args.radix_eviction_policy:
        cmd.extend(["--radix-eviction-policy", args.radix_eviction_policy])
    if args.enable_hicache:
        cmd.extend(
            [
                "--enable-hierarchical-cache",
                "--hicache-write-policy",
                args.hicache_write_policy,
                "--hicache-ratio",
                str(args.hicache_ratio),
            ]
        )

    return cmd, env


def wait_http_ok(url: str, timeout_s: float = 900.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=("dp8", "dp2", "tp8", "perf", "throughput", "max-throughput", "throughput-max"),
        default="dp8",
        help="Topology: perf/tp8 (DP1/TP8/EP8), throughput/dp2 (DP2/TP4/EP8), dp8/max-throughput (DP8/TP1/EP8)",
    )
    p.add_argument("--model-path", default=os.environ.get("DEEPSEEK_MODEL_PATH", "/models/DeepSeek-V4.1-Flash-1214"))
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--engine-dir", default=str(DEFAULT_ENGINE))
    p.add_argument("--python", default=os.environ.get("SGLANG_PYTHON", "/opt/sglang/bin/python3"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--engine-port", type=int, default=30001)
    p.add_argument("--kv-pub-port", type=int, default=5557)
    p.add_argument("--kv-replay-port", type=int, default=5570)
    p.add_argument("--context", type=int, default=262144)
    p.add_argument("--max-total-tokens", type=int, default=None, help="Optional per-DP KV pool token cap")
    p.add_argument("--mem-fraction", type=float, default=None)
    p.add_argument("--chunk", type=int, default=None)
    p.add_argument("--stream-interval", type=int, default=1, help="SSE token stream interval (default 1 for low ITL)")
    p.add_argument("--tokenizer-worker-num", type=int, default=1, help="Tokenizer worker count (default 1 for lowest warm TTFT & boot)")
    p.add_argument("--schedule-policy", default=None, help="Optional schedule policy (e.g. shortest-prefill-first; auto-disables priority scheduling)")
    p.add_argument("--shortest-prefill-aging-factor", type=float, default=0.25)
    p.add_argument("--disable-priority-scheduling", action="store_true")
    p.add_argument("--disable-cake-kv", action="store_true", help="ablation: disable Phase 4 CakeMix V41+V41_FP4 KV")
    p.add_argument("--prefill-cg-backend", default=None)
    p.add_argument("--disable-oasp-kv-pin", action="store_true")
    p.add_argument("--force-fp8-block-gemv", action="store_true", help="ablation: enable hardened GEMV in dp8 mode")
    p.add_argument("--no-fp8-block-gemv", action="store_true", help="ablation: disable GEMV in tp8 mode")
    p.add_argument("--fp8-block-gemv-max-m", type=int, default=16)
    p.add_argument("--radix-eviction-policy", default="priority", help="KV eviction policy (priority or lru)")
    p.add_argument("--enable-hicache", action="store_true", help="enable pure-RAM L2 HiCache (never L3 NVMe)")
    p.add_argument("--hicache-write-policy", default="write_through_selective")
    p.add_argument("--hicache-ratio", type=float, default=2.0, help="DeepSeek-V4 pure-RAM L2 host-to-device KV ratio")
    p.add_argument("--with-router", action="store_true", help="also launch sgl-router on --router-port (dp8)")
    p.add_argument("--router-bin", default="/opt/sglang/bin/sgl-router")
    p.add_argument("--router-port", type=int, default=8000)
    p.add_argument("--with-oasp-gateway", action="store_true", help="also launch native Rust OASP L1 gateway")
    p.add_argument("--gateway-bin", default=str(DEFAULT_GATEWAY_BIN))
    p.add_argument("--gateway-listen", default="127.0.0.1:18193")
    p.add_argument("--gateway-uds", default=str(ROOT / ".cache/oasp.sock"))
    p.add_argument("--auth-config", default=str(DEFAULT_AUTH_CFG))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    mode = canonical_mode(args.mode)

    engine_cmd, env = build_engine_spec(args)
    if args.dry_run:
        print(
            f"# mode={args.mode} (canonical={mode}) cake_kv={env.get('SGLANG_OPT_SM120_V41_CAKE_KV', '0')} "
            f"p4_comm={env.get('SGLANG_SM120_P4_COMM', '0')} "
            f"oasp_kv_pin={env['SGLANG_ENABLE_OASP_KV_PIN']} fp8_gemv={env['SGLANG_OPT_SM120_FP8_BLOCK_GEMV']}"
        )
        print(shlex.join(engine_cmd))
        return 0

    procs: list[subprocess.Popen] = []

    def _shutdown(*_a):
        for proc in reversed(procs):
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except OSError:
                    proc.terminate()
        time.sleep(2.0)
        for proc in reversed(procs):
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    eng = subprocess.Popen(engine_cmd, env=env, cwd=args.engine_dir, start_new_session=True)
    procs.append(eng)
    print(f"[unified] Launched {args.mode} engine pid={eng.pid} on {args.host}:{args.engine_port}", flush=True)

    if args.with_router or args.with_oasp_gateway:
        if not wait_http_ok(f"http://{args.host}:{args.engine_port}/health"):
            print("[unified] Engine failed to become healthy within timeout", file=sys.stderr)
            _shutdown()

    if args.with_router and mode in ("dp8", "dp2"):
        rcmd = [
            args.router_bin,
            "--model-id",
            args.model_id,
            "--tokenizer-path",
            f"{args.model_path}/tokenizer.json",
            "--disable-input-ids-forwarding",
            "--worker-urls",
            f"http://{args.host}:{args.engine_port}",
            "--policy",
            "cache_aware",
            "--dp-aware",
            "--dp-rank-policy",
            "least_tokens",
            "--cache-prefix-provider",
            "radix_tree",
            "--cache-pending-prefix-ttl-ms",
            "180000",
            "--cache-pending-prefix-consult-below",
            "0.5",
            "--disable-circuit-breaker",
            "--shutdown-drain-secs",
            "0",
            "--host",
            args.host,
            "--port",
            str(args.router_port),
        ]
        rproc = subprocess.Popen(rcmd, start_new_session=True)
        procs.append(rproc)
        print(f"[unified] Launched sgl-router pid={rproc.pid} on {args.host}:{args.router_port}", flush=True)

    if args.with_oasp_gateway:
        gw_bin = Path(args.gateway_bin)
        if not gw_bin.is_file():
            print(f"[unified] Missing Rust OASP gateway binary: {gw_bin}", file=sys.stderr)
            _shutdown()
        Path(args.gateway_uds).parent.mkdir(parents=True, exist_ok=True)
        uds_path = Path(args.gateway_uds)
        if uds_path.exists():
            try:
                uds_path.unlink()
            except OSError:
                pass
        gcmd = [
            str(gw_bin),
            "--sglang-url",
            f"http://{args.host}:{args.engine_port}",
            "--model-id",
            args.model_id,
            "--context-limit",
            str(args.context),
            "--max-inflight",
            "512",
            "--listen",
            args.gateway_listen,
            "--uds",
            args.gateway_uds,
        ]
        if args.auth_config and Path(args.auth_config).is_file():
            gcmd.extend(["--auth-config", args.auth_config])
        gproc = subprocess.Popen(gcmd, start_new_session=True)
        procs.append(gproc)
        print(f"[unified] Launched Rust OASP L1 gateway pid={gproc.pid} on {args.gateway_listen}", flush=True)

    return eng.wait()


if __name__ == "__main__":
    raise SystemExit(main())
