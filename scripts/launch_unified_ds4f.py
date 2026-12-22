#!/usr/bin/env python3
"""Unified 8xSM120 DS4F-1214 launcher (Default: Merged DP8+EP8 Champion + Full OASP L1).

Modes:
  --mode dp8  (default)  Unified DP8+EP8 champion: maolin Phase 3 zero-NCCL/DMA comm +
                         kamico fast-boot/control flags + official #53503/#55624 +
                         full OASP L1 physical KV pinning (35.3x warm_only, 1,988 tok/s C=128).
                         Optionally spawns sgl-router (:8000) and Rust OASP gateway (:18193).
  --mode tp8  (optional) Ultra-low-concurrency (C<=16) TP8+EP8 champion with maolin PR #1
                         SM120 small-M FP8 block GEMV (M<=16, 3.70ms C=1 TPOT, 440 tok/s C=16)
                         + 4+4 PCIe-IPC AllReduce + full OASP L1.

Hardware safety enforced unconditionally:
  - NCCL_P2P_LEVEL=NODE, NCCL_IB_DISABLE=1, unset NCCL_IB_HCA (blocks SYS hard-reboot).
  - Never combines --schedule-policy shortest-prefill-first with --enable-priority-scheduling.
  - Never enables SGLANG_OPT_SM120_WOA_TRITON_MXFP8 in TP8 mode.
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


def build_engine_spec(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    engine_dir = Path(args.engine_dir).resolve()
    model_path = Path(args.model_path).expanduser().resolve()

    env = os.environ.copy()
    # Mandatory SM120 dual-socket PCIe safety invariants
    env["NCCL_P2P_LEVEL"] = "NODE"
    env["NCCL_IB_DISABLE"] = "1"
    env.pop("NCCL_IB_HCA", None)
    env["NCCL_P2P_READ_ENABLE"] = "1"
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "32"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    py_path = str(engine_dir / "python")
    if env.get("OMX_EXTRA_PYTHONPATH"):
        py_path += os.pathsep + env["OMX_EXTRA_PYTHONPATH"]
    env["PYTHONPATH"] = py_path

    # Clear potentially stale trial vars first
    for k in (
        "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE",
        "SGLANG_OPT_SM120_WOA_TRITON_MXFP8",
        "SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8",
        "SGLANG_SHARED_EXPERT_TP1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL",
        "SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER",
        "SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK",
        "SGLANG_ENABLE_SM120_P2_COMM_RS",
        "SGLANG_ENABLE_HIERARCHICAL_NUMA_COMM",
        "SGLANG_HIERARCHICAL_NUMA_COMM_DMA",
        "SGLANG_HIERARCHICAL_NUMA_COMM_VARLEN_HIER_PREFILL",
        "SGLANG_HIERARCHICAL_NUMA_COMM_OVERLAP_SHARED_EXPERT",
        "SGLANG_OPT_SM120_FP8_BLOCK_GEMV",
        "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M",
    ):
        env.pop(k, None)

    # Universal SM120 optimizations (verified positive on both DP8 and TP8)
    env["SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK"] = "1"
    env["SGLANG_OPT_SM120_MHC_BF16X3"] = "1"
    env["SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS"] = "32"
    env["SGLANG_ENABLE_OASP_KV_PIN"] = "0" if args.disable_oasp_kv_pin else "1"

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
        "8",
        "--ep-size",
        "8",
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
        "--cuda-graph-backend-prefill",
        "breakable",
        "--cuda-graph-backend-decode",
        "full",
        "--disable-multimodal",
        "--language-model-only",
        "--stream-interval",
        "16",
        "--tokenizer-worker-num",
        "8",
        "--weight-loader-prefetch-checkpoints",
        "--enable-priority-scheduling",
        "--default-priority-value",
        "140",
        "--enable-cache-report",
        "--enable-metrics",
        "--reasoning-parser",
        "auto",
        "--tool-call-parser",
        "auto",
    ]

    if args.mode == "dp8":
        env.update(
            {
                "NCCL_MIN_NCHANNELS": "16",
                "HF_HUB_OFFLINE": "1",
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
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV": "1" if args.force_fp8_block_gemv else "0",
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
                "--enable-dynamic-chunking",
                "--max-running-requests",
                "512",
                "--cuda-graph-max-bs-decode",
                "64",
                "--kv-events-config",
                '{"publisher": "zmq", "endpoint": "tcp://*:5557", "replay_endpoint": "tcp://*:5570"}',
                "--load-publish-endpoint",
                "auto",
                "--load-snapshot-publish-interval",
                "4",
            ]
        )
    else:
        # TP8 low-concurrency champion (C <= 16): 4+4 PCIe-IPC AR + maolin PR #1 GEMV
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
                "--cuda-graph-max-bs-prefill",
                "8192",
                "--cuda-graph-max-bs-decode",
                "128",
            ]
        )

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
    p.add_argument("--mode", choices=("dp8", "tp8"), default="dp8", help="dp8 (default champion) or tp8 (C<=16)")
    p.add_argument("--model-path", default=os.environ.get("DEEPSEEK_MODEL_PATH", "/models/DeepSeek-V4.1-Flash-1214"))
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--engine-dir", default=str(DEFAULT_ENGINE))
    p.add_argument("--python", default=os.environ.get("SGLANG_PYTHON", "/opt/sglang/bin/python3"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--engine-port", type=int, default=30001)
    p.add_argument("--context", type=int, default=262144)
    p.add_argument("--mem-fraction", type=float, default=None)
    p.add_argument("--chunk", type=int, default=None)
    p.add_argument("--disable-oasp-kv-pin", action="store_true")
    p.add_argument("--force-fp8-block-gemv", action="store_true", help="ablation: enable PR #1 GEMV in dp8 mode")
    p.add_argument("--no-fp8-block-gemv", action="store_true", help="ablation: disable PR #1 GEMV in tp8 mode")
    p.add_argument("--fp8-block-gemv-max-m", type=int, default=16)
    p.add_argument("--radix-eviction-policy", default="priority", help="KV eviction policy (default: priority — 4.79x faster post-churn TTFT vs lru)")
    p.add_argument("--enable-hicache", action="store_true", help="enable pure-RAM L2 HiCache (never L3 NVMe)")
    p.add_argument("--hicache-write-policy", default="write_through_selective")
    p.add_argument("--hicache-ratio", type=float, default=2.0, help="DeepSeek-V4 pure-RAM L2 host-to-device KV ratio (2.0 = 2x HBM KV in RAM)")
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

    engine_cmd, env = build_engine_spec(args)
    if args.dry_run:
        print(f"# mode={args.mode} oasp_kv_pin={env['SGLANG_ENABLE_OASP_KV_PIN']} fp8_gemv={env['SGLANG_OPT_SM120_FP8_BLOCK_GEMV']}")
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

    if args.with_router and args.mode == "dp8":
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
        gcmd = [
            str(gw_bin),
            "--sglang-url",
            f"http://{args.host}:{args.engine_port}",
            "--model-id",
            args.model_id,
            "--context-limit",
            str(args.context),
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
