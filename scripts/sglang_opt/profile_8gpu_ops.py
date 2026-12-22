#!/usr/bin/env python3
"""Phase 6 Step 3: 8-GPU Torch Profiler breakdown (NCCL / PCIe-IPC AR / MoE GEMM / MLA / mHC+Norm+Engram / Other)
at DS4F-1214 max context (262144) on opt (--sm120-opt-profile).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def query_8gpus() -> list[tuple[int, int, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    return [tuple(int(x.strip()) for x in l.split(",")[:3]) for l in out.strip().splitlines() if l.strip()]


def assert_all_8gpus_idle(label: str) -> None:
    rows = query_8gpus()
    busy = [r for r in rows if r[1] > 512 or r[2] > 5]
    if len(rows) != 8 or busy:
        raise RuntimeError(f"[{label}] 8-GPU idle gate failed: {rows}")
    print(f"[GPU {label}] 8/8 GPUs idle", flush=True)


def _post_json(url: str, body: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip().startswith("{") else {"status": r.status, "text": raw}


def classify_kernel(name: str) -> str:
    n = name.lower()
    if "nccl" in n:
        return "nccl_comm"
    if "pcie_ipc" in n or "allreduce" in n or "shm_pair" in n or "sparse_ipc" in n:
        return "pcie_ipc_comm"
    if any(k in n for k in ("moe", "fp4", "mxfp", "cutlass", "gemm", "nvjet", "cublas", "b12x", "wo_a", "grouped")):
        return "gemm_and_moe"
    if any(k in n for k in ("mla", "flash", "attn", "indexer", "rope", "compress", "kv_cache", "radix")):
        return "attention_mla_indexer"
    if any(k in n for k in ("mhc", "norm", "engram", "silu", "swiglu", "quant", "softmax", "topk", "gate")):
        return "mhc_norm_engram_act"
    return "other_elementwise_mem"


def parse_trace_dir(trace_dir: Path) -> dict:
    files = sorted(trace_dir.glob("*TP-0*.trace.json.gz")) or sorted(trace_dir.glob("*.trace.json.gz"))
    if not files:
        return {"error": f"no trace.json.gz found in {trace_dir}"}
    # Use TP-0 (rank 0) latest trace
    tf = files[-1]
    with gzip.open(tf, "rt", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])
    bucket_us: dict[str, float] = defaultdict(float)
    kernel_us: dict[str, float] = defaultdict(float)
    total_gpu_us = 0.0
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if "kernel" not in cat and "gpu_memcpy" not in cat and "gpu_memset" not in cat:
            continue
        dur = float(ev.get("dur", 0.0))
        if dur <= 0:
            continue
        name = str(ev.get("name", ""))
        b = classify_kernel(name)
        bucket_us[b] += dur
        kernel_us[name] += dur
        total_gpu_us += dur
    top_kernels = sorted(kernel_us.items(), key=lambda kv: kv[1], reverse=True)[:20]
    return {
        "trace_file": tf.name,
        "total_gpu_kernel_ms": round(total_gpu_us / 1000.0, 2),
        "buckets": {
            k: {"ms": round(v / 1000.0, 2), "pct": round(100.0 * v / max(total_gpu_us, 1e-6), 2)}
            for k, v in sorted(bucket_us.items(), key=lambda kv: kv[1], reverse=True)
        },
        "top20_kernels": [
            {"name": k[:120], "ms": round(v / 1000.0, 2), "pct": round(100.0 * v / max(total_gpu_us, 1e-6), 2)}
            for k, v in top_kernels
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=31035)
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cooldown-s", type=float, default=15.0)
    args = ap.parse_args()

    assert_all_8gpus_idle("profiler pre-start")
    prof_root = Path("/tmp/sglang_prof_8gpu_phase6")
    subprocess.run(["rm", "-rf", str(prof_root)], check=False)
    prof_root.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(ROOT / "scripts/start_ds4f.py"),
        "--engine", "opt",
        "--sm120-opt-profile",
        "--context", str(args.context),
        "--chunk", "8192",
        "--running", "128",
        "--decode-bs", "128",
        "--dspark", "5",
        "--port", str(args.port),
        "--model-path", "/models/DeepSeek-V4.1-Flash-1214",
        "--python", "/opt/sglang/bin/python3",
        "--seed", "1214",
    ]
    env = os.environ.copy()
    env["NCCL_P2P_LEVEL"] = "NODE"
    env["NCCL_IB_DISABLE"] = "1"
    env.pop("NCCL_IB_HCA", None)
    env["SGLANG_TORCH_PROFILER_DIR"] = str(prof_root)
    if Path("/scratch/submission/larry_cx/.dev4gpu_deps").is_dir():
        env["OMX_EXTRA_PYTHONPATH"] = "/scratch/submission/larry_cx/.dev4gpu_deps"

    base_url = f"http://127.0.0.1:{args.port}"
    log_p = prof_root / "server.log"
    proc = None
    with log_p.open("w") as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 1200:
                if proc.poll() is not None:
                    raise RuntimeError(log_p.read_text(errors="replace")[-3000:])
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                time.sleep(2)
            print(f"[profiler] SGLang ready in {time.perf_counter()-t0:.1f}s", flush=True)

            # Warmup
            _post_json(f"{base_url}/v1/chat/completions", {
                "model": MODEL_ID, "messages": [{"role": "user", "content": "Say OK."}],
                "max_tokens": 8, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
            })

            breakdown = {"hardware": "8x RTX PRO 6000 (TP8/EP8, --sm120-opt-profile, context=262144)", "profiles": {}}
            for label, bs in [("bs1", 1), ("bs16", 16), ("bs64", 64)]:
                sub_dir = prof_root / label
                sub_dir.mkdir(parents=True, exist_ok=True)
                _post_json(f"{base_url}/start_profile", {
                    "output_dir": str(sub_dir),
                    "num_steps": 12,
                    "activities": ["CUDA"],
                })
                with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
                    futs = [
                        ex.submit(_post_json, f"{base_url}/v1/chat/completions", {
                            "model": MODEL_ID,
                            "messages": [{"role": "user", "content": f"[PROF_{label}_{i}] Explain Blackwell SM120 PCIe Gen5 AllReduce in 4 concise sentences."}],
                            "max_tokens": 64,
                            "temperature": 0.0,
                            "chat_template_kwargs": {"enable_thinking": False},
                        })
                        for i in range(bs)
                    ]
                    for f in futs:
                        f.result()
                try:
                    _post_json(f"{base_url}/stop_profile", {})
                except Exception:
                    pass
                time.sleep(3)
                breakdown["profiles"][label] = parse_trace_dir(sub_dir)
                print(f"[profiler {label}] {json.dumps(breakdown['profiles'][label].get('buckets', {}))}", flush=True)

            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(breakdown, indent=2) + "\n")
            print(f"[profiler] saved {out_p}", flush=True)
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            subprocess.run(["pkill", "-9", "-f", "sglang.launch_server"], check=False)
            subprocess.run(["pkill", "-9", "-f", "sglang::scheduler"], check=False)
            for _ in range(25):
                if all(r[1] <= 512 and r[2] <= 5 for r in query_8gpus()):
                    break
                time.sleep(1.0)
            assert_all_8gpus_idle("profiler post-teardown")
            if args.cooldown_s > 0:
                print(f"[GPU profiler] cooling down {args.cooldown_s:.0f}s...", flush=True)
                time.sleep(args.cooldown_s)


if __name__ == "__main__":
    main()
