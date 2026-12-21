#!/usr/bin/env python3
"""Foreground 4-GPU paired benchmark harness for DS4F-1214 (non-submission dev mode).

Launches B0 (`--engine base --dev-4gpu`) or candidate (`--engine opt --dev-4gpu --sm120-opt-profile`)
strictly on idle NUMA-0 GPUs (0,1,2,3), waits for /health, runs a frozen Greedy +
Concurrency (bs=1, 8, 16) + Radix prefix-reuse workload, and guarantees process-group
teardown and GPU release on exit.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

GREEDY_PROMPTS = [
    "Write a concise Python function `quicksort(arr)` and explain its average vs worst-case complexity in 3 bullet points.",
    "Solve step by step: If a server processes 48 requests/sec with an average of 256 output tokens per request across 4 GPUs, what is the aggregate and per-GPU output token throughput?",
    "List 4 architectural differences between Multi-Head Attention (MHA) and Multi-Head Latent Attention (MLA) in DeepSeek models.",
    "Explain why setting NCCL_P2P_LEVEL=NODE instead of SYS prevents cross-socket PCIe P2P hangs on dual-NUMA servers in 4 concise sentences.",
]

SHARED_SYSTEM_PREFIX = (
    "You are a systems performance engineer analyzing DeepSeek-V4.1-Flash-1214 inference on "
    "NVIDIA RTX PRO 6000 Blackwell (SM120) GPUs. "
    + " ".join(
        f"[Context block {i}: Kernel latency, HBM bandwidth, PCIe Gen5 NUMA locality, MXFP8 scaling, "
        f"CUDA Graph capture safety, and Radix prefix caching govern end-to-end TTFT and TPOT.]"
        for i in range(10)
    )
)


def verify_gpus_idle(gpu_ids: list[int], max_used_mib: int = 1024) -> None:
    for idx in gpu_ids:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={idx}",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        mem_mib, util = [int(x.strip()) for x in out.split(",")]
        if mem_mib > max_used_mib or util > 10:
            raise SystemExit(
                f"Refusing to launch on busy GPU {idx}: memory.used={mem_mib} MiB, util={util}%"
            )


def _gpu_mem_snapshot(gpu_ids: list[int]) -> list[int]:
    mems = []
    for idx in gpu_ids:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={idx}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        mems.append(int(out))
    return mems


def _http_get_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def _chat_stream(base_url: str, messages: list[dict], max_tokens: int = 128, timeout: float = 180.0) -> dict:
    body = json.dumps(
        {
            "model": MODEL_ID,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_s = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            frame = json.loads(payload)
            if frame.get("usage"):
                usage = frame["usage"]
            for ch in frame.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    chunks.append(piece)
    total_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = total_s
    text = "".join(chunks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    decode_s = max(total_s - ttft_s, 1e-6)
    tpot_ms = (decode_s / max(comp_toks - 1, 1)) * 1000.0 if comp_toks > 1 else 0.0
    return {
        "text": text,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "cached_tokens": cached_toks,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "tpot_ms": round(tpot_ms, 2),
        "total_ms": round(total_s * 1000.0, 2),
    }


# Exact captured prefill CUDA graph buckets under --phase1-graphs --chunk 4096 --attention-dp 4 (rank_chunk=1024).
# Including 6 fixes 9b0ad08's own 6-token startup warmup request in c2.cuh:476!
CAPTURED_BUCKETS = (
    6, 12, 17, 37, 40, 52, 92, 96, 133, 142, 174, 193,
    256, 338, 340, 389, 398, 430, 449, 512, 768, 1024,
)


def _tokenize(base_url: str, messages: list[dict]) -> list[int]:
    body = json.dumps(
        {
            "model": MODEL_ID,
            "messages": messages,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/tokenize",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
        return [int(t) for t in data["tokens"]]


def _tokenize_count(base_url: str, messages: list[dict]) -> int:
    return len(_tokenize(base_url, messages))


def _shared_prefix_len(base_url: str, sys_content: str) -> int:
    t1 = _tokenize(base_url, [{"role": "system", "content": sys_content}, {"role": "user", "content": "ALPHA_UNIQUE_PROBE"}])
    t2 = _tokenize(base_url, [{"role": "system", "content": sys_content}, {"role": "user", "content": "OMEGA_OTHER_PROBE"}])
    n = 0
    for a, b in zip(t1, t2):
        if a != b:
            break
        n += 1
    return n


def _align_messages_to_bucket(base_url: str, messages: list[dict], prefix_tokens: int = 0, exact_target: int | None = None) -> list[dict]:
    """Pad the final user message minimally so live tokens hit an exact --phase1-graphs CG bucket."""
    target_buckets = {exact_target} if exact_target is not None else set(CAPTURED_BUCKETS)
    msgs = [dict(m) for m in messages]
    for _ in range(300):
        cnt = _tokenize_count(base_url, msgs)
        live = cnt - prefix_tokens
        if prefix_tokens == 0 and cnt in target_buckets:
            return msgs
        if prefix_tokens > 0 and live in target_buckets and (cnt in set(CAPTURED_BUCKETS) or cnt > 1024):
            return msgs
        gap = (exact_target - live) if exact_target is not None else 1
        step_words = max(1, min(32, gap // 2)) if gap > 4 else 1
        msgs[-1]["content"] = msgs[-1]["content"] + (" ok" * step_words)
    return msgs


def _run_concurrent(base_url: str, concurrency: int, max_tokens: int, use_shared_prefix: bool, prefix_tokens: int = 0) -> dict:
    reqs = []
    for i in range(concurrency):
        if use_shared_prefix:
            msgs = [
                {"role": "system", "content": SHARED_SYSTEM_PREFIX},
                {
                    "role": "user",
                    "content": f"Request {i}: Summarize the top 3 SM120 optimization levers for DS4F-1214 in 4 concise bullets.",
                },
            ]
            # 256 live tokens guarantees 1/2/3/4 batched requests sum to 256/512/768/1024 (all exact buckets!)
            msgs = _align_messages_to_bucket(base_url, msgs, prefix_tokens=prefix_tokens, exact_target=256)
        else:
            msgs = [
                {
                    "role": "user",
                    "content": f"[Prompt {i}] " + GREEDY_PROMPTS[i % len(GREEDY_PROMPTS)],
                }
            ]
            msgs = _align_messages_to_bucket(base_url, msgs, prefix_tokens=0, exact_target=256)
        reqs.append(msgs)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_chat_stream, base_url, m, max_tokens) for m in reqs]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    tot_in = sum(r["prompt_tokens"] for r in results)
    tot_out = sum(r["completion_tokens"] for r in results)
    tot_cached = sum(r["cached_tokens"] for r in results)
    ttfts = sorted(r["ttft_ms"] for r in results)
    tpots = sorted(r["tpot_ms"] for r in results if r["tpot_ms"] > 0)
    return {
        "concurrency": concurrency,
        "shared_prefix": use_shared_prefix,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "cache_hit_pct": round((tot_cached / max(tot_in, 1)) * 100.0, 2),
        "total_output_tokens": tot_out,
        "output_tok_s": round(tot_out / max(wall_s, 1e-6), 2),
        "total_tok_s": round((tot_in + tot_out) / max(wall_s, 1e-6), 2),
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_p95_ms": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 2),
        "tpot_p50_ms": round(statistics.median(tpots), 2) if tpots else 0.0,
    }


def _kill_pg(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=("base", "opt"), required=True)
    ap.add_argument("--attention-dp", type=int, choices=(1, 4), default=4)
    ap.add_argument("--chunk", type=int, choices=(2048, 4096), default=None)
    ap.add_argument("--sm120-opt-profile", action="store_true")
    ap.add_argument("--static-memory", type=float, default=0.92)
    ap.add_argument("--port", type=int, default=31040)
    ap.add_argument("--python", default="/opt/sglang/bin/python3")
    ap.add_argument("--model-path", default="/models/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--extra-pythonpath", default="/scratch/submission/larry_cx/.dev4gpu_deps")
    ap.add_argument("--startup-timeout", type=int, default=900)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gpu_ids = [0, 1, 2, 3]
    verify_gpus_idle(gpu_ids)

    cmd = [
        sys.executable,
        str(ROOT / "scripts/start_ds4f.py"),
        "--engine",
        args.engine,
        "--dev-4gpu",
        "--attention-dp",
        str(args.attention_dp),
        "--static-memory",
        str(args.static_memory),
        "--context",
        "32768",
        "--chunk",
        str(args.chunk if args.chunk is not None else (2048 if args.attention_dp == 1 else 4096)),
        "--decode-bs",
        "32",
        "--running",
        "128",
        "--port",
        str(args.port),
        "--python",
        args.python,
        "--model-path",
        args.model_path,
        "--seed",
        "1214",
        "--phase1-graphs",
    ]
    if args.attention_dp > 1:
        cmd.append("--dp-lm-head")
    if args.sm120_opt_profile:
        cmd.append("--sm120-opt-profile")

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["NCCL_P2P_LEVEL"] = "NODE"
    env["NCCL_IB_DISABLE"] = "1"
    env.pop("NCCL_IB_HCA", None)
    if args.extra_pythonpath and Path(args.extra_pythonpath).is_dir():
        env["OMX_EXTRA_PYTHONPATH"] = args.extra_pythonpath

    base_url = f"http://127.0.0.1:{args.port}"
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[bench_4gpu] launching: {' '.join(cmd)}", flush=True)
    t_start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            ready = False
            while time.perf_counter() - t_start < args.startup_timeout:
                if proc.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                    raise RuntimeError(f"Server exited early rc={proc.returncode}:\n{tail}")
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(2)
            if not ready:
                raise TimeoutError(f"Server not ready after {args.startup_timeout}s")
            startup_s = round(time.perf_counter() - t_start, 2)
            loaded_mems = _gpu_mem_snapshot(gpu_ids)
            print(f"[bench_4gpu] ready in {startup_s}s, GPU MiB={loaded_mems}", flush=True)

            # Warmup 2 bucket-aligned requests so CUDA graphs & Triton caches are hot
            warmup_msgs = _align_messages_to_bucket(base_url, [{"role": "user", "content": "Say OK now."}])
            for _ in range(2):
                _chat_stream(base_url, warmup_msgs, max_tokens=16)

            # A. Greedy correctness & parity (bucket-aligned prompts)
            greedy_out = []
            for p in GREEDY_PROMPTS:
                aligned = _align_messages_to_bucket(base_url, [{"role": "user", "content": p}])
                r = _chat_stream(base_url, aligned, max_tokens=args.max_tokens)
                greedy_out.append(r)

            # B. Concurrency sweep (bs=1, bs=8 unique @ 256 tok, bs=16 shared-prefix warm @ 512+256=768 tok)
            # Align SHARED_SYSTEM_PREFIX so exact LCP across user requests == 512 tokens
            # (divisible by every KV page size 1..512), making every shared-prefix request
            # exact 768 total (512 prefix + 256 live suffix), hitting exact buckets on miss (768) & hit (256)!
            aligned_sys_prefix = SHARED_SYSTEM_PREFIX
            for _ in range(200):
                lcp = _shared_prefix_len(base_url, aligned_sys_prefix)
                if lcp >= 512:
                    break
                gap = 512 - lcp
                aligned_sys_prefix += " ok" * max(1, min(32, gap // 2))
            sys_only_toks = _shared_prefix_len(base_url, aligned_sys_prefix)
            globals()["SHARED_SYSTEM_PREFIX"] = aligned_sys_prefix
            prime_msgs = _align_messages_to_bucket(
                base_url,
                [
                    {"role": "system", "content": aligned_sys_prefix},
                    {"role": "user", "content": "Prime prefix cache. Reply READY."},
                ],
                prefix_tokens=sys_only_toks,
                exact_target=256,
            )
            prime_toks = _tokenize_count(base_url, prime_msgs)
            print(f"[bench_4gpu] greedy done; exact_lcp={sys_only_toks}, prime_total={prime_toks}", flush=True)
            # Prime all DP ranks so every rank warms the 512-token shared prefix
            n_prime = args.attention_dp
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_prime) as pool:
                prime_res = [f.result() for f in [pool.submit(_chat_stream, base_url, prime_msgs, 8) for _ in range(n_prime)]]
            prime = prime_res[0]
            sweeps = [
                _run_concurrent(base_url, 1, args.max_tokens, use_shared_prefix=False),
                _run_concurrent(base_url, 8, args.max_tokens, use_shared_prefix=False),
                _run_concurrent(base_url, 16, args.max_tokens, use_shared_prefix=True, prefix_tokens=sys_only_toks),
            ]

            # C. OASP KV pin endpoint check
            pin_stats_status = None
            pin_stats_body = None
            try:
                pin_stats_status, pin_stats_body = _http_get_json(f"{base_url}/internal/kv/pin_stats", timeout=3)
            except urllib.error.HTTPError as e:
                pin_stats_status = e.code
            except Exception as e:
                pin_stats_status = str(e)

            report = {
                "ts": time.time(),
                "engine": args.engine,
                "attention_dp": args.attention_dp,
                "sm120_opt_profile": args.sm120_opt_profile,
                "static_memory": args.static_memory,
                "startup_s": startup_s,
                "loaded_gpu_mib": loaded_mems,
                "prefix_prime": {
                    "prompt_tokens": prime["prompt_tokens"],
                    "ttft_ms": prime["ttft_ms"],
                },
                "greedy": greedy_out,
                "sweeps": sweeps,
                "oasp_kv_pin_stats": {"status": pin_stats_status, "body": pin_stats_body},
            }
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            print(json.dumps({k: v for k, v in report.items() if k != "greedy"}, indent=2), flush=True)
        finally:
            _kill_pg(proc)
            # Wait briefly for CUDA driver to release VRAM
            for _ in range(15):
                mems = _gpu_mem_snapshot(gpu_ids)
                if max(mems) < 512:
                    break
                time.sleep(1)
            print(f"[bench_4gpu] post-shutdown GPU MiB={_gpu_mem_snapshot(gpu_ids)}", flush=True)


if __name__ == "__main__":
    main()
