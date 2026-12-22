#!/usr/bin/env python3
"""Phase 6 Step 2: 8-GPU Max-Context (262144) High-Concurrency (bs=1,16,32,64,128)
& TP8 vs DP8 Crossover Benchmark (identical max DS4F-1214 config on B0 and opt).
Strictly enforces 8/8 GPU idle gate before start and after teardown.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

SHARED_SYSTEM_PREFIX = (
    "You are a senior CUDA systems engineer analyzing DeepSeek-V4.1-Flash-1214 inference on "
    "8x NVIDIA RTX PRO 6000 Blackwell Max-Q (SM120) GPUs at 262144 max context. "
    + " ".join(
        f"[Block {i}: PCIe Gen5 Dual-NUMA 4+4 IPC, MXFP4 MoE experts, MXFP8 activation gather, "
        f"CUDA Driver VMM 2MB Engram huge pages, and DSpark K=5 speculative decoding.]"
        for i in range(12)
    )
)


def query_8gpus() -> list[tuple[int, int, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3:
            rows.append((int(p[0]), int(p[1]), int(p[2])))
    return rows


def assert_all_8gpus_idle(label: str, max_mib: int = 512, max_util: int = 5) -> None:
    rows = query_8gpus()
    if len(rows) != 8:
        raise RuntimeError(f"[{label}] Expected 8 GPUs, found {len(rows)}: {rows}")
    busy = [r for r in rows if r[1] > max_mib or r[2] > max_util]
    if busy:
        raise RuntimeError(f"[{label}] Refusing to run: GPUs not idle: {busy}")
    print(f"[GPU {label}] 8/8 GPUs idle (max {max(r[1] for r in rows)} MiB, max {max(r[2] for r in rows)}% util)", flush=True)



def _tokenize_len(base_url: str, messages: list[dict]) -> int:
    body = json.dumps({
        "model": MODEL_ID,
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/tokenize", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(json.loads(r.read().decode())["count"])


def _align_exact(base_url: str, messages: list[dict], target_live: int, prefix_tokens: int = 0) -> list[dict]:
    msgs = [dict(m) for m in messages]
    cur = _tokenize_len(base_url, msgs) - prefix_tokens
    if cur < target_live:
        msgs[-1]["content"] += " " + " ".join(["ok"] * (target_live - cur))
    while True:
        cur = _tokenize_len(base_url, msgs) - prefix_tokens
        if cur == target_live:
            return msgs
        if cur < target_live:
            msgs[-1]["content"] += " ok"
        else:
            words = msgs[-1]["content"].split()
            msgs[-1]["content"] = " ".join(words[:-max(1, cur - target_live)])


def _shared_prefix_len(base_url: str, sys_text: str) -> int:
    def _toks(u: str) -> list[int]:
        body = json.dumps({
            "model": MODEL_ID,
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": u}],
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")
        req = urllib.request.Request(f"{base_url}/tokenize", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())["tokens"]
    a, b = _toks("ALPHA_ONE"), _toks("BETA_TWO")
    n = 0
    for x, y in zip(a, b):
        if x == y:
            n += 1
        else:
            break
    return n

def _chat_stream(base_url: str, messages: list[dict], max_tokens: int = 128, timeout: float = 300.0) -> dict:
    body = json.dumps({
        "model": MODEL_ID,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    ttft_s = None
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and ttft_s is None:
                    ttft_s = time.perf_counter() - t0
    wall_s = time.perf_counter() - t0
    ttft_s = ttft_s if ttft_s is not None else wall_s
    pt = int((usage or {}).get("prompt_tokens", 0))
    ct = int((usage or {}).get("completion_tokens", 0))
    cached = int(((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    decode_s = max(wall_s - ttft_s, 1e-6)
    tpot_ms = (decode_s / max(ct - 1, 1)) * 1000.0 if ct > 1 else 0.0
    return {
        "wall_s": wall_s,
        "ttft_ms": ttft_s * 1000.0,
        "tpot_ms": tpot_ms,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
    }


def _run_batch(base_url: str, reqs: list[list[dict]], max_tokens: int, label: str) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(reqs)) as ex:
        futs = [ex.submit(_chat_stream, base_url, m, max_tokens) for m in reqs]
        rows = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    ttfts = sorted(r["ttft_ms"] for r in rows)
    tpots = sorted(r["tpot_ms"] for r in rows)
    tot_in = sum(r["prompt_tokens"] for r in rows)
    tot_cached = sum(r["cached_tokens"] for r in rows)
    tot_out = sum(r["completion_tokens"] for r in rows)
    p95_idx = min(len(ttfts) - 1, int(0.95 * len(ttfts)))
    res = {
        "label": label,
        "concurrency": len(reqs),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "cache_hit_pct": round(100.0 * tot_cached / max(tot_in, 1), 2),
        "total_output_tokens": tot_out,
        "output_tok_s": round(tot_out / max(wall_s, 1e-6), 2),
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_p95_ms": round(ttfts[p95_idx], 2),
        "tpot_p50_ms": round(statistics.median(tpots), 2),
        "tpot_p95_ms": round(tpots[p95_idx], 2),
    }
    print(
        f"  [{label}] C={len(reqs)} wall={res['wall_s']}s | out_tok/s={res['output_tok_s']} | "
        f"TTFT p50={res['ttft_p50_ms']}ms p95={res['ttft_p95_ms']}ms | "
        f"TPOT p50={res['tpot_p50_ms']}ms | hit={res['cache_hit_pct']}%",
        flush=True,
    )
    return res


def _kill_pg(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    subprocess.run(["pkill", "-9", "-f", "sglang.launch_server"], check=False)
    subprocess.run(["pkill", "-9", "-f", "sglang::scheduler"], check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--engine", choices=("base", "opt"), required=True)
    ap.add_argument("--sm120-opt-profile", action="store_true")
    ap.add_argument("--attention-dp", type=int, choices=(1, 8), default=1)
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--running", type=int, default=128)
    ap.add_argument("--decode-bs", type=int, default=128)
    ap.add_argument("--batches", default="1,16,32,64,128")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--port", type=int, default=31030)
    ap.add_argument("--startup-timeout", type=int, default=1200)
    ap.add_argument("--cooldown-s", type=float, default=15.0, help="mandatory thermal/PCIe cooldown after 8-GPU teardown")
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    assert_all_8gpus_idle(f"{args.name} pre-start")

    cmd = [
        sys.executable,
        str(ROOT / "scripts/start_ds4f.py"),
        "--engine", args.engine,
        "--context", str(args.context),
        "--chunk", str(args.chunk),
        "--running", str(args.running),
        "--decode-bs", str(args.decode_bs),
        "--dspark", "5",
        "--port", str(args.port),
        "--model-path", "/models/DeepSeek-V4.1-Flash-1214",
        "--python", "/opt/sglang/bin/python3",
        "--seed", "1214",
        "--phase1-graphs",
    ]
    if args.sm120_opt_profile:
        cmd.append("--sm120-opt-profile")
    if args.attention_dp > 1:
        cmd.extend(["--attention-dp", str(args.attention_dp), "--dp-lm-head"])

    env = os.environ.copy()
    env["NCCL_P2P_LEVEL"] = "NODE"
    env["NCCL_IB_DISABLE"] = "1"
    env.pop("NCCL_IB_HCA", None)
    if Path("/scratch/submission/larry_cx/.dev4gpu_deps").is_dir():
        env["OMX_EXTRA_PYTHONPATH"] = "/scratch/submission/larry_cx/.dev4gpu_deps"

    base_url = f"http://127.0.0.1:{args.port}"
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [{args.name}] launching (MAX CONTEXT {args.context}): {' '.join(cmd)} ===", flush=True)
    t0 = time.perf_counter()
    proc = None
    with log_path.open("w") as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ready = False
            while time.perf_counter() - t0 < args.startup_timeout:
                if proc.poll() is not None:
                    raise RuntimeError(f"[{args.name}] exited rc={proc.returncode}:\n" + log_path.read_text(errors="replace")[-3000:])
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(2)
            if not ready:
                raise TimeoutError(f"[{args.name}] timed out after {args.startup_timeout}s")
            boot_s = round(time.perf_counter() - t0, 1)
            loaded_mems = [r[1] for r in query_8gpus()]
            log_txt = log_path.read_text(errors="replace")
            m_kv = re.search(r"max_total_num_tokens=(\d+)", log_txt)
            kv_cap = int(m_kv.group(1)) if m_kv else None
            print(f"[{args.name}] READY in {boot_s}s | VRAM={loaded_mems} MiB | kv_tokens={kv_cap}", flush=True)

            # Exact bucket-aligned warmup + shared 512-tok prefix prime (safe for upstream B0 breakable CG)
            _chat_stream(base_url, _align_exact(base_url, [{"role": "user", "content": "Say OK."}], target_live=12), max_tokens=8)
            sys_prefix = SHARED_SYSTEM_PREFIX
            for _ in range(300):
                lcp = _shared_prefix_len(base_url, sys_prefix)
                if lcp >= 512:
                    break
                sys_prefix += " ok"
            lcp = _shared_prefix_len(base_url, sys_prefix)
            prime_msg = _align_exact(
                base_url,
                [{"role": "system", "content": sys_prefix}, {"role": "user", "content": "Prime shared prefix."}],
                target_live=256,
                prefix_tokens=lcp,
            )
            # Prime 8 times if DP8 so every DP replica has the shared prefix warm
            for _ in range(args.attention_dp):
                _chat_stream(base_url, prime_msg, max_tokens=8)

            results = {}
            for bs in [int(x) for x in args.batches.split(",") if x.strip()]:
                # Exact 256-tok suffix per request (divisible by chunk=8192 & exact prefill graph bucket!)
                reqs = [
                    _align_exact(
                        base_url,
                        [
                            {"role": "system", "content": sys_prefix},
                            {"role": "user", "content": f"[HC_BS{bs}_REQ{i}] Analyze SM120 bottleneck #{i} for batch size {bs} concisely."},
                        ],
                        target_live=256,
                        prefix_tokens=lcp,
                    )
                    for i in range(bs)
                ]
                results[f"bs{bs}"] = _run_batch(base_url, reqs, args.max_tokens, f"bs{bs}_shared")

            # Exact 16384-tok long-context request (2 x 8192 exact chunks) to verify 262K max context health
            long_seed = " ".join(f"ctx_block_{k:04d}_sm120" for k in range(2500))
            m16k = _align_exact(base_url, [{"role": "user", "content": f"{long_seed} Summarize in one sentence."}], target_live=16384)
            r16k = _chat_stream(base_url, m16k, max_tokens=32)
            print(f"  [long_16k] prompt={r16k['prompt_tokens']} TTFT={r16k['ttft_ms']:.1f}ms TPOT={r16k['tpot_ms']:.2f}ms", flush=True)

            report = {
                "name": args.name,
                "engine": args.engine,
                "sm120_opt_profile": args.sm120_opt_profile,
                "attention_dp": args.attention_dp,
                "config": {
                    "context_length": args.context,
                    "chunked_prefill_size": args.chunk,
                    "max_running_requests": args.running,
                    "cuda_graph_max_bs_decode": args.decode_bs,
                    "dspark_block_size": 5,
                },
                "boot_s": boot_s,
                "loaded_mems_mib": loaded_mems,
                "kv_tokens": kv_cap,
                "batches": results,
                "long_16k": {k: round(v, 2) if isinstance(v, float) else v for k, v in r16k.items()},
            }
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2) + "\n")
            print(f"[{args.name}] saved {out_p}", flush=True)
        finally:
            _kill_pg(proc)
            for _ in range(25):
                if all(r[1] <= 512 and r[2] <= 5 for r in query_8gpus()):
                    break
                time.sleep(1.0)
            assert_all_8gpus_idle(f"{args.name} post-teardown")
            if args.cooldown_s > 0:
                print(f"[GPU {args.name}] cooling down {args.cooldown_s:.0f}s before next 8-GPU launch...", flush=True)
                time.sleep(args.cooldown_s)


if __name__ == "__main__":
    main()
