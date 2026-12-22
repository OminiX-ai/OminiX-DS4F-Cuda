#!/usr/bin/env python3
"""Strict 8-GPU foreground ablation harness: B0 vs opt-plain vs opt-sm120 (or single-flag).
Enforces all 8 GPUs (0..7) idle (<=512 MiB, <=5% util) before launch and after teardown.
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

GREEDY_PROMPTS = [
    "Write a concise Python function `quicksort(arr)` and explain its average vs worst-case complexity in 3 bullet points.",
    "Solve step by step: If a server processes 48 requests/sec with an average of 256 output tokens per request across 8 GPUs, what is the aggregate and per-GPU output token throughput?",
    "List 4 architectural differences between Multi-Head Attention (MHA) and Multi-Head Latent Attention (MLA) in DeepSeek models.",
    "Explain why setting NCCL_P2P_LEVEL=NODE instead of SYS prevents cross-socket PCIe P2P hangs on dual-NUMA servers in 4 concise sentences.",
    "Compute the exact value of (17 * 23) + (144 / 12) - 5^2 and show each arithmetic step clearly.",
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


def _chat_stream(base_url: str, messages: list[dict], max_tokens: int = 128, timeout: float = 180.0) -> dict:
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
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    chunks.append(piece)
    total_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = total_s
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ot = int(usage.get("completion_tokens") or 0)
    decode_s = max(total_s - ttft_s, 1e-6)
    tpot_ms = (decode_s / max(ot - 1, 1)) * 1000.0 if ot > 1 else 0.0
    return {
        "text": "".join(chunks),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "completion_tokens": ot,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "tpot_ms": round(tpot_ms, 2),
        "total_ms": round(total_s * 1000.0, 2),
    }


def _tokenize(base_url: str, messages: list[dict]) -> list[int]:
    body = json.dumps({
        "model": MODEL_ID,
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/tokenize", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return [int(t) for t in json.loads(r.read().decode())["tokens"]]


def _align_exact(base_url: str, messages: list[dict], target_live: int, prefix_tokens: int = 0) -> list[dict]:
    msgs = [dict(m) for m in messages]
    for _ in range(300):
        live = len(_tokenize(base_url, msgs)) - prefix_tokens
        if live == target_live:
            return msgs
        gap = target_live - live
        if gap <= 0:
            return msgs
        step = max(1, min(64, gap // 2)) if gap > 4 else 1
        msgs[-1]["content"] = msgs[-1]["content"] + (" ok" * step)
    return msgs


def _shared_prefix_len(base_url: str, sys_content: str) -> int:
    t1 = _tokenize(base_url, [{"role": "system", "content": sys_content}, {"role": "user", "content": "ALPHA_UNIQUE"}])
    t2 = _tokenize(base_url, [{"role": "system", "content": sys_content}, {"role": "user", "content": "OMEGA_OTHER"}])
    n = 0
    for a, b in zip(t1, t2):
        if a != b:
            break
        n += 1
    return n


def _run_batch(base_url: str, reqs: list[list[dict]], max_tokens: int, label: str) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(reqs)) as pool:
        results = [f.result() for f in [pool.submit(_chat_stream, base_url, m, max_tokens) for m in reqs]]
    wall_s = time.perf_counter() - t0
    tot_in = sum(r["prompt_tokens"] for r in results)
    tot_cached = sum(r["cached_tokens"] for r in results)
    tot_out = sum(r["completion_tokens"] for r in results)
    ttfts = sorted(r["ttft_ms"] for r in results)
    tpots = sorted(r["tpot_ms"] for r in results if r["tpot_ms"] > 0)
    out = {
        "label": label,
        "concurrency": len(reqs),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "cache_hit_pct": round(100.0 * tot_cached / max(1, tot_in), 2),
        "total_output_tokens": tot_out,
        "output_tok_s": round(tot_out / max(wall_s, 1e-6), 2),
        "total_tok_s": round((tot_in + tot_out) / max(wall_s, 1e-6), 2),
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_p95_ms": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 2),
        "tpot_p50_ms": round(statistics.median(tpots), 2) if tpots else 0.0,
    }
    print(
        f"  [{label}] wall={out['wall_s']}s | out_tok/s={out['output_tok_s']} | "
        f"TTFT p50={out['ttft_p50_ms']}ms p95={out['ttft_p95_ms']}ms | "
        f"TPOT p50={out['tpot_p50_ms']}ms | hit={out['cache_hit_pct']}%",
        flush=True,
    )
    return out


def _kill_pg(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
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
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass



def run_oasp_p2_live_probe(sglang_url: str) -> dict:
    import asyncio, tempfile
    sys.path.insert(0, str(ROOT / "scripts/sglang_opt"))
    from bench_oasp_vs_openai_8gpu import SimpleWS, OaspSession, make_unique_codebase_doc, fetch_kv_stats, wait_http_json, kill_proc_group

    tmp = tempfile.TemporaryDirectory(prefix="oasp_p2_probe_")
    auth_p = Path(tmp.name) / "auth.json"
    uds_p = Path(tmp.name) / "oasp.sock"
    auth_p.write_text(json.dumps([{"token": "p2tok", "principal": "p2agent", "max_priority": 200, "max_pinned_tokens": 262144}]))
    gw_bin = str(ROOT / "target/release/ominix-ds4f-cuda")
    gw = subprocess.Popen(
        [gw_bin, "--sglang-url", sglang_url, "--auth-config", str(auth_p), "--listen", "127.0.0.1:18195", "--uds", str(uds_p)],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
        wait_http_json("http://127.0.0.1:18195/readyz", timeout_s=20, proc=gw, name="OASP Gateway")
        async def _probe():
            ws = await SimpleWS.connect("ws://127.0.0.1:18195/v1/oasp/ws", auth_token="p2tok")
            s = OaspSession(ws)
            await s.hello()
            doc = make_unique_codebase_doc(f"p2warm_{int(time.time())}", 16000)
            items = [
                {"role": "system", "content": "You are a code auditor."},
                {"role": "user", "content": f"Shared context:\n{doc}"},
            ]
            # 1. Cold warm_only (max_new_tokens=0) + pin
            t0 = time.perf_counter()
            r1, _ = await s.rpc("ctx.fork", {"items": items, "warm": "eager", "pin": {"tier": "l1", "ttl_ms": 60000}})
            cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            st1 = fetch_kv_stats(sglang_url)
            await s.rpc("ctx.drop", {"ctx_id": r1["ctx_id"], "cascade": True})
            st_drop1 = fetch_kv_stats(sglang_url)

            # 2. Repeat warm on ALREADY-CACHED prefix -> fast-path (<10ms, zero prefill/decode!)
            t1 = time.perf_counter()
            r2, _ = await s.rpc("ctx.fork", {"items": items, "warm": "eager", "pin": {"tier": "l1", "ttl_ms": 60000}})
            fast_ms = round((time.perf_counter() - t1) * 1000.0, 2)
            st2 = fetch_kv_stats(sglang_url)

            # 3. pin_on_tool_calls_ttl_ms on a turn finishing with stop -> auto-releases parent pin!
            t_stop = await s.submit_and_stream({
                "model": MODEL_ID,
                "ctx_id": r2["ctx_id"],
                "delta": [{"role": "user", "content": "Reply with one word: DONE."}],
                "cache": {"read": True, "write": True, "pin_on_tool_calls_ttl_ms": 60000},
                "generation": {"max_output_tokens": 8, "temperature": 0.0, "reasoning_effort": "none"},
            })
            st_after_stop = fetch_kv_stats(sglang_url)
            await s.rpc("ctx.drop", {"ctx_id": r2["ctx_id"], "cascade": True})
            st_final = fetch_kv_stats(sglang_url)
            await ws.close()
            return {
                "cold_warm_ms": cold_ms,
                "cold_warm_fast_path": r1.get("warm_fast_path"),
                "cold_pinned_tokens": st1.get("pinned_tokens"),
                "cold_replicas_pinned": [(r.get("dp_idx"), r.get("pinned_contexts"), r.get("pinned_tokens")) for r in (st1.get("replicas") or []) if r.get("pinned_contexts")],
                "post_drop1_pins": st_drop1.get("active_pins"),
                "repeat_warm_ms": fast_ms,
                "repeat_warm_fast_path": r2.get("warm_fast_path"),
                "repeat_pinned_tokens": st2.get("pinned_tokens"),
                "fast_path_speedup_x": round(cold_ms / max(0.01, fast_ms), 1),
                "stop_turn_cache_hit_pct": t_stop.get("cache_hit_pct"),
                "after_stop_active_pins": st_after_stop.get("active_pins"),
                "final_active_pins": st_final.get("active_pins"),
            }
        res = asyncio.run(_probe())
        print(f"  [OASP #1/#2 live probe] {json.dumps(res)}", flush=True)
        return res
    finally:
        kill_proc_group(gw, "OASP Gateway", timeout=10)
        tmp.cleanup()

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--engine", choices=("base", "opt"), required=True)
    ap.add_argument("--sm120-opt-profile", action="store_true")
    ap.add_argument("--no-woa-mxfp8", action="store_true")
    ap.add_argument("--verify-oasp-p2", action="store_true")
    ap.add_argument("--skip-bs4-long", action="store_true")
    ap.add_argument("--p2p-read", action="store_true")
    ap.add_argument("--ipc", action="store_true")
    ap.add_argument("--attention-dp", type=int, default=1)
    ap.add_argument("--extra-env", action="append", default=[], help="KEY=VAL passed to SGLang")
    ap.add_argument("--engram-replication", choices=("per_node", "per_numa_vmm"), default=None)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--port", type=int, default=31020)
    ap.add_argument("--startup-timeout", type=int, default=1200)
    ap.add_argument("--cooldown-s", type=float, default=15.0)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    assert_all_8gpus_idle(f"{args.name} pre-start")

    cmd = [
        sys.executable,
        str(ROOT / "scripts/start_ds4f.py"),
        "--engine", args.engine,
        "--context", "32768",
        "--chunk", str(args.chunk),
        "--port", str(args.port),
        "--model-path", "/models/DeepSeek-V4.1-Flash-1214",
        "--python", "/opt/sglang/bin/python3",
        "--seed", "1214",
        "--phase1-graphs",
    ]
    if args.sm120_opt_profile:
        cmd.append("--sm120-opt-profile")
    if args.no_woa_mxfp8:
        cmd.append("--no-woa-mxfp8")
    if args.p2p_read:
        cmd.append("--p2p-read")
    if args.ipc:
        cmd.append("--ipc")
    if args.attention_dp > 1:
        cmd.extend(["--attention-dp", str(args.attention_dp), "--dp-lm-head"])
    if args.engram_replication:
        cmd.extend(["--engram-replication", args.engram_replication])

    env = os.environ.copy()
    env["NCCL_P2P_LEVEL"] = "NODE"
    env["NCCL_IB_DISABLE"] = "1"
    env.pop("NCCL_IB_HCA", None)
    if Path("/scratch/submission/larry_cx/.dev4gpu_deps").is_dir():
        env["OMX_EXTRA_PYTHONPATH"] = "/scratch/submission/larry_cx/.dev4gpu_deps"
    for kv in args.extra_env:
        k, v = kv.split("=", 1)
        env[k] = v

    base_url = f"http://127.0.0.1:{args.port}"
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_str = " ".join(cmd)
    print(f"\n=== [{args.name}] launching: {cmd_str} ===", flush=True)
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
                raise TimeoutError(f"[{args.name}] startup timed out after {args.startup_timeout}s")
            boot_s = round(time.perf_counter() - t0, 1)
            loaded_mems = [r[1] for r in query_8gpus()]
            log_txt = log_path.read_text(errors="replace")
            m_kv = re.search(r"max_total_num_tokens=(\d+)", log_txt)
            kv_cap = int(m_kv.group(1)) if m_kv else None
            print(f"[{args.name}] READY in {boot_s}s | VRAM={loaded_mems} MiB | kv_tokens={kv_cap}", flush=True)

            # Warmup
            _chat_stream(base_url, _align_exact(base_url, [{"role": "user", "content": "Say OK."}], target_live=12), max_tokens=8)

            # 1. Greedy parity (4 prompts)
            parity = []
            for i, p in enumerate(GREEDY_PROMPTS):
                msgs = _align_exact(base_url, [{"role": "user", "content": p}], target_live=256)
                r = _chat_stream(base_url, msgs, max_tokens=128)
                parity.append({"idx": i, "text": r["text"], "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"], "out": r["completion_tokens"]})

            # 2. bs=1 decode (256 in / 128 out, 3 repeats median)
            bs1_msg = _align_exact(base_url, [{"role": "user", "content": "[BS1_UNIQUE_A] " + GREEDY_PROMPTS[0]}], target_live=256)
            bs1 = _run_batch(base_url, [bs1_msg], max_tokens=128, label="bs1_256in_128out")

            # 3. prefix_prime (768 cold) -> align SHARED_SYSTEM_PREFIX to exact 512 LCP
            sys_prefix = SHARED_SYSTEM_PREFIX
            for _ in range(300):
                lcp = _shared_prefix_len(base_url, sys_prefix)
                if lcp >= 512:
                    break
                sys_prefix += " ok"
            lcp = _shared_prefix_len(base_url, sys_prefix)
            prime_msg = _align_exact(
                base_url,
                [{"role": "system", "content": sys_prefix}, {"role": "user", "content": "Prime prefix cache now."}],
                target_live=256,
                prefix_tokens=lcp,
            )
            prime = _chat_stream(base_url, prime_msg, max_tokens=16)
            print(f"  [prefix_prime] lcp={lcp} prompt={prime['prompt_tokens']} ttft={prime['ttft_ms']}ms", flush=True)

            # 4. bs=8 cold (256 each = 2048 total prefill, 128 out)
            bs8_reqs = [
                _align_exact(base_url, [{"role": "user", "content": f"[BS8_COLD_{i}] " + GREEDY_PROMPTS[i % 4]}], target_live=256)
                for i in range(8)
            ]
            bs8 = _run_batch(base_url, bs8_reqs, max_tokens=128, label="bs8_cold_2048in")

            # 5. bs=16 shared prefix (lcp + 256 unique each, 128 out)
            bs16_reqs = [
                _align_exact(
                    base_url,
                    [{"role": "system", "content": sys_prefix}, {"role": "user", "content": f"[BS16_SH_{i}] Summarize SM120 levers concisely."}],
                    target_live=256,
                    prefix_tokens=lcp,
                )
                for i in range(16)
            ]
            bs16 = _run_batch(base_url, bs16_reqs, max_tokens=128, label="bs16_shared_prefix")

            # 6. bs=4 long cold prefill (2048 each = 8192 total prefill, 32 out)
            if args.skip_bs4_long:
                bs4_long = {"skipped": True, "reason": "upstream B0 breakable_prefill_graph slice bug at 8192"}
            else:
                long_body = " ".join(f"token_block_{k:04d}_analysis" for k in range(320))
                bs4_long_reqs = [
                    _align_exact(base_url, [{"role": "user", "content": f"[LONG_{i}] {long_body} Summarize in one sentence."}], target_live=2048)
                    for i in range(4)
                ]
                bs4_long = _run_batch(base_url, bs4_long_reqs, max_tokens=32, label="bs4_long_8192in")

            oasp_p2 = run_oasp_p2_live_probe(base_url) if args.verify_oasp_p2 else None
            report = {
                "name": args.name,
                "engine": args.engine,
                "sm120_opt_profile": args.sm120_opt_profile,
                "boot_s": boot_s,
                "loaded_mems_mib": loaded_mems,
                "kv_tokens": kv_cap,
                "parity": parity,
                "bs1": bs1,
                "prefix_prime": {"lcp": lcp, "prompt_tokens": prime["prompt_tokens"], "ttft_ms": prime["ttft_ms"]},
                "bs8": bs8,
                "bs16": bs16,
                "bs4_long": bs4_long,
                "oasp_p2": oasp_p2,
            }
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2))
            print(f"[{args.name}] saved {out_p}", flush=True)
        finally:
            _kill_pg(proc)
            for _ in range(20):
                if all(r[1] <= 512 and r[2] <= 5 for r in query_8gpus()):
                    break
                time.sleep(1.0)
            assert_all_8gpus_idle(f"{args.name} post-teardown")
            if args.cooldown_s > 0:
                print(f"[GPU {args.name}] cooling down {args.cooldown_s:.0f}s...", flush=True)
                time.sleep(args.cooldown_s)


if __name__ == "__main__":
    main()
