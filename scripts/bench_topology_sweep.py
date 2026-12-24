#!/usr/bin/env python3
"""Ascend-aligned multi-topology concurrency sweep: OpenAI HTTP vs Native OASP WS.

Mirrors `OminiX-DS4F-Ascend`'s `dsv41-bench --shared --concurrencies 1,4,8,16,32,64`
and cold `C=1,8` sweeps (~3K prompt tokens, 256 output tokens, temperature=0.0),
measuring both traditional OpenAI HTTP (`/v1/chat/completions`) and Native OASP WS
(`/v1/oasp/ws` with dynamic Fits-First multi-rank DP routing) on the exact same
live 8-GPU topology (`perf` DP1/TP8/EP8, `throughput` DP2/TP4/EP8, or `dp8` DP8/TP1/EP8).

Requires Python 3.9+ stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from bench_oasp_kv_pressure import (  # noqa: E402
    OaspAgentSession,
    TurnMetrics,
    make_code_blob,
    openai_stream_turn,
)


def make_shared_system_prompt(approx_tokens: int) -> str:
    return make_code_blob("shared_bench_repo_v1", approx_tokens)


def run_openai_point(
    http_base: str,
    model: str,
    concurrency: int,
    shared: bool,
    shared_sys: str,
    prompt_tokens: int,
    max_tokens: int,
    reasoning_effort: str,
    tag: str,
) -> Dict[str, Any]:
    # Warm shared prefix once before timed sweep (matches Ascend `dsv41-bench --shared`)
    if shared:
        openai_stream_turn(
            http_base,
            model,
            [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"Warmup ping {tag}. Reply ok."},
            ],
            max_tokens=8,
            reasoning_effort=reasoning_effort,
        )

    t0 = time.perf_counter()

    def _one(idx: int) -> TurnMetrics:
        sys_text = shared_sys if shared else make_code_blob(f"cold_{tag}_{idx}", prompt_tokens)
        msgs = [
            {"role": "system", "content": sys_text},
            {
                "role": "user",
                "content": f"Request {tag}_{idx}: Explain how shard slot calculation and pinned_epoch work in 6 detailed bullet points.",
            },
        ]
        try:
            _, tm = openai_stream_turn(
                http_base, model, msgs, max_tokens=max_tokens, reasoning_effort=reasoning_effort
            )
            tm.agent_id = idx
            return tm
        except Exception as e:
            return TurnMetrics(idx, 0, 0, 0, 0, 0, 0, 0, error=str(e))

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(_one, range(concurrency)))
    wall_s = time.perf_counter() - t0
    return summarize_point("openai", concurrency, shared, results, wall_s)


def run_oasp_point(
    oasp_ws: str,
    auth_token: str,
    model: str,
    concurrency: int,
    shared: bool,
    shared_sys: str,
    prompt_tokens: int,
    max_tokens: int,
    reasoning_effort: str,
    tag: str,
) -> Dict[str, Any]:
    sessions = [
        OaspAgentSession(oasp_ws, model, i, auth_token=auth_token)
        for i in range(concurrency)
    ]
    try:
        # For shared prefix mode, establish each session's context via turn 0 warmup (1 token),
        # then measure steady-state delta-only turn 1 (representing real multi-turn OASP agent serving).
        if shared:
            def _warm(idx: int) -> None:
                sessions[idx].submit_turn(
                    instructions=shared_sys,
                    user_text=f"Init session {tag}_{idx}. Reply ok.",
                    max_tokens=4,
                    reasoning_effort=reasoning_effort,
                    pin_ttl_ms=60_000,
                    turn_idx=0,
                )

            with ThreadPoolExecutor(max_workers=min(concurrency, 16)) as ex:
                list(ex.map(_warm, range(concurrency)))

        t0 = time.perf_counter()

        def _one(idx: int) -> TurnMetrics:
            try:
                instr = None if shared else make_code_blob(f"oasp_cold_{tag}_{idx}", prompt_tokens)
                return sessions[idx].submit_turn(
                    instructions=instr,
                    user_text=f"Request {tag}_{idx}: Explain how shard slot calculation and pinned_epoch work in 6 detailed bullet points.",
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    pin_ttl_ms=60_000,
                    turn_idx=1 if shared else 0,
                )
            except Exception as e:
                return TurnMetrics(idx, 0, 0, 0, 0, 0, 0, 0, error=str(e))

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            results = list(ex.map(_one, range(concurrency)))
        wall_s = time.perf_counter() - t0
        return summarize_point("oasp", concurrency, shared, results, wall_s)
    finally:
        for s in sessions:
            s.drop_all()
            s.close()


def summarize_point(
    transport: str,
    concurrency: int,
    shared: bool,
    results: List[TurnMetrics],
    wall_s: float,
) -> Dict[str, Any]:
    ok = [r for r in results if r.error is None]
    errs = [r.error for r in results if r.error is not None]
    if not ok:
        return {
            "transport": transport,
            "concurrency": concurrency,
            "shared": shared,
            "ok": 0,
            "errors": len(errs),
            "sample_error": errs[0] if errs else "",
        }
    ttfts = sorted(r.ttft_ms for r in ok)
    totals = sorted(r.total_ms for r in ok)
    out_sum = sum(r.output_tokens for r in ok)
    in_sum = sum(r.prompt_tokens for r in ok)
    cached_sum = sum(r.cached_tokens for r in ok)
    tx_sum = sum(r.wire_tx_bytes for r in ok)
    p95_idx = min(len(ttfts) - 1, max(0, int(len(ttfts) * 0.95)))
    total_tps = out_sum / max(0.001, wall_s)
    per_user_tps = statistics.mean(
        r.output_tokens / max(0.001, (r.total_ms - r.ttft_ms) / 1000.0)
        if r.total_ms > r.ttft_ms and r.output_tokens > 1
        else r.output_tokens / max(0.001, r.total_ms / 1000.0)
        for r in ok
    )
    dp_counts: Dict[str, int] = {}
    for r in ok:
        if r.dp_rank is not None:
            k = f"dp{r.dp_rank}"
            dp_counts[k] = dp_counts.get(k, 0) + 1
    return {
        "transport": transport,
        "concurrency": concurrency,
        "shared": shared,
        "ok": len(ok),
        "errors": len(errs),
        "wall_s": round(wall_s, 3),
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_p95_ms": round(ttfts[p95_idx], 2),
        "turn_p50_ms": round(statistics.median(totals), 2),
        "output_tok_s": round(total_tps, 2),
        "per_user_tok_s": round(per_user_tps, 2),
        "avg_prompt_tokens": round(in_sum / len(ok), 1),
        "avg_output_tokens": round(out_sum / len(ok), 1),
        "cache_hit_pct": round(100.0 * cached_sum / max(1, in_sum), 2),
        "wire_tx_kb": round(tx_sum / 1024.0, 2),
        "dp_distribution": dp_counts,
        "distinct_dp_ranks": len(dp_counts),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topology", required=True, help="Label: perf | throughput | dp8")
    p.add_argument("--http-base", default="http://127.0.0.1:8000")
    p.add_argument("--oasp-ws", default="ws://127.0.0.1:18193/v1/oasp/ws")
    p.add_argument("--auth-token", default=os.environ.get("OASP_AUTH_TOKEN", "dev-local-token"))
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--shared-concurrencies", default="1,4,8,16,32,64")
    p.add_argument("--cold-concurrencies", default="1,8")
    p.add_argument("--prompt-tokens", type=int, default=2956)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--reasoning-effort", default="none")
    p.add_argument("--output-json", required=True)
    args = p.parse_args()

    shared_cs = [int(x) for x in args.shared_concurrencies.split(",") if x.strip()]
    cold_cs = [int(x) for x in args.cold_concurrencies.split(",") if x.strip()]
    shared_sys = make_shared_system_prompt(args.prompt_tokens)
    run_id = int(time.time())

    points: List[Dict[str, Any]] = []
    print(f"=== Topology Sweep: {args.topology} (prompt~{args.prompt_tokens}, max_out={args.max_tokens}) ===", flush=True)

    for c in shared_cs:
        oa = run_openai_point(
            args.http_base, args.model, c, True, shared_sys, args.prompt_tokens, args.max_tokens, args.reasoning_effort, f"s{run_id}_c{c}"
        )
        points.append(oa)
        print(
            f"  [shared C={c:>2}] OpenAI: {oa.get('output_tok_s',0):7.1f} tok/s "
            f"(per-user {oa.get('per_user_tok_s',0):5.1f}) TTFT={oa.get('ttft_p50_ms',0):6.1f}ms "
            f"hit={oa.get('cache_hit_pct',0):5.1f}% wire={oa.get('wire_tx_kb',0):6.1f}KB err={oa.get('errors',0)}",
            flush=True,
        )
        oasp = run_oasp_point(
            args.oasp_ws, args.auth_token, args.model, c, True, shared_sys, args.prompt_tokens, args.max_tokens, args.reasoning_effort, f"s{run_id}_c{c}"
        )
        points.append(oasp)
        print(
            f"  [shared C={c:>2}] OASP  : {oasp.get('output_tok_s',0):7.1f} tok/s "
            f"(per-user {oasp.get('per_user_tok_s',0):5.1f}) TTFT={oasp.get('ttft_p50_ms',0):6.1f}ms "
            f"hit={oasp.get('cache_hit_pct',0):5.1f}% wire={oasp.get('wire_tx_kb',0):6.1f}KB "
            f"dps={oasp.get('distinct_dp_ranks',0)} {oasp.get('dp_distribution',{})} err={oasp.get('errors',0)}",
            flush=True,
        )

    for c in cold_cs:
        oa = run_openai_point(
            args.http_base, args.model, c, False, shared_sys, args.prompt_tokens, args.max_tokens, args.reasoning_effort, f"cold{run_id}_c{c}"
        )
        points.append(oa)
        print(
            f"  [cold   C={c:>2}] OpenAI: {oa.get('output_tok_s',0):7.1f} tok/s "
            f"TTFT={oa.get('ttft_p50_ms',0):6.1f}ms hit={oa.get('cache_hit_pct',0):5.1f}% err={oa.get('errors',0)}",
            flush=True,
        )
        oasp = run_oasp_point(
            args.oasp_ws, args.auth_token, args.model, c, False, shared_sys, args.prompt_tokens, args.max_tokens, args.reasoning_effort, f"cold{run_id}_c{c}"
        )
        points.append(oasp)
        print(
            f"  [cold   C={c:>2}] OASP  : {oasp.get('output_tok_s',0):7.1f} tok/s "
            f"TTFT={oasp.get('ttft_p50_ms',0):6.1f}ms hit={oasp.get('cache_hit_pct',0):5.1f}% "
            f"dps={oasp.get('distinct_dp_ranks',0)} err={oasp.get('errors',0)}",
            flush=True,
        )

    out = {
        "topology": args.topology,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": vars(args),
        "points": points,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved topology sweep -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
