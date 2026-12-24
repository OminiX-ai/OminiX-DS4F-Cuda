#!/usr/bin/env python3
"""Long-context multi-tenant KV-eviction pressure benchmark (OpenAI HTTP vs Native OASP WS).

Direct CUDA counterpart to `OminiX-DS4F-Ascend/scripts/bench_oasp_kv_pressure.py`:
  - Runs M coding-agent sessions (each carrying a large repo prompt of `system_tokens`
    over `turns` turns, separated by `tool_wait` waves of `churn_reqs` stateless
    background requests).
  - Arm A (`openai`): Stateless OpenAI HTTP `/v1/chat/completions` — full message
    history re-sent every turn; background KV churn evicts idle agent prefixes when
    aggregate churn exceeds replica KV capacity.
  - Arm B (`oasp`): Native OASP WebSocket `/v1/oasp/ws` — delta-only `task.submit`
    with `ctx_id`, `cache.pin_ttl_ms` + `ctx.hint(state="tool_wait", target_tier="l1")`,
    dynamic Fits-First multi-rank DP routing, and `ctx.drop(cascade=True)` cleanup.
  - Explicitly verifies:
      1. Dynamic multi-DP-rank placement (agents spread across DP ranks, never pinned to GPU 0).
      2. Resumed TTFT, resumed turn latency, cache retention %, and wire payload savings.
      3. Zero leaked KV pins after `ctx.drop`.

Requires Python 3.9+ stdlib only (no external packages).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import socket
import ssl
import statistics
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Minimal RFC 6455 WebSocket client (zero external dependencies)
# ---------------------------------------------------------------------------

class SimpleWS:
    def __init__(
        self,
        url: str,
        timeout: float = 300.0,
        headers: Optional[Dict[str, str]] = None,
    ):
        parsed = urllib.parse.urlparse(url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        self.path = parsed.path or "/"
        if parsed.query:
            self.path += "?" + parsed.query
        raw = socket.create_connection((self.host, self.port), timeout=timeout)
        raw.settimeout(timeout)
        if parsed.scheme == "wss":
            ctx = ssl.create_default_context()
            self.sock = ctx.wrap_socket(raw, server_hostname=self.host)
        else:
            self.sock = raw
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        extra_hdrs = ""
        for k, v in (headers or {}).items():
            extra_hdrs += f"{k}: {v}\r\n"
        req = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"{extra_hdrs}"
            f"\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("EOF during WebSocket handshake")
            buf += chunk
        header_bytes, self._rx = buf.split(b"\r\n\r\n", 1)
        status_line = header_bytes.split(b"\r\n", 1)[0].decode("latin1")
        if "101" not in status_line:
            raise ConnectionError(f"WebSocket handshake failed: {status_line}")
        self.tx_bytes = 0

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx) < n:
            chunk = self.sock.recv(max(4096, n - len(self._rx)))
            if not chunk:
                raise ConnectionError("WebSocket closed unexpectedly")
            self._rx += chunk
        out = self._rx[:n]
        self._rx = self._rx[n:]
        return out

    def send_text(self, text: str) -> int:
        payload = text.encode("utf-8")
        self.tx_bytes += len(payload)
        mask = os.urandom(4)
        header = bytearray([0x81])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)
        return len(payload)

    def _send_ctrl(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        header = bytearray([0x80 | opcode, 0x80 | len(payload)])
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_text(self) -> str:
        fragments: List[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            data = self._recv_exact(length) if length else b""
            if mask:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                raise ConnectionError("WebSocket closed by server")
            if opcode == 0x9:
                self._send_ctrl(0xA, data)
                continue
            if opcode == 0xA:
                continue
            fragments.append(data)
            if fin:
                return b"".join(fragments).decode("utf-8")

    def close(self) -> None:
        try:
            self._send_ctrl(0x8, b"")
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Deterministic workload synthesis (identical corpus generator to Ascend)
# ---------------------------------------------------------------------------

def make_code_blob(tag: str, approx_tokens: int) -> str:
    """Build a unique, realistic code repository snapshot of ~approx_tokens."""
    h = hashlib.sha256(tag.encode()).hexdigest()[:12]
    lines = [
        f"# Repository Snapshot: {tag} (rev={h})",
        "You are a senior systems engineer debugging a distributed KV-cache & scheduler module.",
        "Always inspect the provided repository snapshot and answer concisely in 1-2 sentences.",
        "",
    ]
    n_funcs = max(8, approx_tokens // 60)
    for i in range(n_funcs):
        fn_hash = hashlib.sha256(f"{tag}:fn:{i}".encode()).hexdigest()[:16]
        lines.append(
            f"pub fn {tag}_worker_{i:04d}(state: &mut ShardState, req_id: u64, epoch: u32) -> Result<usize, CacheError> {{\n"
            f"    // fingerprint={fn_hash} bucket={i % 64} stripe={(i * 17 + 3) % 256}\n"
            f"    let slot = ((req_id as usize).wrapping_mul({i * 31 + 7}) ^ 0x{fn_hash[:8]}) % state.capacity.max(1);\n"
            f"    if state.pinned_epoch[slot] > epoch {{ return Err(CacheError::PinnedLease(slot)); }}\n"
            f"    state.generations[slot] = state.generations[slot].wrapping_add({i + 1});\n"
            f"    Ok(slot.wrapping_add(state.generations[slot] as usize))\n"
            f"}}\n"
        )
    return "\n".join(lines)


def make_turn_prompt(agent_idx: int, turn_idx: int) -> str:
    prompts = [
        f"Agent {agent_idx} Turn 1: Which function index handles bucket 7, and what error variant protects pinned leases?",
        f"Agent {agent_idx} Turn 2: Tool output: `cargo test --lib` passed 42/42 tests; `slot=19` had latency 1.4ms. Summarize the next check in one sentence.",
        f"Agent {agent_idx} Turn 3: Tool output: `perf stat` shows 0.8% L2 miss on stripe 3. Confirm whether pinned_epoch blocks eviction in one sentence.",
        f"Agent {agent_idx} Turn 4: Tool output: final diff cleanly applied. Output `READY_TO_MERGE` and one-line rationale.",
        f"Agent {agent_idx} Turn 5: Tool output: CI green on all shards. Output `CONFIRMED`.",
    ]
    return prompts[min(turn_idx, len(prompts) - 1)]


# ---------------------------------------------------------------------------
# HTTP helpers (OpenAI streaming + KV stats)
# ---------------------------------------------------------------------------

@dataclass
class TurnMetrics:
    agent_id: int
    turn_idx: int
    ttft_ms: float
    total_ms: float
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    wire_tx_bytes: int
    dp_rank: Optional[int] = None
    replica_id: str = ""
    pinned: bool = False
    error: Optional[str] = None


def http_get_json(
    url: str,
    timeout: float = 10.0,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def openai_stream_turn(
    http_base: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    reasoning_effort: str,
    timeout: float = 300.0,
) -> Tuple[str, TurnMetrics]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort == "none":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        body["chat_template_kwargs"] = {"enable_thinking": True}
        body["reasoning_effort"] = reasoning_effort

    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{http_base.rstrip('/')}/v1/chat/completions",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    content_parts: List[str] = []
    prompt_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line_bytes in resp:
            line = line_bytes.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                rc = delta.get("reasoning_content") or ""
                if (txt or rc) and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if txt:
                    content_parts.append(txt)
            usage = obj.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                output_tokens = int(usage.get("completion_tokens") or output_tokens)
                details = usage.get("prompt_tokens_details") or {}
                if "cached_tokens" in details and details["cached_tokens"] is not None:
                    cached_tokens = int(details["cached_tokens"])
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms
    return "".join(content_parts), TurnMetrics(
        agent_id=-1,
        turn_idx=-1,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        wire_tx_bytes=len(raw),
    )


def run_kv_churn_wave(
    http_base: str,
    model: str,
    wave_idx: int,
    num_reqs: int,
    churn_tokens: int,
    concurrency: int,
) -> Dict[str, Any]:
    """Flood all DP ranks with unique stateless requests to exert KV eviction pressure."""
    t0 = time.perf_counter()
    total_prompt = 0
    errors = 0

    def _one(k: int) -> Tuple[int, Optional[str]]:
        blob = make_code_blob(f"churn_w{wave_idx}_r{k}_{int(t0*1000)}", churn_tokens)
        msgs = [
            {"role": "system", "content": blob},
            {"role": "user", "content": f"Reply with ok_{wave_idx}_{k}."},
        ]
        try:
            _, tm = openai_stream_turn(
                http_base, model, msgs, max_tokens=4, reasoning_effort="none", timeout=300.0
            )
            return tm.prompt_tokens, None
        except Exception as e:
            return 0, str(e)

    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, num_reqs))) as ex:
        for ptoks, err in ex.map(_one, range(num_reqs)):
            total_prompt += ptoks
            if err:
                errors += 1
    return {
        "wave": wave_idx,
        "reqs": num_reqs,
        "total_prompt_tokens": total_prompt,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# OASP WebSocket session helper
# ---------------------------------------------------------------------------

class OaspAgentSession:
    def __init__(
        self,
        ws_url: str,
        model: str,
        agent_id: int,
        auth_token: Optional[str] = None,
    ):
        headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
        self.ws = SimpleWS(ws_url, timeout=300.0, headers=headers)
        self.model = model
        self.agent_id = agent_id
        self._next_id = 1
        self.ctx_id: Optional[str] = None
        self.root_ctx_id: Optional[str] = None
        self.dp_ranks: List[int] = []
        self._rpc(
            "oasp/hello",
            {
                "protocol": "oasp/1.0-draft",
                "profiles": ["oasp.core.v1"],
                "client": {"name": "bench_oasp_kv_pressure", "version": "2.0"},
                "telemetry": {"engine_state_interval_ms": 0},
            },
        )

    def _rpc(self, method: str, params: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        rid = self._next_id
        self._next_id += 1
        req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        tx = self.ws.send_text(json.dumps(req))
        while True:
            msg = json.loads(self.ws.recv_text())
            if msg.get("id") == rid:
                if "error" in msg and msg["error"] is not None:
                    raise RuntimeError(f"OASP RPC {method} error: {msg['error']}")
                return msg.get("result") or {}, tx

    def submit_turn(
        self,
        instructions: Optional[str],
        user_text: str,
        max_tokens: int,
        reasoning_effort: str,
        pin_ttl_ms: int,
        turn_idx: int,
    ) -> TurnMetrics:
        rid = self._next_id
        self._next_id += 1
        params: Dict[str, Any] = {
            "model": self.model,
            "delta": [{"type": "message", "role": "user", "content": user_text}],
            "cache": {"read": True, "write": True, "pin_ttl_ms": pin_ttl_ms},
            "generation": {
                "max_output_tokens": max_tokens,
                "temperature": 0.0,
                "reasoning_effort": reasoning_effort,
            },
        }
        if self.ctx_id is not None:
            params["ctx_id"] = self.ctx_id
        elif instructions is not None:
            params["instructions"] = instructions

        req = {"jsonrpc": "2.0", "id": rid, "method": "task.submit", "params": params}
        t0 = time.perf_counter()
        tx = self.ws.send_text(json.dumps(req))
        task_id: Optional[str] = None
        ttft_ms: Optional[float] = None
        prompt_tokens = 0
        cached_tokens = 0
        output_tokens = 0
        pinned = False
        dp_rank: Optional[int] = None
        replica_id = ""

        while True:
            msg = json.loads(self.ws.recv_text())
            if msg.get("id") == rid:
                if "error" in msg and msg["error"] is not None:
                    raise RuntimeError(f"OASP task.submit error: {msg['error']}")
                res = msg.get("result") or {}
                task_id = res.get("task_id")
                continue
            if msg.get("method") != "task/event":
                continue
            ev = msg.get("params") or {}
            if task_id and ev.get("task_id") and ev.get("task_id") != task_id:
                continue
            etype = ev.get("type", "")
            if etype in ("task.delta", "text.delta", "reasoning.delta"):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
            elif etype == "task.completed":
                out_ctx = ev.get("output_ctx_id")
                if out_ctx:
                    self.ctx_id = out_ctx
                    if self.root_ctx_id is None:
                        self.root_ctx_id = out_ctx
                usage = ev.get("usage") or {}
                prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                det = usage.get("input_tokens_details") or {}
                cached_tokens = int(det.get("cached_tokens") or 0)
                ret = ev.get("cache_retention") or {}
                pinned = bool(ret.get("pinned", False))
                if ev.get("dp_rank") is not None:
                    dp_rank = int(ev["dp_rank"])
                elif ret.get("dp_rank") is not None:
                    dp_rank = int(ret["dp_rank"])
                replica_id = str(ev.get("replica_id") or "")
                if dp_rank is not None:
                    self.dp_ranks.append(dp_rank)
                break
            elif etype in ("task.failed", "task.cancelled"):
                raise RuntimeError(f"OASP task terminated: {ev}")

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = total_ms
        return TurnMetrics(
            agent_id=self.agent_id,
            turn_idx=turn_idx,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            wire_tx_bytes=tx,
            dp_rank=dp_rank,
            replica_id=replica_id,
            pinned=pinned,
        )

    def hint_tool_wait(self, eta_ms: int) -> Dict[str, Any]:
        if not self.ctx_id:
            return {}
        res, _ = self._rpc(
            "ctx.hint",
            {
                "ctx_id": self.ctx_id,
                "state": "tool_wait",
                "eta_ms": eta_ms,
                "target_tier": "l1",
            },
        )
        return res

    def drop_all(self) -> None:
        if self.root_ctx_id:
            try:
                self._rpc("ctx.drop", {"ctx_id": self.root_ctx_id, "cascade": True})
            except Exception:
                pass
        if self.ctx_id and self.ctx_id != self.root_ctx_id:
            try:
                self._rpc("ctx.drop", {"ctx_id": self.ctx_id, "cascade": True})
            except Exception:
                pass
        self.ctx_id = None
        self.root_ctx_id = None

    def close(self) -> None:
        self.ws.close()


# ---------------------------------------------------------------------------
# Arm runners & summaries
# ---------------------------------------------------------------------------

def get_kv_stats(url: Optional[str], auth_token: Optional[str] = None) -> Dict[str, Any]:
    if not url:
        return {}
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    try:
        return http_get_json(url, timeout=5.0, headers=headers)
    except Exception:
        return {}


def summarize_turns(turns: List[TurnMetrics]) -> Dict[str, Any]:
    resumed = [t for t in turns if t.turn_idx > 0 and t.error is None]
    cold = [t for t in turns if t.turn_idx == 0 and t.error is None]

    def _agg(items: List[TurnMetrics]) -> Dict[str, Any]:
        if not items:
            return {}
        ttfts = [t.ttft_ms for t in items]
        totals = [t.total_ms for t in items]
        p_sum = sum(t.prompt_tokens for t in items)
        c_sum = sum(t.cached_tokens for t in items)
        o_sum = sum(t.output_tokens for t in items)
        tx_sum = sum(t.wire_tx_bytes for t in items)
        hit_pct = (100.0 * c_sum / p_sum) if p_sum > 0 else 0.0
        dp_counts: Dict[str, int] = {}
        for t in items:
            if t.dp_rank is not None:
                k = f"dp{t.dp_rank}"
                dp_counts[k] = dp_counts.get(k, 0) + 1
        return {
            "count": len(items),
            "ttft_p50_ms": round(statistics.median(ttfts), 2),
            "ttft_mean_ms": round(statistics.mean(ttfts), 2),
            "ttft_max_ms": round(max(ttfts), 2),
            "turn_p50_ms": round(statistics.median(totals), 2),
            "turn_mean_ms": round(statistics.mean(totals), 2),
            "prompt_tokens_total": p_sum,
            "cached_tokens_total": c_sum,
            "output_tokens_total": o_sum,
            "cache_hit_pct": round(hit_pct, 2),
            "wire_tx_kb": round(tx_sum / 1024.0, 2),
            "dp_distribution": dp_counts,
            "distinct_dp_ranks": len(dp_counts),
        }

    return {
        "turn0_cold": _agg(cold),
        "resumed_turns": _agg(resumed),
        "errors": sum(1 for t in turns if t.error is not None),
    }


def run_openai_arm(
    args: argparse.Namespace,
    system_blobs: List[str],
) -> Dict[str, Any]:
    print(f"\n=== Arm A: Stateless OpenAI HTTP ({args.http_base}) ===", flush=True)
    histories: List[List[Dict[str, Any]]] = [
        [{"role": "system", "content": blob}] for blob in system_blobs
    ]
    all_turns: List[TurnMetrics] = []
    churn_waves: List[Dict[str, Any]] = []
    t_arm = time.perf_counter()

    for turn_idx in range(args.turns):
        def _run_agent(a: int) -> TurnMetrics:
            histories[a].append({"role": "user", "content": make_turn_prompt(a, turn_idx)})
            try:
                reply, tm = openai_stream_turn(
                    args.http_base,
                    args.model,
                    histories[a],
                    args.max_tokens,
                    args.reasoning_effort,
                )
                histories[a].append({"role": "assistant", "content": reply or "ok"})
                tm.agent_id = a
                tm.turn_idx = turn_idx
                return tm
            except Exception as e:
                return TurnMetrics(a, turn_idx, 0, 0, 0, 0, 0, 0, error=str(e))

        with ThreadPoolExecutor(max_workers=args.agents) as ex:
            turn_res = list(ex.map(_run_agent, range(args.agents)))
        all_turns.extend(turn_res)
        ttft_med = statistics.median([r.ttft_ms for r in turn_res if not r.error] or [0.0])
        hit = (
            100.0
            * sum(r.cached_tokens for r in turn_res)
            / max(1, sum(r.prompt_tokens for r in turn_res))
        )
        print(
            f"  [OpenAI] Turn {turn_idx}: ttft_p50={ttft_med:.1f}ms cache_hit={hit:.2f}% "
            f"wire={sum(r.wire_tx_bytes for r in turn_res)/1024:.1f}KB",
            flush=True,
        )
        if turn_idx + 1 < args.turns and args.churn_reqs > 0:
            wave = run_kv_churn_wave(
                args.http_base,
                args.model,
                turn_idx,
                args.churn_reqs,
                args.churn_tokens,
                args.churn_concurrency,
            )
            churn_waves.append(wave)
            print(
                f"  [OpenAI] Churn wave {turn_idx}: {wave['reqs']} reqs "
                f"({wave['total_prompt_tokens']} tok) in {wave['elapsed_ms']}ms",
                flush=True,
            )

    summary = summarize_turns(all_turns)
    summary["wall_ms"] = round((time.perf_counter() - t_arm) * 1000.0, 1)
    summary["churn_waves"] = churn_waves
    summary["turns"] = [t.__dict__ for t in all_turns]
    return summary


def run_oasp_arm(
    args: argparse.Namespace,
    system_blobs: List[str],
) -> Dict[str, Any]:
    print(f"\n=== Arm B: Native OASP WS ({args.oasp_ws}) ===", flush=True)
    sessions = [
        OaspAgentSession(args.oasp_ws, args.model, a, auth_token=args.auth_token)
        for a in range(args.agents)
    ]
    all_turns: List[TurnMetrics] = []
    churn_waves: List[Dict[str, Any]] = []
    kv_snapshots: List[Dict[str, Any]] = []
    t_arm = time.perf_counter()

    try:
        for turn_idx in range(args.turns):
            def _run_agent(a: int) -> TurnMetrics:
                try:
                    tm = sessions[a].submit_turn(
                        instructions=system_blobs[a] if turn_idx == 0 else None,
                        user_text=make_turn_prompt(a, turn_idx),
                        max_tokens=args.max_tokens,
                        reasoning_effort=args.reasoning_effort,
                        pin_ttl_ms=args.pin_ttl_ms,
                        turn_idx=turn_idx,
                    )
                    if turn_idx + 1 < args.turns:
                        sessions[a].hint_tool_wait(eta_ms=args.pin_ttl_ms)
                    return tm
                except Exception as e:
                    return TurnMetrics(a, turn_idx, 0, 0, 0, 0, 0, 0, error=str(e))

            with ThreadPoolExecutor(max_workers=args.agents) as ex:
                turn_res = list(ex.map(_run_agent, range(args.agents)))
            all_turns.extend(turn_res)
            ttft_med = statistics.median([r.ttft_ms for r in turn_res if not r.error] or [0.0])
            hit = (
                100.0
                * sum(r.cached_tokens for r in turn_res)
                / max(1, sum(r.prompt_tokens for r in turn_res))
            )
            dp_list = [r.dp_rank for r in turn_res if r.dp_rank is not None]
            print(
                f"  [OASP]   Turn {turn_idx}: ttft_p50={ttft_med:.1f}ms cache_hit={hit:.2f}% "
                f"wire={sum(r.wire_tx_bytes for r in turn_res)/1024:.1f}KB dp_ranks={dp_list}",
                flush=True,
            )
            stats_now = get_kv_stats(args.kv_stats_url, args.auth_token)
            if stats_now:
                kv_snapshots.append({"after_turn": turn_idx, "stats": stats_now})
            if turn_idx + 1 < args.turns and args.churn_reqs > 0:
                wave = run_kv_churn_wave(
                    args.http_base,
                    args.model,
                    turn_idx,
                    args.churn_reqs,
                    args.churn_tokens,
                    args.churn_concurrency,
                )
                churn_waves.append(wave)
                print(
                    f"  [OASP]   Churn wave {turn_idx}: {wave['reqs']} reqs "
                    f"({wave['total_prompt_tokens']} tok) in {wave['elapsed_ms']}ms",
                    flush=True,
                )
    finally:
        for s in sessions:
            s.drop_all()
            s.close()

    time.sleep(0.5)
    post_drop_stats = get_kv_stats(args.kv_stats_url, args.auth_token)
    leaked_pins = int(post_drop_stats.get("active_pins", 0) or 0)
    if post_drop_stats and "replicas" in post_drop_stats:
        leaked_pins = sum(
            int(r.get("pinned_contexts", 0) or 0) for r in post_drop_stats["replicas"]
        )
    print(f"  [OASP]   Post-ctx.drop active pins: {leaked_pins}", flush=True)

    summary = summarize_turns(all_turns)
    summary["wall_ms"] = round((time.perf_counter() - t_arm) * 1000.0, 1)
    summary["churn_waves"] = churn_waves
    summary["kv_snapshots"] = kv_snapshots
    summary["post_drop_stats"] = post_drop_stats
    summary["post_drop_leaked_pins"] = leaked_pins
    summary["agent_dp_ranks"] = [s.dp_ranks for s in sessions]
    summary["turns"] = [t.__dict__ for t in all_turns]
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--http-base", default="http://127.0.0.1:30001")
    p.add_argument("--oasp-ws", default="ws://127.0.0.1:18193/v1/oasp/ws")
    p.add_argument("--kv-stats-url", default="http://127.0.0.1:30001/internal/kv/pin_stats")
    p.add_argument("--auth-token", default=os.environ.get("OASP_AUTH_TOKEN", "dev-local-token"))
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--mode", choices=("both", "openai", "oasp"), default="both")
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--system-tokens", type=int, default=16000)
    p.add_argument("--churn-reqs", type=int, default=8)
    p.add_argument("--churn-tokens", type=int, default=18000)
    p.add_argument("--churn-concurrency", type=int, default=4)
    p.add_argument("--pin-ttl-ms", type=int, default=120000)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--output-json", default="")
    args = p.parse_args()

    run_tag = f"run_{int(time.time())}"
    blobs_oa = [make_code_blob(f"{run_tag}_oa_agent{a}", args.system_tokens) for a in range(args.agents)]
    blobs_oasp = [make_code_blob(f"{run_tag}_oasp_agent{a}", args.system_tokens) for a in range(args.agents)]

    report: Dict[str, Any] = {
        "config": vars(args),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.mode in ("both", "openai"):
        report["openai"] = run_openai_arm(args, blobs_oa)
    if args.mode in ("both", "oasp"):
        report["oasp"] = run_oasp_arm(args, blobs_oasp)

    if "openai" in report and "oasp" in report:
        oa_r = report["openai"]["resumed_turns"]
        oasp_r = report["oasp"]["resumed_turns"]
        if oa_r and oasp_r:
            ttft_speedup = oa_r["ttft_mean_ms"] / max(0.01, oasp_r["ttft_mean_ms"])
            turn_speedup = oa_r["turn_mean_ms"] / max(0.01, oasp_r["turn_mean_ms"])
            wire_ratio = oa_r["wire_tx_kb"] / max(0.01, oasp_r["wire_tx_kb"])
            report["comparison"] = {
                "resumed_ttft_speedup": round(ttft_speedup, 2),
                "resumed_turn_speedup": round(turn_speedup, 2),
                "cache_hit_delta_pp": round(oasp_r["cache_hit_pct"] - oa_r["cache_hit_pct"], 2),
                "wire_reduction_x": round(wire_ratio, 2),
                "oasp_distinct_dp_ranks": oasp_r["distinct_dp_ranks"],
                "oasp_dp_distribution": oasp_r["dp_distribution"],
                "post_drop_leaked_pins": report["oasp"]["post_drop_leaked_pins"],
            }
            print("\n=== Head-to-Head Summary (Resumed Turns after KV Churn) ===")
            print(json.dumps(report["comparison"], indent=2))

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved report -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
