#!/usr/bin/env python3
"""Controlled 8-GPU A/B Benchmark: Native OASP WebSocket vs Stateless OpenAI HTTP
on DeepSeek-V4.1-Flash-1214 (SGLang CUDA + Rust OASP Gateway).

Mirrors the OminiX-ds4f-ascend methodology with two scenarios on the exact same live engine:
  - Scenario A (KV-Eviction Pressure): 2 long-context agents (~22-24K tok) x 4 turns with
    interleaved background KV churn (>KV pool capacity). OASP pins active prefixes via
    ctx.hint(state="tool_wait") + ctx.pin + task.submit(cache.pin_ttl_ms), surviving LRU
    eviction while stateless OpenAI HTTP suffers full KV eviction (0% hit).
  - Scenario B (Eager Prefix Warmup + Multi-Branch Fan-out): ctx.fork(warm="eager", pin="l1")
    on a shared ~16K repo context followed by 4 concurrent branches vs stateless OpenAI HTTP.

Foreground atomic execution: checks all 8 GPUs idle before starting, kills both SGLang and
Rust gateway process groups in finally:, and verifies all 8 GPUs return to idle (<512 MiB).
Zero external dependencies (pure Python 3 stdlib).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


# ============================================================================
# GPU hygiene & process lifecycle helpers
# ============================================================================

def query_gpu_mem_mib() -> list[tuple[int, int, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return rows


def assert_gpus_idle(max_mib: int = 512, label: str = "pre-check") -> list[tuple[int, int, int]]:
    rows = query_gpu_mem_mib()
    busy = [(idx, mib, util) for idx, mib, util in rows if mib > max_mib]
    if busy:
        raise RuntimeError(f"GPU {label} failed: busy GPUs (> {max_mib} MiB): {busy}")
    print(f"[GPU {label}] {len(rows)} GPUs idle (max {max(r[1] for r in rows)} MiB)", flush=True)
    return rows


def kill_proc_group(proc: subprocess.Popen | None, name: str, timeout: float = 15.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    print(f"[teardown] stopped {name} (rc={proc.returncode})", flush=True)


def wait_http_json(url: str, timeout_s: float, headers: dict[str, str] | None = None, proc: subprocess.Popen | None = None, name: str = "service") -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err: Any = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name} exited prematurely with rc={proc.returncode}")
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    return json.loads(r.read().decode())
        except Exception as e:
            last_err = e
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for {name} at {url}: {last_err}")


# ============================================================================
# Pure-stdlib RFC6455 WebSocket + HTTP/1.1 SSE clients
# ============================================================================

class SimpleWS:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer

    @classmethod
    async def connect(cls, url: str, auth_token: str | None = None) -> "SimpleWS":
        u = urllib.parse.urlparse(url)
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if u.scheme == "wss" else 80)
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        reader, writer = await asyncio.open_connection(host, port, limit=16 * 1024 * 1024)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        auth_hdr = f"Authorization: Bearer {auth_token}\r\n" if auth_token else ""
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"{auth_hdr}"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        writer.write(req.encode("ascii"))
        await writer.drain()
        hdr = await reader.readuntil(b"\r\n\r\n")
        if b"101" not in hdr.split(b"\r\n", 1)[0]:
            writer.close()
            raise RuntimeError(f"WS handshake failed: {hdr[:200]!r}")
        return cls(reader, writer)

    async def send_text(self, text: str) -> int:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        header = bytearray([0x81])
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
        self.writer.write(bytes(header) + masked)
        await self.writer.drain()
        return len(payload)

    async def recv_text(self) -> str:
        chunks: list[bytes] = []
        while True:
            b1, b2 = await self.reader.readexactly(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", await self.reader.readexactly(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", await self.reader.readexactly(8))
            mask_key = await self.reader.readexactly(4) if masked else b""
            data = await self.reader.readexactly(length)
            if masked:
                data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                raise EOFError("WebSocket closed")
            if opcode == 0x9:
                mask = os.urandom(4)
                hdr = bytearray([0x8A, 0x80 | len(data)]) + mask
                self.writer.write(bytes(hdr) + bytes(b ^ mask[i & 3] for i, b in enumerate(data)))
                await self.writer.drain()
                continue
            if opcode == 0xA:
                continue
            chunks.append(data)
            if fin:
                return b"".join(chunks).decode("utf-8")

    async def close(self) -> None:
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except Exception:
            pass


async def openai_chat_stream(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    u = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    host = u.hostname or "127.0.0.1"
    port = u.port or 80
    path = u.path or "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    t0 = time.perf_counter()
    reader, writer = await asyncio.open_connection(host, port, limit=16 * 1024 * 1024)
    writer.write(req)
    await writer.drain()

    hdr_raw = await reader.readuntil(b"\r\n\r\n")
    status_line = hdr_raw.split(b"\r\n", 1)[0].decode("latin1")
    is_chunked = b"transfer-encoding: chunked" in hdr_raw.lower()
    if " 200 " not in status_line:
        rest = await reader.read()
        writer.close()
        raise RuntimeError(f"OpenAI HTTP {status_line}: {rest[:300]!r}")

    ttft_ms: float | None = None
    usage: dict[str, Any] = {}
    acc_text: list[str] = []

    async def iter_lines():
        buf = b""
        if is_chunked:
            while True:
                sz_line = await reader.readline()
                if not sz_line:
                    break
                sz_str = sz_line.strip().split(b";", 1)[0]
                if not sz_str:
                    continue
                sz = int(sz_str, 16)
                if sz == 0:
                    await reader.readexactly(2)
                    break
                chunk = await reader.readexactly(sz)
                await reader.readexactly(2)
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield line.decode("utf-8", errors="replace").strip()
        else:
            while True:
                chunk = await reader.read(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield line.decode("utf-8", errors="replace").strip()

    async for line in iter_lines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        if isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        choices = ev.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if (c or r) and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if c:
                acc_text.append(c)

    total_ms = (time.perf_counter() - t0) * 1000.0
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass

    pt = int(usage.get("prompt_tokens") or 0)
    ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ot = int(usage.get("completion_tokens") or 0)
    return {
        "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 1),
        "total_ms": round(total_ms, 1),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "cache_hit_pct": round(100.0 * ct / pt, 1) if pt > 0 else 0.0,
        "output_tokens": ot,
        "wire_bytes": len(body),
        "text": "".join(acc_text),
    }


class OaspSession:
    def __init__(self, ws: SimpleWS) -> None:
        self.ws = ws
        self._id = 0

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    async def hello(self) -> dict[str, Any]:
        rid = self._next_id()
        await self.ws.send_text(json.dumps({
            "jsonrpc": "2.0",
            "id": rid,
            "method": "oasp/hello",
            "params": {
                "protocol": "oasp/1.0-draft",
                "profiles": ["oasp.core.v1"],
                "telemetry": {"engine_state_interval_ms": 0},
            },
        }))
        while True:
            msg = json.loads(await self.ws.recv_text())
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"oasp/hello error: {msg['error']}")
                return msg["result"]

    async def rpc(self, method: str, params: dict[str, Any]) -> tuple[dict[str, Any], int]:
        rid = self._next_id()
        wire = await self.ws.send_text(json.dumps({
            "jsonrpc": "2.0",
            "id": rid,
            "method": method,
            "params": params,
        }))
        while True:
            msg = json.loads(await self.ws.recv_text())
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"OASP RPC {method} error: {msg['error']}")
                return msg["result"], wire

    async def submit_and_stream(self, params: dict[str, Any]) -> dict[str, Any]:
        rid = self._next_id()
        t0 = time.perf_counter()
        wire = await self.ws.send_text(json.dumps({
            "jsonrpc": "2.0",
            "id": rid,
            "method": "task.submit",
            "params": params,
        }))
        task_id: str | None = None
        ttft_ms: float | None = None
        completed: dict[str, Any] = {}
        while True:
            msg = json.loads(await self.ws.recv_text())
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"task.submit error: {msg['error']}")
                task_id = msg["result"]["task_id"]
                continue
            if msg.get("method") == "task/event":
                ev = msg.get("params") or {}
                if task_id and ev.get("task_id") and ev["task_id"] != task_id:
                    continue
                etype = ev.get("type", "")
                if etype in ("task.delta", "text.delta", "reasoning.delta", "tool_call.delta") and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                elif etype == "task.completed":
                    completed = ev
                    break
                elif etype in ("task.failed", "task.cancelled"):
                    raise RuntimeError(f"OASP task terminal error: {ev}")
        total_ms = (time.perf_counter() - t0) * 1000.0
        usage = completed.get("usage") or {}
        pt = int(usage.get("input_tokens") or 0)
        ct = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        ot = int(usage.get("output_tokens") or 0)
        return {
            "output_ctx_id": completed.get("output_ctx_id"),
            "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 1),
            "total_ms": round(total_ms, 1),
            "prompt_tokens": pt,
            "cached_tokens": ct,
            "cache_hit_pct": round(100.0 * ct / pt, 1) if pt > 0 else 0.0,
            "output_tokens": ot,
            "wire_bytes": wire,
        }


# ============================================================================
# Synthetic deterministic codebase doc + churn generator
# ============================================================================

def make_unique_codebase_doc(tag: str, target_tokens: int) -> str:
    # Calibrated on DeepSeek-V4.1 tokenizer: ~55 tokens per line.
    n_lines = max(10, target_tokens // 55)
    lines = [f"# Repository Snapshot: {tag} (module index)"]
    for i in range(n_lines):
        h = hashlib.sha1(f"{tag}:{i}".encode()).hexdigest()[:10]
        lines.append(
            f"def handler_{tag}_{i:04d}(state_{h}, batch_sz={i % 64}, budget={(i * 37) % 1024}): "
            f"return (state_{h} ^ 0x{h}) + {i}"
        )
    return "\n".join(lines)


def fetch_kv_stats(engine_url: str) -> dict[str, Any]:
    with urllib.request.urlopen(engine_url.rstrip("/") + "/v1/oasp/kv/stats", timeout=10) as r:
        return json.loads(r.read().decode())


async def run_background_kv_churn(
    http_base: str,
    model: str,
    wave_tag: str,
    num_jobs: int,
    churn_tokens: int,
    concurrency: int = 2,
) -> tuple[float, int]:
    """Run stateless competing requests totaling > KV pool size to exercise LRU eviction."""
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(concurrency)
    total_prompt_tokens = 0

    async def one(i: int) -> int:
        async with sem:
            doc = make_unique_codebase_doc(f"churn_{wave_tag}_{i}", churn_tokens)
            res = await openai_chat_stream(
                http_base,
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "You summarize logs concisely."},
                        {"role": "user", "content": f"Summarize key module count in one word:\n{doc}"},
                    ],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": (os.environ.get("OASP_BENCH_REASONING_EFFORT", "none") != "none")},
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            return int(res["prompt_tokens"])

    pts = await asyncio.gather(*(one(i) for i in range(num_jobs)))
    total_prompt_tokens = sum(pts)
    return round(time.perf_counter() - t0, 2), total_prompt_tokens


# ============================================================================
# Scenario A: Multi-Turn Long-Context KV-Eviction Pressure
# ============================================================================

async def run_kv_pressure_arm(
    arm: str,
    ws_url: str,
    auth_token: str,
    http_base: str,
    engine_url: str,
    model: str,
    num_agents: int,
    agent_tokens: int,
    turns: int,
    churn_jobs: int,
    churn_tokens: int,
    max_tokens: int,
) -> dict[str, Any]:
    print(
        f"\n=== SCENARIO A [{arm.upper()}]: {num_agents} agents x ~{agent_tokens} tok, "
        f"{turns} turns, churn={churn_jobs}x~{churn_tokens} tok/wave ===",
        flush=True,
    )
    run_nonce = f"r{int(time.time())}"
    agent_docs = [make_unique_codebase_doc(f"{run_nonce}_{arm}_agent_{a}", agent_tokens) for a in range(num_agents)]
    per_turn_stats: list[dict[str, Any]] = []
    kv_snapshots: list[dict[str, Any]] = []

    if arm == "oasp":
        sessions: list[OaspSession] = []
        for _ in range(num_agents):
            ws = await SimpleWS.connect(ws_url, auth_token=auth_token)
            s = OaspSession(ws)
            await s.hello()
            sessions.append(s)
        ctx_ids: list[str | None] = [None] * num_agents
        root_ctxs: list[str | None] = [None] * num_agents
        try:
            for turn in range(1, turns + 1):
                if turn > 1:
                    for a in range(num_agents):
                        if ctx_ids[a]:
                            hint_r, _ = await sessions[a].rpc("ctx.hint", {
                                "ctx_id": ctx_ids[a],
                                "state": "tool_wait",
                                "eta_ms": 180_000,
                                "target_tier": "l1",
                            })
                            pin_r, _ = await sessions[a].rpc("ctx.pin", {
                                "ctx_id": ctx_ids[a],
                                "ttl_ms": 180_000,
                                "tier": "l1",
                            })
                            if not pin_r.get("ok"):
                                raise RuntimeError(f"ctx.pin failed: {pin_r}")
                    st_before = fetch_kv_stats(engine_url)
                    kv_snapshots.append({"turn": turn, "stage": "before_churn", "stats": st_before})
                    print(
                        f"  [KV before churn t={turn}] active_pins={st_before.get('active_pins')} "
                        f"pinned_tokens={st_before.get('pinned_tokens')} "
                        f"protected={st_before.get('protected_tokens')} evictable={st_before.get('evictable_tokens')}",
                        flush=True,
                    )
                    churn_s, churn_pt = await run_background_kv_churn(
                        http_base, model, f"{run_nonce}_{arm}_t{turn}", churn_jobs, churn_tokens
                    )
                    st_after = fetch_kv_stats(engine_url)
                    kv_snapshots.append({
                        "turn": turn, "stage": "after_churn", "churn_s": churn_s,
                        "churn_prompt_tokens": churn_pt, "stats": st_after,
                    })
                    print(
                        f"  [KV after  churn t={turn}] churn={churn_pt} tok in {churn_s}s | "
                        f"active_pins={st_after.get('active_pins')} pinned_tokens={st_after.get('pinned_tokens')} "
                        f"protected={st_after.get('protected_tokens')} evictable={st_after.get('evictable_tokens')}",
                        flush=True,
                    )

                async def run_agent(a: int) -> dict[str, Any]:
                    if turn == 1:
                        params = {
                            "model": model,
                            "instructions": "You are a senior systems engineer reviewing code. Reply in one short sentence.",
                            "delta": [{"role": "user", "content": f"In one short sentence, name the first handler in this snapshot:\n{agent_docs[a]}"}],
                            "cache": {"read": True, "write": True, "pin_ttl_ms": 180_000},
                            "generation": {"max_output_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": os.environ.get("OASP_BENCH_REASONING_EFFORT", "none")},
                        }
                    else:
                        tool_obs = (
                            f"Test run #{turn} output for agent {a}: 142 passed, 1 warning in "
                            f"handler_{run_nonce}_{arm}_agent_{a}_000{turn}. Reply in one short sentence."
                        )
                        params = {
                            "model": model,
                            "ctx_id": ctx_ids[a],
                            "delta": [{"role": "user", "content": tool_obs}],
                            "cache": {"read": True, "write": True, "pin_ttl_ms": 180_000},
                            "generation": {"max_output_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": os.environ.get("OASP_BENCH_REASONING_EFFORT", "none")},
                        }
                    res = await sessions[a].submit_and_stream(params)
                    assert res["output_ctx_id"], f"Missing output_ctx_id on turn {turn} agent {a}"
                    if turn == 1:
                        root_ctxs[a] = res["output_ctx_id"]
                    ctx_ids[a] = res["output_ctx_id"]
                    res["agent"] = a
                    res["turn"] = turn
                    return res

                turn_res = await asyncio.gather(*(run_agent(a) for a in range(num_agents)))
                for r in turn_res:
                    per_turn_stats.append(r)
                    print(
                        f"  [OASP] turn={turn} agent={r['agent']} | TTFT={r['ttft_ms']:7.1f}ms | total={r['total_ms']:7.1f}ms "
                        f"| prompt={r['prompt_tokens']} cached={r['cached_tokens']} ({r['cache_hit_pct']:5.1f}%) "
                        f"| out={r['output_tokens']} | wire={r['wire_bytes']/1024:6.2f}KB",
                        flush=True,
                    )
        finally:
            for a in range(num_agents):
                drop_target = root_ctxs[a] or ctx_ids[a]
                if drop_target:
                    try:
                        await sessions[a].rpc("ctx.drop", {"ctx_id": drop_target, "cascade": True})
                    except Exception as e:
                        print(f"  [warn] ctx.drop failed for agent {a}: {e}", flush=True)
                await sessions[a].ws.close()
        st_drop = fetch_kv_stats(engine_url)
        kv_snapshots.append({"turn": turns + 1, "stage": "after_drop", "stats": st_drop})
        print(
            f"  [KV after ctx.drop] active_pins={st_drop.get('active_pins')} "
            f"pinned_tokens={st_drop.get('pinned_tokens')} protected={st_drop.get('protected_tokens')}",
            flush=True,
        )
    else:
        histories: list[list[dict[str, Any]]] = [
            [{"role": "system", "content": "You are a senior systems engineer reviewing code. Reply in one short sentence."}]
            for _ in range(num_agents)
        ]
        for turn in range(1, turns + 1):
            if turn > 1:
                churn_s, churn_pt = await run_background_kv_churn(
                    http_base, model, f"{run_nonce}_{arm}_t{turn}", churn_jobs, churn_tokens
                )
                print(f"  [HTTP churn t={turn}] {churn_pt} tok in {churn_s}s", flush=True)

            async def run_agent(a: int) -> dict[str, Any]:
                if turn == 1:
                    histories[a].append({
                        "role": "user",
                        "content": f"In one short sentence, name the first handler in this snapshot:\n{agent_docs[a]}",
                    })
                else:
                    tool_obs = (
                        f"Test run #{turn} output for agent {a}: 142 passed, 1 warning in "
                        f"handler_{run_nonce}_{arm}_agent_{a}_000{turn}. Reply in one short sentence."
                    )
                    histories[a].append({"role": "user", "content": tool_obs})
                res = await openai_chat_stream(
                    http_base,
                    {
                        "model": model,
                        "messages": histories[a],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": (os.environ.get("OASP_BENCH_REASONING_EFFORT", "none") != "none")},
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                histories[a].append({"role": "assistant", "content": res["text"]})
                res.pop("text", None)
                res["agent"] = a
                res["turn"] = turn
                return res

            turn_res = await asyncio.gather(*(run_agent(a) for a in range(num_agents)))
            for r in turn_res:
                per_turn_stats.append(r)
                print(
                    f"  [HTTP] turn={turn} agent={r['agent']} | TTFT={r['ttft_ms']:7.1f}ms | total={r['total_ms']:7.1f}ms "
                    f"| prompt={r['prompt_tokens']} cached={r['cached_tokens']} ({r['cache_hit_pct']:5.1f}%) "
                    f"| out={r['output_tokens']} | wire={r['wire_bytes']/1024:6.2f}KB",
                    flush=True,
                )

    resumed = [r for r in per_turn_stats if r["turn"] > 1]
    summary = {
        "arm": arm,
        "resumed_turns": len(resumed),
        "resumed_ttft_p50_ms": round(statistics.median(r["ttft_ms"] for r in resumed), 1),
        "resumed_ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in resumed), 1),
        "resumed_total_mean_ms": round(statistics.mean(r["total_ms"] for r in resumed), 1),
        "resumed_cache_hit_pct": round(
            100.0 * sum(r["cached_tokens"] for r in resumed) / max(1, sum(r["prompt_tokens"] for r in resumed)),
            2,
        ),
        "resumed_wire_kb_total": round(sum(r["wire_bytes"] for r in resumed) / 1024.0, 2),
        "all_turns": per_turn_stats,
        "kv_snapshots": kv_snapshots,
    }
    print(
        f"SUMMARY [{arm.upper()} resumed]: TTFT p50={summary['resumed_ttft_p50_ms']}ms "
        f"(mean={summary['resumed_ttft_mean_ms']}ms) | Turn mean={summary['resumed_total_mean_ms']}ms | "
        f"Cache Hit={summary['resumed_cache_hit_pct']}% | Resumed Wire={summary['resumed_wire_kb_total']}KB",
        flush=True,
    )
    return summary


# ============================================================================
# Scenario B: Eager Prefix Warmup + Multi-Branch Fan-out (C=4)
# ============================================================================

async def run_eager_fanout_ab(
    ws_url: str,
    auth_token: str,
    http_base: str,
    engine_url: str,
    model: str,
    shared_tokens: int,
    branches: int,
    max_tokens: int,
) -> dict[str, Any]:
    print(
        f"\n=== SCENARIO B: Eager Prefix Warmup + {branches}-Branch Fan-out (~{shared_tokens} shared tok) ===",
        flush=True,
    )
    nonce = f"fan{int(time.time())}"
    questions = [
        f"Branch {i}: Identify handler_{nonce}_{i:04d} budget formula in one short sentence."
        for i in range(branches)
    ]

    # Arm 1: OpenAI HTTP (4 concurrent branches sending full 16K shared repo context cold)
    http_doc = make_unique_codebase_doc(f"{nonce}_http", shared_tokens)
    t0_http = time.perf_counter()

    async def http_branch(i: int) -> dict[str, Any]:
        res = await openai_chat_stream(
            http_base,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a code auditor. Reply in one short sentence."},
                    {"role": "user", "content": f"Shared repository context:\n{http_doc}"},
                    {"role": "user", "content": questions[i]},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": (os.environ.get("OASP_BENCH_REASONING_EFFORT", "none") != "none")},
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        res.pop("text", None)
        res["branch"] = i
        return res

    http_res = await asyncio.gather(*(http_branch(i) for i in range(branches)))
    http_wall_ms = round((time.perf_counter() - t0_http) * 1000.0, 1)

    # Arm 2: OASP ctx.fork(warm="eager", pin="l1") once, then 4 concurrent delta branches
    oasp_doc = make_unique_codebase_doc(f"{nonce}_oasp", shared_tokens)
    ctrl_ws = await SimpleWS.connect(ws_url, auth_token=auth_token)
    ctrl = OaspSession(ctrl_ws)
    await ctrl.hello()
    root_ctx_id: str | None = None
    try:
        t_warm0 = time.perf_counter()
        fork_res, fork_wire = await ctrl.rpc("ctx.fork", {
            "items": [
                {"role": "system", "content": "You are a code auditor. Reply in one short sentence."},
                {"role": "user", "content": f"Shared repository context:\n{oasp_doc}"},
            ],
            "warm": "eager",
            "pin": {"tier": "l1", "ttl_ms": 120_000},
        })
        warm_ms = round((time.perf_counter() - t_warm0) * 1000.0, 1)
        root_ctx_id = fork_res["ctx_id"]
        st_warm = fetch_kv_stats(engine_url)
        print(
            f"  [OASP ctx.fork warm=eager+pin] ctx={root_ctx_id} warm_ms={warm_ms}ms "
            f"active_pins={st_warm.get('active_pins')} pinned_tokens={st_warm.get('pinned_tokens')}",
            flush=True,
        )

        # Open 4 concurrent OASP sessions sharing root_ctx_id
        branch_sessions = []
        for _ in range(branches):
            bws = await SimpleWS.connect(ws_url, auth_token=auth_token)
            bs = OaspSession(bws)
            await bs.hello()
            branch_sessions.append(bs)

        t0_oasp = time.perf_counter()
        try:
            async def oasp_branch(i: int) -> dict[str, Any]:
                res = await branch_sessions[i].submit_and_stream({
                    "model": model,
                    "ctx_id": root_ctx_id,
                    "delta": [{"role": "user", "content": questions[i]}],
                    "cache": {"read": True, "write": True},
                    "generation": {"max_output_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": os.environ.get("OASP_BENCH_REASONING_EFFORT", "none")},
                })
                res["branch"] = i
                return res

            oasp_res = await asyncio.gather(*(oasp_branch(i) for i in range(branches)))
        finally:
            for bs in branch_sessions:
                await bs.ws.close()
        oasp_fanout_wall_ms = round((time.perf_counter() - t0_oasp) * 1000.0, 1)
    finally:
        if root_ctx_id:
            try:
                await ctrl.rpc("ctx.drop", {"ctx_id": root_ctx_id, "cascade": True})
            except Exception:
                pass
        await ctrl.ws.close()
    st_post = fetch_kv_stats(engine_url)

    http_summary = {
        "wall_ms": http_wall_ms,
        "ttft_p50_ms": round(statistics.median(r["ttft_ms"] for r in http_res), 1),
        "ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in http_res), 1),
        "cache_hit_pct": round(100.0 * sum(r["cached_tokens"] for r in http_res) / max(1, sum(r["prompt_tokens"] for r in http_res)), 2),
        "wire_kb_total": round(sum(r["wire_bytes"] for r in http_res) / 1024.0, 2),
        "branches": http_res,
    }
    oasp_summary = {
        "warm_ms": warm_ms,
        "fanout_wall_ms": oasp_fanout_wall_ms,
        "end_to_end_ms": round(warm_ms + oasp_fanout_wall_ms, 1),
        "ttft_p50_ms": round(statistics.median(r["ttft_ms"] for r in oasp_res), 1),
        "ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in oasp_res), 1),
        "cache_hit_pct": round(100.0 * sum(r["cached_tokens"] for r in oasp_res) / max(1, sum(r["prompt_tokens"] for r in oasp_res)), 2),
        "fork_wire_kb": round(fork_wire / 1024.0, 2),
        "branches_wire_kb": round(sum(r["wire_bytes"] for r in oasp_res) / 1024.0, 2),
        "wire_kb_total": round((fork_wire + sum(r["wire_bytes"] for r in oasp_res)) / 1024.0, 2),
        "post_drop_active_pins": st_post.get("active_pins"),
        "branches": oasp_res,
    }
    print(
        f"  [HTTP {branches}-branch] TTFT p50={http_summary['ttft_p50_ms']}ms | wall={http_summary['wall_ms']}ms | "
        f"hit={http_summary['cache_hit_pct']}% | wire={http_summary['wire_kb_total']}KB",
        flush=True,
    )
    print(
        f"  [OASP {branches}-branch] TTFT p50={oasp_summary['ttft_p50_ms']}ms | fanout_wall={oasp_summary['fanout_wall_ms']}ms "
        f"(warm={oasp_summary['warm_ms']}ms) | hit={oasp_summary['cache_hit_pct']}% | "
        f"branch_wire={oasp_summary['branches_wire_kb']}KB (total={oasp_summary['wire_kb_total']}KB) | "
        f"post_drop_pins={oasp_summary['post_drop_active_pins']}",
        flush=True,
    )
    return {
        "http": http_summary,
        "oasp": oasp_summary,
        "branch_ttft_speedup_x": round(http_summary["ttft_p50_ms"] / max(0.1, oasp_summary["ttft_p50_ms"]), 2),
        "wire_reduction_x": round(http_summary["wire_kb_total"] / max(0.01, oasp_summary["wire_kb_total"]), 2),
    }


# ============================================================================
# Orchestration (start SGLang + Rust OASP Gateway -> run A/B -> clean teardown)
# ============================================================================

async def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    sglang_url = f"http://127.0.0.1:{args.sglang_port}"
    gateway_http = f"http://127.0.0.1:{args.gateway_port}"
    gateway_ws = f"ws://127.0.0.1:{args.gateway_port}/v1/oasp/ws"
    auth_token = "oasp-bench-token"

    # Quick warmup so CUDA graphs and JIT paths are hot for both arms equally
    print("\n=== Warmup (1 short request) ===", flush=True)
    await openai_chat_stream(
        sglang_url + "/v1",
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 4,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": (os.environ.get("OASP_BENCH_REASONING_EFFORT", "none") != "none")},
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    st0 = fetch_kv_stats(sglang_url)
    print(f"[initial KV stats] {json.dumps(st0)}", flush=True)

    # Scenario A: OpenAI HTTP first, then Native OASP (same live engine)
    openai_a = await run_kv_pressure_arm(
        "openai", gateway_ws, auth_token, sglang_url + "/v1", sglang_url, MODEL_ID,
        args.agents, args.agent_tokens, args.turns, args.churn_jobs, args.churn_tokens, args.max_tokens,
    )
    oasp_a = await run_kv_pressure_arm(
        "oasp", gateway_ws, auth_token, sglang_url + "/v1", sglang_url, MODEL_ID,
        args.agents, args.agent_tokens, args.turns, args.churn_jobs, args.churn_tokens, args.max_tokens,
    )
    scenario_a = {
        "openai": openai_a,
        "oasp": oasp_a,
        "ttft_p50_speedup_x": round(openai_a["resumed_ttft_p50_ms"] / max(0.1, oasp_a["resumed_ttft_p50_ms"]), 2),
        "ttft_mean_speedup_x": round(openai_a["resumed_ttft_mean_ms"] / max(0.1, oasp_a["resumed_ttft_mean_ms"]), 2),
        "turn_mean_speedup_x": round(openai_a["resumed_total_mean_ms"] / max(0.1, oasp_a["resumed_total_mean_ms"]), 2),
        "wire_reduction_x": round(openai_a["resumed_wire_kb_total"] / max(0.01, oasp_a["resumed_wire_kb_total"]), 1),
    }

    # Scenario B: Eager prefix warmup + multi-branch fan-out
    scenario_b = await run_eager_fanout_ab(
        gateway_ws, auth_token, sglang_url + "/v1", sglang_url, MODEL_ID,
        args.fanout_tokens, args.fanout_branches, args.max_tokens,
    )

    final_kv = fetch_kv_stats(sglang_url)
    return {
        "model": MODEL_ID,
        "config": {
            "max_total_tokens": args.max_total_tokens,
            "context_length": args.context,
            "chunk": args.chunk,
            "agents": args.agents,
            "agent_tokens": args.agent_tokens,
            "turns": args.turns,
            "churn_jobs": args.churn_jobs,
            "churn_tokens": args.churn_tokens,
            "fanout_tokens": args.fanout_tokens,
            "fanout_branches": args.fanout_branches,
            "max_tokens": args.max_tokens,
            "sm120_opt_profile": args.sm120_opt_profile,
        },
        "initial_kv_stats": st0,
        "scenario_a_kv_pressure": scenario_a,
        "scenario_b_eager_fanout": scenario_b,
        "final_kv_stats": final_kv,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default=os.environ.get("DEEPSEEK_MODEL_PATH", "/models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--python", default="/opt/sglang/bin/python3")
    ap.add_argument("--gateway-bin", default=str(ROOT / "target/release/ominix-ds4f-cuda"))
    ap.add_argument("--extra-pythonpath", default="/scratch/submission/larry_cx/.dev4gpu_deps")
    ap.add_argument("--sglang-port", type=int, default=31010)
    ap.add_argument("--gateway-port", type=int, default=18193)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--max-total-tokens", type=int, default=131072)
    ap.add_argument("--sm120-opt-profile", action="store_true")
    ap.add_argument("--phase1-graphs", action="store_true")
    ap.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"), default="none")
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--agent-tokens", type=int, default=22000)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--churn-jobs", type=int, default=8)
    ap.add_argument("--churn-tokens", type=int, default=20000)
    ap.add_argument("--fanout-tokens", type=int, default=16000)
    ap.add_argument("--fanout-branches", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--log-dir", default="/tmp/oasp_bench_logs")
    args = ap.parse_args()

    if not Path(args.gateway_bin).is_file():
        raise SystemExit(f"Missing Rust gateway binary: {args.gateway_bin} (run cargo build --release --locked --offline)")

    assert_gpus_idle(label="pre-start")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    sglang_log = (log_dir / "sglang.log").open("w")
    gw_log = (log_dir / "gateway.log").open("w")

    tmp = tempfile.TemporaryDirectory(prefix="oasp_bench_")
    auth_path = Path(tmp.name) / "auth.json"
    uds_path = Path(tmp.name) / "oasp.sock"
    auth_path.write_text(json.dumps([
        {"token": "oasp-bench-token", "principal": "bench-agent", "max_priority": 200, "max_pinned_tokens": 262144},
    ]))

    sglang_proc: subprocess.Popen | None = None
    gw_proc: subprocess.Popen | None = None
    try:
        sglang_env = os.environ.copy()
        sglang_env["NCCL_P2P_LEVEL"] = "NODE"
        sglang_env["NCCL_IB_DISABLE"] = "1"
        sglang_env.pop("NCCL_IB_HCA", None)
        if args.extra_pythonpath and Path(args.extra_pythonpath).is_dir():
            sglang_env["OMX_EXTRA_PYTHONPATH"] = args.extra_pythonpath

        sglang_cmd = [
            sys.executable,
            str(ROOT / "scripts/start_ds4f.py"),
            "--engine", "opt",
            "--oasp-kv-pin",
            "--context", str(args.context),
            "--chunk", str(args.chunk),
            "--max-total-tokens", str(args.max_total_tokens),
            "--port", str(args.sglang_port),
            "--model-path", args.model_path,
            "--python", args.python,
        ]
        if args.sm120_opt_profile:
            sglang_cmd.append("--sm120-opt-profile")
        if args.phase1_graphs:
            sglang_cmd.append("--phase1-graphs")

        print(f"[start] SGLang: {' '.join(sglang_cmd)}", flush=True)
        sglang_proc = subprocess.Popen(
            sglang_cmd,
            env=sglang_env,
            stdout=sglang_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        wait_http_json(f"http://127.0.0.1:{args.sglang_port}/v1/models", timeout_s=1200, proc=sglang_proc, name="SGLang")
        pin_probe = wait_http_json(f"http://127.0.0.1:{args.sglang_port}/v1/oasp/kv/stats", timeout_s=30, proc=sglang_proc, name="SGLang KV stats")
        print(f"[ready] SGLang UP | kv_stats={json.dumps(pin_probe)}", flush=True)

        gw_cmd = [
            args.gateway_bin,
            "--sglang-url", f"http://127.0.0.1:{args.sglang_port}",
            "--auth-config", str(auth_path),
            "--listen", f"127.0.0.1:{args.gateway_port}",
            "--uds", str(uds_path),
        ]
        print(f"[start] Rust OASP Gateway: {' '.join(gw_cmd)}", flush=True)
        gw_proc = subprocess.Popen(
            gw_cmd,
            stdout=gw_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        wait_http_json(f"http://127.0.0.1:{args.gateway_port}/readyz", timeout_s=30, proc=gw_proc, name="OASP Gateway")
        gw_stats = wait_http_json(
            f"http://127.0.0.1:{args.gateway_port}/v1/oasp/kv/stats",
            timeout_s=15,
            headers={"Authorization": "Bearer oasp-bench-token"},
            proc=gw_proc,
            name="OASP Gateway KV stats",
        )
        print(f"[ready] Rust OASP Gateway UP | gateway kv_stats={json.dumps(gw_stats)}", flush=True)

        os.environ["OASP_BENCH_REASONING_EFFORT"] = args.reasoning_effort
        results = asyncio.run(run_suite(args))
        results["reasoning_effort"] = args.reasoning_effort

        sa = results["scenario_a_kv_pressure"]
        sb = results["scenario_b_eager_fanout"]
        print("\n" + "=" * 78, flush=True)
        print("FINAL A/B COMPARISON: NATIVE OASP vs STATELESS OPENAI HTTP (8x RTX PRO 6000)", flush=True)
        print("=" * 78, flush=True)
        print(
            f"Scenario A (KV Pressure): "
            f"TTFT p50 {sa['openai']['resumed_ttft_p50_ms']}ms -> {sa['oasp']['resumed_ttft_p50_ms']}ms ({sa['ttft_p50_speedup_x']}x) | "
            f"Turn mean {sa['openai']['resumed_total_mean_ms']}ms -> {sa['oasp']['resumed_total_mean_ms']}ms ({sa['turn_mean_speedup_x']}x) | "
            f"Hit {sa['openai']['resumed_cache_hit_pct']}% -> {sa['oasp']['resumed_cache_hit_pct']}% | "
            f"Wire {sa['openai']['resumed_wire_kb_total']}KB -> {sa['oasp']['resumed_wire_kb_total']}KB ({sa['wire_reduction_x']}x)",
            flush=True,
        )
        print(
            f"Scenario B (Eager Fanout): "
            f"Branch TTFT p50 {sb['http']['ttft_p50_ms']}ms -> {sb['oasp']['ttft_p50_ms']}ms ({sb['branch_ttft_speedup_x']}x) | "
            f"Hit {sb['http']['cache_hit_pct']}% -> {sb['oasp']['cache_hit_pct']}% | "
            f"Wire {sb['http']['wire_kb_total']}KB -> {sb['oasp']['wire_kb_total']}KB ({sb['wire_reduction_x']}x)",
            flush=True,
        )
        print(f"Final KV Stats (post-drop leak check): {json.dumps(results['final_kv_stats'])}", flush=True)

        if args.out_json:
            out_path = Path(args.out_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2))
            print(f"Saved JSON report to {out_path}", flush=True)
    finally:
        kill_proc_group(gw_proc, "OASP Gateway", timeout=10)
        kill_proc_group(sglang_proc, "SGLang", timeout=20)
        sglang_log.close()
        gw_log.close()
        tmp.cleanup()
        # Wait briefly for CUDA driver to release VRAM
        for _ in range(15):
            rows = query_gpu_mem_mib()
            if all(r[1] <= 512 for r in rows):
                break
            time.sleep(1.0)
        assert_gpus_idle(label="post-teardown")


if __name__ == "__main__":
    main()
