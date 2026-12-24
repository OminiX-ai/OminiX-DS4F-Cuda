#!/usr/bin/env python3
"""CPU-only end-to-end verification of `gaac-baseline/bench/replay_official.py`
against the real compiled `ominix-ds4f-cuda` Rust OASP gateway + a 2-DP mock
SGLang backend implementing `/v1/oasp/*` and `/v1/chat/completions`.

Verifies (zero GPU needed, ~10s):
  1. `gaac-baseline` runs `--protocol both` with `requests_failed == 0`,
     `short_output_ratio == 0.0`, and `oasp_pin_fallbacks == 0`.
  2. `ignore_eos=True` and integer `reasoning_effort=75` arrive intact at
     SGLang `/v1/oasp/chat`.
  3. Multi-turn chains stay 100% DP-sticky, send delta-only continuations
     (`parent_ctx_id` + `delta_messages`), and use atomic inline pinning
     (`store_prompt_only=True`, `pin_ttl_ms > 0`).
  4. Dynamic multi-DP routing spreads concurrent chains across DP0 and DP1.
  5. Post-level `cleanup_oasp_level` leaves 0 active pins and 0 stored contexts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class MockSglangState:
    def __init__(self, dp_size: int = 2) -> None:
        self.lock = threading.Lock()
        self.dp_size = dp_size
        self.ctx_store: dict[str, dict[str, Any]] = {}
        self.pins: dict[str, int] = {}
        self.oasp_chat_calls: list[dict[str, Any]] = []
        self.http_chat_calls: list[dict[str, Any]] = []
        self.flush_calls = 0


def make_handler(state: MockSglangState):
    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            import socket
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                                "max_model_len": 262144,
                            }
                        ],
                    },
                )
                return
            if self.path == "/internal/kv/pin_stats":
                with state.lock:
                    ranks = []
                    for r in range(state.dp_size):
                        dp_pins = sum(1 for d in state.pins.values() if d == r)
                        ranks.append(
                            {
                                "dp_idx": r,
                                "ok": True,
                                "active_pins": dp_pins,
                                "pinned_tokens": dp_pins * 1000,
                                "max_pinned_tokens": 2097152,
                                "kv_total_tokens": 262144,
                                "kv_used_tokens": 1000 + dp_pins * 1000,
                                "kv_free_tokens": 261144 - dp_pins * 1000,
                                "num_running_reqs": 0,
                                "num_waiting_reqs": 0,
                            }
                        )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "dp_size": state.dp_size,
                            "active_pins": len(state.pins),
                            "stored_contexts": len(state.ctx_store),
                            "ranks": ranks,
                        },
                    )
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"error": f"unknown GET {self.path}"})

        def do_POST(self) -> None:
            body = self._read_json()
            if self.path == "/flush_cache":
                with state.lock:
                    state.flush_calls += 1
                self._send_json(200, {"ok": True})
                return
            if self.path == "/tokenize":
                self._send_json(200, {"count": 1024})
                return
            if self.path == "/internal/kv/unpin":
                cid = str(body.get("ctx_id") or "")
                drop_ctx = bool(body.get("drop", body.get("drop_ctx", False)))
                with state.lock:
                    released = state.pins.pop(cid, None) is not None
                    if drop_ctx:
                        state.ctx_store.pop(cid, None)
                self._send_json(200, {"ok": True, "released": released})
                return
            if self.path == "/internal/kv/pin":
                cid = str(body.get("ctx_id") or "")
                dp = int(body.get("routed_dp_rank") or 0)
                with state.lock:
                    state.pins[cid] = dp
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "dp_idx": dp,
                        "pinned_tokens": 1024,
                        "pinned_until_ms": int(time.time() * 1000) + int(body.get("ttl_ms", 60000)),
                    },
                )
                return
            if self.path in ("/v1/oasp/chat", "/v1/chat/completions"):
                is_oasp = self.path == "/v1/oasp/chat"
                max_tok = int(body.get("max_tokens") or 16)
                out_text = "魅" * max_tok
                dp = body.get("routed_dp_rank")
                if dp is None:
                    hdr = self.headers.get("X-Data-Parallel-Rank")
                    dp = int(hdr) if hdr is not None else 0
                else:
                    dp = int(dp)
                parent_ctx_id = str(body.get("parent_ctx_id") or "")
                output_ctx_id = str(body.get("output_ctx_id") or "")
                pin_ttl_ms = body.get("pin_ttl_ms")
                with state.lock:
                    parent = state.ctx_store.get(parent_ctx_id) if parent_ctx_id else None
                    if is_oasp:
                        state.oasp_chat_calls.append(
                            {
                                "parent_ctx_id": parent_ctx_id,
                                "parent_found": parent is not None,
                                "parent_dp": parent["dp"] if parent else None,
                                "dp": dp,
                                "output_ctx_id": output_ctx_id,
                                "delta_len": len(body.get("delta_messages") or []),
                                "has_full_messages": "messages" in body,
                                "ignore_eos": body.get("ignore_eos"),
                                "chat_template_kwargs": body.get("chat_template_kwargs"),
                                "store_prompt_only": body.get("store_prompt_only"),
                                "pin_ttl_ms": pin_ttl_ms,
                            }
                        )
                        if output_ctx_id:
                            state.ctx_store[output_ctx_id] = {"dp": dp}
                        if pin_ttl_ms and output_ctx_id:
                            state.pins[output_ctx_id] = dp
                    else:
                        state.http_chat_calls.append(
                            {
                                "messages_len": len(body.get("messages") or []),
                                "ignore_eos": body.get("ignore_eos"),
                                "chat_template_kwargs": body.get("chat_template_kwargs"),
                            }
                        )

                prompt_toks = 2048
                cached_toks = 1900 if (not is_oasp or parent is not None) else 1100
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def send_sse(obj: Any) -> None:
                    if obj == "[DONE]":
                        self.wfile.write(b"data: [DONE]\n\n")
                    else:
                        self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                # Emit content in 2 chunks to exercise TTFT + TPOT streaming
                half = max(1, max_tok // 2)
                send_sse(
                    {
                        "id": "cmpl-mock",
                        "choices": [{"index": 0, "delta": {"content": out_text[:half]}, "finish_reason": None}],
                    }
                )
                send_sse(
                    {
                        "id": "cmpl-mock",
                        "choices": [{"index": 0, "delta": {"content": out_text[half:]}, "finish_reason": "length"}],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": max_tok,
                            "total_tokens": prompt_toks + max_tok,
                            "prompt_tokens_details": {"cached_tokens": cached_toks},
                        },
                    }
                )
                if is_oasp:
                    send_sse(
                        {
                            "oasp_pin": {
                                "handled": True,
                                "pinned": bool(pin_ttl_ms and output_ctx_id),
                                "dp_idx": dp,
                                "pinned_tokens": prompt_toks if pin_ttl_ms else 0,
                                "pinned_until_ms": int(time.time() * 1000) + int(pin_ttl_ms or 0),
                            }
                        }
                    )
                send_sse("[DONE]")
                return
            self._send_json(404, {"error": f"unknown POST {self.path}"})

    return Handler


def main() -> None:
    ominix_bin = Path(
        os.environ.get(
            "OMINIX_BIN",
            "/scratch/merge_cmp_20261224/merged_ominix/target/release/ominix-ds4f-cuda",
        )
    )
    baseline_dir = Path(
        os.environ.get("GAAC_BASELINE_DIR", "/scratch/merge_cmp_20261224/gaac-baseline")
    )
    assert ominix_bin.exists(), f"Missing binary: {ominix_bin}"
    assert (baseline_dir / "bench/replay_official.py").exists(), f"Missing baseline: {baseline_dir}"

    state = MockSglangState(dp_size=2)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    mock_port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    gw_port = 18293
    with tempfile.TemporaryDirectory(prefix="gaac_oasp_e2e_") as td:
        td_path = Path(td)
        auth_file = td_path / "auth.json"
        auth_file.write_text(
            json.dumps(
                [
                    {
                        "token": "dev-local-token",
                        "principal": "gaac-e2e",
                        "max_priority": 200,
                        "max_pinned_tokens": 2097152,
                    }
                ]
            ),
            encoding="utf-8",
        )
        out_dir = td_path / "out"
        gw = subprocess.Popen(
            [
                str(ominix_bin),
                "--listen",
                f"127.0.0.1:{gw_port}",
                "--sglang-url",
                f"http://127.0.0.1:{mock_port}",
                "--model-id",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--auth-config",
                str(auth_file),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # Wait for gateway /health
            deadline = time.time() + 15.0
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.2)
            else:
                raise RuntimeError(f"Gateway did not become ready: {gw.stderr.read() if gw.stderr else ''}")

            cmd = [
                sys.executable,
                str(baseline_dir / "bench/replay_official.py"),
                "--protocol",
                "both",
                "--api-base",
                f"http://127.0.0.1:{mock_port}/v1",
                "--oasp-url",
                f"ws://127.0.0.1:{gw_port}/v1/oasp/ws",
                "--api-key",
                "dev-local-token",
                "--model",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--concurrency",
                "1,4",
                "--base-sessions",
                "4",
                "--turns-per-chain",
                "2",
                "--min-chains",
                "4",
                "--max-chains",
                "4",
                "--out-dir",
                str(out_dir),
                "--label",
                "e2e-mock",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            print(res.stdout)
            if res.returncode != 0:
                print(res.stderr, file=sys.stderr)
                raise RuntimeError(f"replay_official.py failed with rc={res.returncode}")

            data = json.loads((out_dir / "results_all.json").read_text(encoding="utf-8"))
            rows = data["results"]
            assert len(rows) == 4, f"Expected 4 rows (2 protocols x 2 C), got {len(rows)}"
            for row in rows:
                assert row["requests_failed"] == 0, f"Failed requests in row: {row}"
                assert row["short_output_ratio"] == 0.0, f"Short output in row: {row}"
                assert row["finish_length_ratio"] == 1.0, f"Non-length finish in row: {row}"
                if row["protocol"] == "oasp":
                    assert not row.get("degraded_pin"), f"Pin degraded in row: {row}"
                    assert not row.get("degraded_submit_fields"), f"Submit degraded in row: {row}"

            with state.lock:
                calls = list(state.oasp_chat_calls)
                remaining_pins = dict(state.pins)
                remaining_ctxs = dict(state.ctx_store)

            assert len(calls) == 16, f"Expected 16 OASP chat turns (2 levels x 4 chains x 2 turns), got {len(calls)}"
            # Check ignore_eos & integer reasoning_effort=75 on every call
            for c in calls:
                assert c["ignore_eos"] is True, f"ignore_eos missing: {c}"
                ctk = c["chat_template_kwargs"] or {}
                assert ctk.get("reasoning_effort") == 75, f"reasoning_effort!=75: {c}"
                assert c["store_prompt_only"] is True, f"store_prompt_only!=True: {c}"
                assert c["pin_ttl_ms"] and c["pin_ttl_ms"] > 0, f"missing inline pin_ttl_ms: {c}"

            # Check incremental delta continuations (8 of 16 turns are turn 1 continuations)
            cont_calls = [c for c in calls if c["parent_ctx_id"]]
            assert len(cont_calls) == 8, f"Expected 8 delta continuations, got {len(cont_calls)}"
            for c in cont_calls:
                assert c["parent_found"] is True, f"parent ctx missing in store: {c}"
                assert c["dp"] == c["parent_dp"], f"DP stickiness broken: {c}"
                assert c["delta_len"] == 2, f"Expected 2 delta messages [assistant, user], got {c}"
                assert c["has_full_messages"] is False, f"Sent full messages instead of delta: {c}"

            # Check dynamic multi-DP spread across DP0 and DP1
            dps_used = {c["dp"] for c in calls}
            assert dps_used == {0, 1}, f"Expected both DP0 and DP1 used, got {dps_used}"

            # Check zero leaked pins AND zero leaked ctx_store entries!
            assert len(remaining_pins) == 0, f"Leaked pins: {remaining_pins}"
            assert len(remaining_ctxs) == 0, f"Leaked ctx_store entries: {remaining_ctxs}"

            print(
                f"GAAC_BASELINE_OASP_E2E_PASS: "
                f"oasp_calls={len(calls)} delta_continuations={len(cont_calls)} "
                f"dps_used={sorted(dps_used)} remaining_pins=0 remaining_ctxs=0"
            )
        finally:
            gw.terminate()
            try:
                gw.wait(timeout=5)
            except subprocess.TimeoutExpired:
                gw.kill()
            server.shutdown()


if __name__ == "__main__":
    main()
