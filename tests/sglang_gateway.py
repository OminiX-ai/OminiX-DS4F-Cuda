"""Run the real gateway against a local HTTP double. No GPU or model needed."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sglang-opt/python/sglang/api/v1"))
from api_types import (AbortRequest, OpenAiChatCompletionRequest, OpenAiTokenizeRequest)

BINARY = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "debug/ominix-ds4f-cuda"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
HELLO = {"protocol": "oasp/1.0-draft", "profiles": ["oasp.core.v1"]}


class Engine(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, value):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())

    def do_GET(self):
        if self.path == "/internal/kv/pin_stats":
            if getattr(self.server, "pin_enabled", False):
                self.reply({"ok": True, "active_pins": len(self.server.pins), "pinned_tokens": 0})
            else:
                self.send_error(404)
            return
        if self.path == "/v1/oasp/metrics":
            if getattr(self.server, "pin_enabled", False):
                text = (
                    f"sglang_oasp_active_pins {len(self.server.pins)}\n"
                    "sglang_oasp_warm_requests_total 2\n"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.end_headers()
                self.wfile.write(text)
            else:
                self.send_error(404)
            return
        assert self.path == "/v1/models"
        self.reply({"data": [{"id": MODEL, "max_model_len": 4096}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/internal/kv/pin":
            assert getattr(self.server, "pin_enabled", False)
            cid = body["ctx_id"]
            ttl_ms = int(body.get("ttl_ms", 60000))
            until = int(time.time() * 1000) + ttl_ms
            self.server.pins[cid] = dict(body, pinned_until_ms=until)
            self.reply({"ok": True, "ctx_id": cid, "pinned_tokens": 7, "pinned_until_ms": until})
            return
        if self.path == "/internal/kv/warm":
            assert getattr(self.server, "pin_enabled", False)
            cid = body["ctx_id"]
            msg_key = json.dumps(body.get("messages", []), sort_keys=True)
            warmed = getattr(self.server, "warmed", set())
            fast = msg_key in warmed
            warmed.add(msg_key)
            self.server.warmed = warmed
            ttl_ms = body.get("pin_ttl_ms")
            until = int(time.time() * 1000) + int(ttl_ms) if ttl_ms else None
            if ttl_ms:
                self.server.pins[cid] = dict(body, pinned_until_ms=until)
            self.reply({"ok": True, "ctx_id": cid, "warm_fast_path": fast, "prompt_tokens": 7, "cached_tokens": 7, "pinned": bool(ttl_ms), "pinned_tokens": 7 if ttl_ms else 0, "pinned_until_ms": until})
            return
        if self.path == "/internal/kv/unpin":
            assert getattr(self.server, "pin_enabled", False)
            cid = body["ctx_id"]
            existed = self.server.pins.pop(cid, None) is not None
            self.reply({"ok": True, "ctx_id": cid, "released": existed})
            return
        cls = {"/abort_request": AbortRequest, "/tokenize": OpenAiTokenizeRequest,
               "/v1/chat/completions": OpenAiChatCompletionRequest}[self.path]
        decoded = cls.from_json_value(body).to_json_value()
        assert (body.keys() - {"priority"}) <= decoded.keys()
        if self.path == "/abort_request":
            assert not body["abort_all"]
            self.server.aborts.append(body["rid"])
            self.server.hold.set()
            self.reply({})
            return
        assert body["model"] == MODEL
        if self.path == "/tokenize":
            self.reply({"count": 7, "tokens": list(range(7))})
            return
        self.server.calls.append(body)
        prompt = body["messages"][-1]["content"]
        if prompt == "error":
            self.send_error(503)
            return
        if not body.get("stream", False):
            self.reply({
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 1},
            })
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def frame(value):
            wire = ("data: " + json.dumps(value, ensure_ascii=False) + "\r\n\r\n").encode()
            split = wire.find("好".encode()) + 1
            self.wfile.write(wire[:split])
            self.wfile.write(wire[split:])

        if body["messages"][0].get("content","").startswith("You are a concise testing assistant."):
            calls=[]
            if prompt.startswith("Call read_code") or prompt.startswith("ERROR:"):
                names=["alpha","beta"] if "alpha and beta" in prompt else ["alpha"]
                for i,name in enumerate(names):
                    calls.append({"index":i,"id":"call_"+name,"type":"function",
                                  "function":{"name":"read_code","arguments":json.dumps(dict(file=name))}})
                answer={"tool_calls":calls}
            elif body['messages'][-1]['role']=='tool':
                values={m["tool_call_id"]:m["content"] for m in body["messages"] if m["role"]=="tool"}
                answer={"content":" ".join(values[k] for k in sorted(values))}
            elif prompt.startswith("Return the exact"):
                answer={"content":body["messages"][1]["content"].split()[1].strip(".")}
            else:
                answer={"content":"OK"}
            if prompt.startswith("Write an extensive"):
                time.sleep(.25)
                return
            frame({"choices":[{"index":0,"delta":answer}]})
            frame({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls" if calls else "stop"}]})
            frame({"choices":[],"usage":{"prompt_tokens":16,"completion_tokens":4}})
            self.wfile.write(b"data: [DONE]\n\n")
            return
        if prompt == "use tool":
            for call in ({"index":0,"id":"f1","type":"function","function":{"name":"lookup","arguments":"{"}},
                         {"index":0,"function":{"arguments":"}"}}):
                frame({"choices":[{"index":0,"delta":{"tool_calls":[call]}}]})
            frame({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]})
            frame({"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":4}})
            self.wfile.write(b"data: [DONE]\n\n")
            return
        frame({"choices": [{"index": 0, "delta": {"content": "好"}}]})
        if prompt == "wait":
            self.server.hold.wait(6)
            return
        if prompt == "truncated":
            return
        frame({"choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": "stop"}]})
        frame({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2,
                                          "prompt_tokens_details": {"cached_tokens": 5}}})
        self.wfile.write(b"data: [DONE]\n\n")


class Rpc:
    def __init__(self, send, receive):
        self.send, self.receive, self.seq, self.events = send, receive, 0, []
        self.hello = self.call("oasp/hello", **HELLO)

    def call(self, method, expect=None, **params):
        self.seq += 1
        self.send(json.dumps({"jsonrpc": "2.0", "id": self.seq, "method": method, "params": params}))
        while True:
            frame = json.loads(self.receive())
            if frame.get("method") == "engine/state":
                continue
            if frame.get("method") == "task/event":
                self.events.append(frame["params"])
                continue
            assert frame["id"] == self.seq, frame
            if expect:
                assert frame["error"]["code"] == expect, frame
                return
            assert "error" not in frame, frame
            return frame["result"]

    def until(self, tid, end):
        while True:
            found = [e for e in self.events if e["task_id"] == tid]
            if found and found[-1]["type"] in end:
                return found
            frame = json.loads(self.receive())
            if frame.get("method") == "task/event":
                self.events.append(frame["params"])

    def finish(self, tid):
        return self.until(tid, ("task.completed", "task.cancelled", "task.failed"))[-1]


class Gateway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        cls.addClassCleanup(tmp.cleanup)
        cls.engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        cls.addClassCleanup(cls.engine.server_close)
        cls.addClassCleanup(cls.engine.shutdown)
        threading.Thread(target=cls.engine.serve_forever, daemon=True).start()
        cls.engine.hold = threading.Event()
        cls.addClassCleanup(cls.engine.hold.set)
        cls.engine.calls, cls.engine.aborts = [], []
        path = Path(tmp.name)
        auth = path / "auth.json"
        auth.write_text(json.dumps([dict(token=t, principal=t, max_priority=200) for t in ("alice", "bob")]))
        cls.uds = str(path / "gateway.sock")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.address = "127.0.0.1:" + str(s.getsockname()[1])
        cls.cmd = [str(BINARY), "--sglang-url", "http://127.0.0.1:" + str(cls.engine.server_port),
                   "--auth-config", str(auth), "--listen", cls.address, "--uds", cls.uds]
        cls.env = dict(os.environ)
        cls.env.pop("SGLANG_API_KEY", None)
        cls.proc = subprocess.Popen(cls.cmd, env=cls.env)
        cls.addClassCleanup(cls.stop)
        for _ in range(200):
            if cls.proc.poll() is not None:
                raise RuntimeError("gateway did not start")
            if Path(cls.uds).exists():
                return
            time.sleep(.02)
        raise TimeoutError("no gateway")

    @classmethod
    def stop(cls):
        if cls.proc.poll() is None:
            cls.proc.send_signal(signal.SIGINT)
            try:
                cls.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait()
                raise

    def client(self, token="alice"):
        ws = connect("ws://" + self.address + "/v1/oasp/ws",
                     additional_headers={"Authorization": "Bearer " + token}, proxy=None)
        self.addCleanup(ws.close)
        client = Rpc(ws.send, lambda: ws.recv(timeout=4))
        client.close = ws.close
        return client

    def test_branches_cancel_and_replay(self):
        self.engine.hold.clear()
        a = self.client()
        self.assertEqual(a.hello["models"][0]["context_window"], 4096)
        ctx = a.call("ctx.fork", items="root", idempotency_key="root-key")["ctx_id"]
        self.assertEqual(a.call("ctx.fork", items="root", idempotency_key="root-key")["ctx_id"], ctx)
        tid = a.call("task.submit", ctx_id=ctx, delta="wait")["task_id"]
        a.until(tid, ("task.delta",))
        self.client("bob").call("task.cancel", task_id=tid, expect=-32003)
        other = a.call("task.submit", ctx_id=ctx, delta="sibling")["task_id"]
        out = a.finish(other)
        self.assertEqual(out["type"], "task.completed")
        self.assertEqual(out["usage"]["input_tokens_details"]["cached_tokens"], 5)
        self.assertEqual(out["output"][0]["content"][0]["text"], "好!")
        self.assertEqual([m["content"] for m in self.engine.calls[-1]["messages"]], ["root","sibling"])
        self.assertEqual(self.engine.calls[-1]["cache_salt"], self.engine.calls[-2]["cache_salt"])
        a.call("task.cancel", task_id=tid)
        self.assertEqual(a.finish(tid)["type"], "task.cancelled")
        self.assertEqual(self.engine.aborts[-1], tid)
        b = self.client()
        b.call("task.attach", task_id=other, after_seq=1)
        events = b.until(other, ("task.completed",))
        self.assertEqual([v["seq"] for v in events], [2, 3, 4])
        self.assertEqual(b.call("ctx.inspect", ctx_id=ctx)["token_count"], 7)
        self.assertEqual(b.call("ctx.drop", ctx_id=ctx, cascade=True)["freed_tokens_est"], 0)
        b.call("ctx.inspect", ctx_id=out["output_ctx_id"], expect=-32010)

    def test_disconnect_while_active_then_cancel(self):
        self.engine.hold.clear()
        a = self.client()
        tid = a.call("task.submit", delta="wait")["task_id"]
        a.until(tid, ("task.delta",))
        a.close()
        b = self.client()
        b.call("task.attach", task_id=tid, after_seq=1)
        self.assertEqual(b.until(tid, ("task.delta",))[0]["seq"], 2)
        b.call("task.cancel", task_id=tid)
        self.assertEqual(b.finish(tid)["type"], "task.cancelled")
        self.assertEqual(self.engine.aborts[-1], tid)

    def test_group_race_stops_sibling(self):
        self.engine.hold.clear()
        a = self.client()
        gid = a.call("group.create", policy="race")["group_id"]
        slow = a.call("task.submit", delta="wait", group_id=gid)["task_id"]
        a.until(slow, ("task.delta",))
        fast = a.call("task.submit", delta="finish", group_id=gid)["task_id"]
        self.assertEqual(a.finish(fast)["type"], "task.completed")
        self.assertEqual(a.finish(slow)["type"], "task.cancelled")
        self.assertEqual(self.engine.aborts[-1], slow)
        self.assertEqual(a.call("group.status", group_id=gid)["winner_task_ids"], [fast])
        a.call("task.submit", delta="late", group_id=gid, expect=-32014)

    def test_retry_and_acl(self):
        a = self.client()
        start = len(self.engine.calls)
        p = dict(delta="once", idempotency_key="retry")
        tid = a.call("task.submit", **p)["task_id"]
        a.finish(tid)
        self.assertTrue(self.client().call("task.submit", **p)["deduplicated"])
        self.assertEqual(len(self.engine.calls), start + 1)
        b = self.client("bob")
        b.call("task.attach", task_id=tid, after_seq=0, expect=-32003)
        b.finish(b.call("task.submit", **p)["task_id"])
        self.assertNotEqual(self.engine.calls[-1]["cache_salt"],self.engine.calls[-2]["cache_salt"])

    def test_agent_sandbox_scenarios(self):
        if not (ROOT / 'tests/phase1/tools/agent.py').is_file() or not (ROOT / 'ops/phase1/link.py').is_file():
            self.skipTest('internal phase1 sandbox suite not present')
        from unittest.mock import patch
        sys.path.insert(0,str(ROOT/'tests/phase1/tools'))
        import agent
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'tls').mkdir()
            (root/'tls/auth.json').write_text(json.dumps([dict(token=t) for t in ("alice","bob")]))
            def connect_mock(url,**kwargs):
                kwargs.pop("ssl")
                return connect("ws://"+self.address+"/v1/oasp/ws",**kwargs)
            with patch.object(agent,"P",root), patch.object(agent,"TLS_DIR",root/"tls"), patch.object(agent,"connect",connect_mock), patch.object(agent,"tls",return_value=None):
                job=dict(id="sandbox-simulation")
                out=agent.run(job)
                self.assertEqual(len(out["records"]),12)
                self.assertTrue(out["ok"],[r.get("error") for r in out["records"] if not r["ok"]])
                before=len(self.engine.calls)
                self.assertEqual(out,agent.run(job))
                self.assertEqual(before,len(self.engine.calls))

    def test_agent_tool_roundtrip(self):
        a = self.client()
        tools = [{"type":"function","name":"lookup","parameters":{"type":"object","properties":{}}}]
        ctx = a.call("ctx.fork", items="root", tools=tools)["ctx_id"]
        t = a.call("task.submit", ctx_id=ctx, delta="use tool")["task_id"]
        out = a.finish(t)
        self.assertEqual(out["output"], [{"type":"function_call","name":"lookup","call_id":"f1","arguments":"{}"}])
        event = next(e for e in a.events if e.get("kind")=="tool_call")
        self.assertEqual(event["call_id"],"f1")
        delta = [{"type":"function_call_output","call_id":"f1","output":"42"}]
        tail = a.call("task.submit", ctx_id=out["output_ctx_id"],delta=delta)["task_id"]
        self.assertEqual(a.finish(tail)["type"],"task.completed")
        last=self.engine.calls[-1]
        self.assertEqual(last["messages"][-2]["tool_calls"][0]["id"],"f1")
        self.assertEqual(last["messages"][-1]["tool_call_id"],"f1")
        self.assertEqual(last["tools"][0]["function"]["name"],"lookup")
        a.call("task.submit",delta="x",generation={"tools":[{}]}, expect=-32602)

    def test_reject_unavailable_controls(self):
        a = self.client()
        a.call("ctx.fork", items="x", warm="eager", expect=-32602)
        a.call("task.submit", delta="x", cache={"write":False}, expect=-32602)
        a.call("task.submit", delta="x", schedule={"priority":200}, expect=-32602)
        cid = a.call("ctx.fork", items="x", warm="lazy")["ctx_id"]
        a.call("ctx.pin", ctx_id=cid, ttl_ms=6000, expect=-32601)

    def test_disconnect_and_http_error_fail(self):
        a = self.client()
        for text in ("truncated", "error"):
            event = a.finish(a.call("task.submit", delta=text)["task_id"])
            self.assertEqual(event["type"], "task.failed")

    def test_uds(self):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(4)
            s.connect(self.uds)
            with s.makefile("r") as f:
                a = Rpc(lambda x:s.sendall((x+"\n").encode()), f.readline)
                self.assertEqual(a.finish(a.call("task.submit", delta="uds")["task_id"])["type"],
                                 "task.completed")

    def test_responses(self):
        def post(**p):
            req = Request("http://"+self.address+"/v1/responses", json.dumps(p).encode(),
                          {"Content-Type":"application/json", "Authorization":"Bearer alice"})
            with urlopen(req, timeout=4) as response:
                return json.load(response)
        first = post(input="start")
        post(previous_response_id=first["id"], input="next")
        self.assertEqual([m["content"] for m in self.engine.calls[-1]["messages"]], ["start","好!","next"])

    def test_rust_sdk_ws_and_uds(self):
        binary = BINARY.with_name("sglang-check")
        if not binary.exists():
            self.skipTest("build tests/sdk-interop --bin sglang-check for SDK checks")
        for url in ("http://"+self.address, "unix://"+self.uds):
            with self.subTest(transport=url.split(":")[0]):
                env = dict(self.env, OASP_LIVE_URL=url, OASP_LIVE_KEY="alice")
                if url.startswith("unix:"):
                    env.pop("OASP_LIVE_KEY")
                output = subprocess.run([binary], env=env, capture_output=True, timeout=10)
                self.assertEqual(output.returncode,0,output.stderr)
                self.assertIn(b"cascade passed", output.stdout)

    def test_existing_uds_path_survives(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            path = Path(directory) / "existing"
            path.write_text("preserve")
            cmd = list(self.cmd)
            cmd[cmd.index("--uds")+1] = str(path)
            cmd[cmd.index("--listen")+1] = "127.0.0.1:0"
            proc = subprocess.run(cmd, env=self.env, capture_output=True, timeout=4)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b"UDS path already exists", proc.stderr)
            self.assertEqual(path.read_text(),"preserve")

    def test_wrong_model(self):
        r = subprocess.run(self.cmd + ["--model-id","missing"],env=self.env,capture_output=True,timeout=5)
        self.assertNotEqual(r.returncode,0)
        self.assertIn(b"not advertised", r.stderr)

    def test_kv_pin_hint_unpin_when_backend_supports_pin(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
            engine.pin_enabled = True
            engine.pins = {}
            engine.calls, engine.aborts = [], []
            engine.hold = threading.Event()
            threading.Thread(target=engine.serve_forever, daemon=True).start()
            self.addCleanup(engine.server_close)
            self.addCleanup(engine.shutdown)

            p = Path(tmp)
            auth = p / "auth.json"
            auth.write_text(json.dumps([dict(token="alice", principal="alice", max_priority=200, max_pinned_tokens=10)]))
            uds = str(p / "pin.sock")
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                addr = "127.0.0.1:" + str(s.getsockname()[1])
            proc = subprocess.Popen(
                [str(BINARY), "--sglang-url", f"http://127.0.0.1:{engine.server_port}",
                 "--auth-config", str(auth), "--listen", addr, "--uds", uds],
                env=self.env,
            )
            self.addCleanup(lambda: (proc.terminate(), proc.wait(timeout=4)) if proc.poll() is None else None)
            for _ in range(200):
                if Path(uds).exists():
                    break
                time.sleep(0.02)
            ws = connect("ws://" + addr + "/v1/oasp/ws",
                         additional_headers={"Authorization": "Bearer alice"}, proxy=None)
            self.addCleanup(ws.close)
            a = Rpc(ws.send, lambda: ws.recv(timeout=4))

            c1 = a.call("ctx.fork", items="prefix-a")["ctx_id"]
            c2 = a.call("ctx.fork", items="prefix-b")["ctx_id"]
            pin_res = a.call("ctx.pin", ctx_id=c1, tier="l1", ttl_ms=15000)
            self.assertTrue(pin_res["ok"])
            self.assertEqual(pin_res["tier"], "l1")
            self.assertEqual(pin_res["pinned_tokens"], 7)
            self.assertIn(c1, engine.pins)
            insp = a.call("ctx.inspect", ctx_id=c1)
            self.assertEqual(insp["tier"], "l1")
            self.assertGreater(insp["pinned_until_ms"], 0)

            # Second pin exceeds principal max_pinned_tokens (7 + 7 > 10)
            a.call("ctx.pin", ctx_id=c2, tier="l1", ttl_ms=15000, expect=-32003)

            # ctx.hint(tool_wait) applies real l1 pin (both legacy hint= and Ascend state=/eta_ms=/target_tier= forms)
            hint_res = a.call("ctx.hint", ctx_id=c1, state="tool_wait", eta_ms=25000, target_tier="l1")
            self.assertTrue(hint_res["applied"])
            self.assertEqual(hint_res["tier"], "l1")

            # Gateway /v1/oasp/kv/stats proxies SGLang stats
            req = Request("http://" + addr + "/v1/oasp/kv/stats", headers={"Authorization": "Bearer alice"})
            with urlopen(req, timeout=4) as resp:
                stats = json.load(resp)
            self.assertTrue(stats["ok"])
            self.assertEqual(stats["active_pins"], 1)

            # Unpin releases lease on backend and drops tier back to cold
            unpin_res = a.call("ctx.unpin", ctx_id=c1)
            self.assertTrue(unpin_res["ok"])
            self.assertNotIn(c1, engine.pins)
            self.assertEqual(a.call("ctx.inspect", ctx_id=c1)["tier"], "cold")

            # task.submit with cache.pin_ttl_ms pins output_ctx_id and unpins replaced parent_ctx_id
            t1 = a.call("task.submit", delta="turn1", cache={"read": True, "write": True, "pin_ttl_ms": 60000},
                        generation={"reasoning_effort": "none"})["task_id"]
            out1 = a.finish(t1)
            ctx1 = out1["output_ctx_id"]
            self.assertIn(ctx1, engine.pins)
            t2 = a.call("task.submit", ctx_id=ctx1, delta="turn2", cache={"read": True, "write": True, "pin_ttl_ms": 60000},
                        generation={"reasoning_effort": "none"})["task_id"]
            out2 = a.finish(t2)
            ctx2 = out2["output_ctx_id"]
            self.assertNotIn(ctx1, engine.pins)
            self.assertIn(ctx2, engine.pins)

            # ctx.drop releases physical pin on backend
            a.call("ctx.drop", ctx_id=ctx1, cascade=True)
            self.assertEqual(len(engine.pins), 0)

            # ctx.fork(warm="eager", pin={"tier": "l1"}) warms via /internal/kv/warm & fast-paths on repeat
            warm_ctx = a.call("ctx.fork", items="shared-repo", warm="eager", pin={"tier": "l1", "ttl_ms": 30000})
            self.assertEqual(warm_ctx["tier"], "l1")
            self.assertFalse(warm_ctx["warm_fast_path"])
            self.assertGreater(warm_ctx["pinned_until_ms"], 0)
            self.assertIn(warm_ctx["ctx_id"], engine.pins)
            a.call("ctx.drop", ctx_id=warm_ctx["ctx_id"], cascade=True)
            warm_ctx2 = a.call("ctx.fork", items="shared-repo", warm="eager", pin={"tier": "l1", "ttl_ms": 30000})
            self.assertTrue(warm_ctx2["warm_fast_path"])
            a.call("ctx.drop", ctx_id=warm_ctx2["ctx_id"], cascade=True)
            self.assertEqual(len(engine.pins), 0)

            # pin_on_tool_calls_ttl_ms pins ONLY on tool_calls and auto-releases on final stop!
            tools = [{"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}]
            c_root = a.call("ctx.fork", items="root", tools=tools)["ctx_id"]
            t_tc = a.call("task.submit", ctx_id=c_root, delta="use tool",
                          cache={"read": True, "write": True, "pin_on_tool_calls_ttl_ms": 30000})["task_id"]
            out_tc = a.finish(t_tc)
            tc_ctx = out_tc["output_ctx_id"]
            self.assertIn(tc_ctx, engine.pins)
            self.assertTrue(out_tc["cache_retention"]["pinned"])
            t_stop = a.call("task.submit", ctx_id=tc_ctx,
                            delta=[{"type": "function_call_output", "call_id": "f1", "output": "42"}],
                            cache={"read": True, "write": True, "pin_on_tool_calls_ttl_ms": 30000})["task_id"]
            out_stop = a.finish(t_stop)
            self.assertEqual(len(engine.pins), 0)
            self.assertFalse(out_stop["cache_retention"]["pinned"])

            # Phase 4: schedule.priority & schedule.class forwarding + clamping + GET /metrics
            sub_hi = a.call("task.submit", delta="hi prio",
                            schedule={"class": "interactive", "priority": 250})
            self.assertTrue(sub_hi["priority_forwarded"])
            self.assertEqual(sub_hi["effective_schedule"]["priority"], 200)
            self.assertTrue(sub_hi["effective_schedule"]["clamped"])
            a.finish(sub_hi["task_id"])
            self.assertEqual(engine.calls[-1]["priority"], 200)

            sub_bg = a.call("task.submit", delta="bg prio",
                            schedule={"class": "background"})
            self.assertTrue(sub_bg["priority_forwarded"])
            self.assertEqual(sub_bg["effective_schedule"]["priority"], 20)
            a.finish(sub_bg["task_id"])
            self.assertEqual(engine.calls[-1]["priority"], 20)

            with urlopen("http://" + addr + "/metrics", timeout=4) as resp:
                self.assertEqual(resp.status, 200)
                mtext = resp.read().decode()
            self.assertIn("oasp_gateway_stored_contexts ", mtext)
            self.assertIn("oasp_gateway_pinned_tokens ", mtext)
            self.assertIn("sglang_oasp_active_pins ", mtext)


if __name__ == "__main__":
    unittest.main(verbosity=2)
