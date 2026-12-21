"""Pure-Python unit tests for SGLang KvPinManager (no GPU required)."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "sglang-opt/python/sglang/srt/mem_cache/kv_pin_manager.py"
spec = importlib.util.spec_from_file_location("kv_pin_manager", MOD_PATH)
kv_pin_manager = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = kv_pin_manager
spec.loader.exec_module(kv_pin_manager)
KvPinManager = kv_pin_manager.KvPinManager


class _FakeNode:
    def __init__(self, name: str):
        self.name = name
        self.lock_ref = 0


class _FakeRadixCache:
    def __init__(self, prefixes: dict[tuple[int, ...], _FakeNode]):
        self.prefixes = prefixes

    def match_prefix(self, token_ids):
        key = tuple(token_ids)
        if key in self.prefixes:
            return (list(range(len(key))), self.prefixes[key])
        return ([], None)

    def inc_lock_ref(self, node):
        node.lock_ref += 1

    def dec_lock_ref(self, node):
        node.lock_ref -= 1
        assert node.lock_ref >= 0


class KvPinManagerTests(unittest.TestCase):
    def test_pin_renew_unpin_and_lock_refs(self):
        n1 = _FakeNode("prefix1")
        cache = _FakeRadixCache({(1, 2, 3, 4): n1})
        mgr = KvPinManager(cache, max_pinned_tokens=10, default_ttl_ms=5000, max_ttl_ms=60000)

        r1 = mgr.pin("p1", [1, 2, 3, 4], principal="alice", ctx_id="ctx_1", ttl_ms=10000, now_ms=1000)
        self.assertTrue(r1["ok"])
        self.assertFalse(r1["renewed"])
        self.assertEqual(r1["pinned_tokens"], 4)
        self.assertEqual(r1["pinned_until_ms"], 11000)
        self.assertEqual(n1.lock_ref, 1)

        # Idempotent renewal must NOT increment lock_ref again
        r2 = mgr.pin("p1", [1, 2, 3, 4], principal="alice", ctx_id="ctx_1", ttl_ms=20000, now_ms=2000)
        self.assertTrue(r2["ok"])
        self.assertTrue(r2["renewed"])
        self.assertEqual(r2["pinned_until_ms"], 22000)
        self.assertEqual(n1.lock_ref, 1)

        u = mgr.unpin("p1", now_ms=3000)
        self.assertTrue(u["released"])
        self.assertEqual(u["freed_tokens"], 4)
        self.assertEqual(n1.lock_ref, 0)
        self.assertEqual(mgr.stats(now_ms=3000)["active_pins"], 0)

    def test_ttl_expiration_and_quota_enforcement(self):
        n1, n2 = _FakeNode("a"), _FakeNode("b")
        cache = _FakeRadixCache({(1, 2, 3, 4, 5, 6): n1, (7, 8, 9, 10, 11): n2})
        mgr = KvPinManager(cache, max_pinned_tokens=8, default_ttl_ms=5000, max_ttl_ms=10000)

        self.assertTrue(mgr.pin("a", [1, 2, 3, 4, 5, 6], ttl_ms=5000, now_ms=100)["ok"])
        self.assertEqual(n1.lock_ref, 1)

        # Quota exceeded while "a" (6 tokens) is still active (6 + 5 > 8)
        rej = mgr.pin("b", [7, 8, 9, 10, 11], ttl_ms=5000, now_ms=2000)
        self.assertFalse(rej["ok"])
        self.assertEqual(rej["error"], "pin_quota_exceeded")
        self.assertEqual(n2.lock_ref, 0)

        # Once "a" expires at 5100ms, pinning "b" sweeps "a" and succeeds!
        ok = mgr.pin("b", [7, 8, 9, 10, 11], ttl_ms=999999, now_ms=6000)
        self.assertTrue(ok["ok"])
        self.assertEqual(n1.lock_ref, 0)
        self.assertEqual(n2.lock_ref, 1)
        # TTL clamped to max_ttl_ms (10000)
        self.assertEqual(ok["pinned_until_ms"], 16000)

        # Uncached prefix rejected cleanly
        miss = mgr.pin("c", [99, 100], now_ms=6100)
        self.assertFalse(miss["ok"])
        self.assertEqual(miss["error"], "prefix_not_cached")

        self.assertEqual(mgr.unpin_all(), 5)
        self.assertEqual(n2.lock_ref, 0)


if __name__ == "__main__":
    unittest.main()
