"""0-GPU CPU unit tests for OaspEngineCtxStore and exact incremental delta tokenization."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "sglang-opt/python/sglang/srt/entrypoints/oasp_ctx_store.py"
spec = importlib.util.spec_from_file_location("oasp_ctx_store", MOD_PATH)
oasp_ctx_store = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
sys.modules["oasp_ctx_store"] = oasp_ctx_store
spec.loader.exec_module(oasp_ctx_store)


class MockDeepSeekV41Tokenizer:
    """Minimal deterministic tokenizer mimicking DeepSeek-V4.1 <think>/</think> chat template."""

    THINK_ID = 128821
    END_THINK_ID = 128822

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        tools=None,
    ):
        assert tokenize is False
        parts = []
        for idx, m in enumerate(messages):
            role = m["role"]
            content = m.get("content", "")
            if role == "system":
                parts.append(content)
            elif role == "user":
                parts.append(f"<|User|>{content}")
            elif role == "assistant":
                parts.append(f"<|Assistant|></think>{content}<|eos|>")
        if add_generation_prompt:
            parts.append("<|Assistant|><think>" if enable_thinking else "<|Assistant|></think>")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens=False):
        ids = []
        i = 0
        while i < len(text):
            if text.startswith("<think>", i):
                ids.append(self.THINK_ID)
                i += len("<think>")
            elif text.startswith("</think>", i):
                ids.append(self.END_THINK_ID)
                i += len("</think>")
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for tid in ids:
            if tid == self.THINK_ID:
                out.append("<think>")
            elif tid == self.END_THINK_ID:
                out.append("</think>")
            else:
                out.append(chr(tid))
        return "".join(out)


class TestOaspCtxStore(unittest.TestCase):
    def test_incremental_delta_exact_thinking_false(self):
        tok = MockDeepSeekV41Tokenizer()
        m1 = [
            {"role": "system", "content": "Repo snapshot " * 20},
            {"role": "user", "content": "Turn 1"},
        ]
        t1, ids1, inc1 = oasp_ctx_store.render_incremental_prompt(
            tok, m1, enable_thinking=False, parent=None
        )
        self.assertFalse(inc1)
        parent = oasp_ctx_store.StoredOaspCtx(
            ctx_id="ctx_1",
            cache_salt="s",
            dp_idx=3,
            messages=m1 + [{"role": "assistant", "content": "Reply 1"}],
            tools=[],
            enable_thinking=False,
            prompt_text=t1,
            prompt_ids=ids1,
        )
        m2 = parent.messages + [{"role": "user", "content": "Turn 2"}]
        t2, ids2, inc2 = oasp_ctx_store.render_incremental_prompt(
            tok, m2, enable_thinking=False, parent=parent
        )
        self.assertTrue(inc2)
        _, full_ids2, _ = oasp_ctx_store.render_incremental_prompt(
            tok, m2, enable_thinking=False, parent=None
        )
        self.assertEqual(ids2, full_ids2)

    def test_incremental_delta_exact_thinking_true_think_swap(self):
        tok = MockDeepSeekV41Tokenizer()
        m1 = [
            {"role": "system", "content": "Repo snapshot " * 20},
            {"role": "user", "content": "Turn 1"},
        ]
        t1, ids1, _ = oasp_ctx_store.render_incremental_prompt(
            tok, m1, enable_thinking=True, parent=None
        )
        self.assertEqual(ids1[-1], tok.THINK_ID)
        parent = oasp_ctx_store.StoredOaspCtx(
            ctx_id="ctx_1",
            cache_salt="s",
            dp_idx=1,
            messages=m1 + [{"role": "assistant", "content": "Reply 1"}],
            tools=[],
            enable_thinking=True,
            prompt_text=t1,
            prompt_ids=ids1,
        )
        m2 = parent.messages + [{"role": "user", "content": "Turn 2"}]
        _, ids2, inc2 = oasp_ctx_store.render_incremental_prompt(
            tok, m2, enable_thinking=True, parent=parent
        )
        self.assertTrue(inc2)
        _, full_ids2, _ = oasp_ctx_store.render_incremental_prompt(
            tok, m2, enable_thinking=True, parent=None
        )
        self.assertEqual(ids2, full_ids2)

    def test_store_lru_and_drop(self):
        store = oasp_ctx_store.OaspEngineCtxStore(max_entries=64)
        for i in range(70):
            store.put(
                oasp_ctx_store.StoredOaspCtx(
                    ctx_id=f"ctx_{i}",
                    cache_salt="s",
                    dp_idx=i % 8,
                    messages=[],
                    tools=[],
                    enable_thinking=False,
                    prompt_text="",
                    prompt_ids=[1, 2, 3],
                )
            )
        self.assertEqual(store.size(), 64)
        self.assertIsNone(store.get("ctx_0"))
        self.assertIsNotNone(store.get("ctx_69"))
        self.assertTrue(store.remove("ctx_69"))
        self.assertIsNone(store.get("ctx_69"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
