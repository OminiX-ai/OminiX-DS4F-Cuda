"""CPU unit tests for Bug #1: DeepseekV2MoE must honor skip_shared_experts=True
during CUDA-graph capture instead of entering dual-stream paths that re-run
shared_experts on top of MoeRowTransport's local shared expert."""

from types import SimpleNamespace

import torch

from sglang.srt.models import deepseek_v2


def _make_fake_moe():
    calls = []

    class _FakeMoE:
        _enable_a2a_moe = False
        moe_runner_backend = SimpleNamespace(is_gluon=lambda: False)
        is_hash = False
        gate = SimpleNamespace(e_score_correction_bias_vl=None)
        alt_stream = object()
        num_fused_shared_experts = 0
        layer_id = 5
        _shared_expert_tp1 = True
        experts = object()

        def __init__(self):
            self.can_dual_stream = False

        def _can_dual_stream_graph(self, hidden_states):
            return self.can_dual_stream

        def forward_normal_dual_stream(self, *args, **kwargs):
            calls.append(("dual_stream", kwargs))
            return "dual_stream_out"

        def forward_normal(self, *args, **kwargs):
            calls.append(("normal", kwargs))
            return "normal_out"

    return _FakeMoE(), calls


def test_skip_shared_experts_bypasses_dual_stream_during_cg_capture(monkeypatch):
    monkeypatch.setattr(deepseek_v2, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(deepseek_v2, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(deepseek_v2, "_is_hip", False)
    monkeypatch.setattr("sglang.srt.layers.moe.mega_moe.should_use_mega_moe", lambda *a, **k: False)

    moe, calls = _make_fake_moe()
    x = torch.zeros((16, 64), dtype=torch.bfloat16)

    # With skip_shared_experts=True during CG capture -> MUST call forward_normal
    out = deepseek_v2.DeepseekV2MoE.forward(
        moe, x, skip_shared_experts=True, return_moe_output=True, leave_output_sum=True
    )
    assert out == "normal_out"
    assert len(calls) == 1
    assert calls[0][0] == "normal"
    assert calls[0][1]["skip_shared_experts"] is True

    # Even if _can_dual_stream_graph is True, skip_shared_experts=True MUST skip it
    moe.can_dual_stream = True
    out2 = deepseek_v2.DeepseekV2MoE.forward(
        moe, x, skip_shared_experts=True, return_moe_output=True, leave_output_sum=True
    )
    assert out2 == "normal_out"
    assert len(calls) == 2
    assert calls[1][0] == "normal"
    assert calls[1][1]["skip_shared_experts"] is True


def test_skip_shared_experts_false_preserves_dual_stream_dispatch(monkeypatch):
    monkeypatch.setattr(deepseek_v2, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(deepseek_v2, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(deepseek_v2, "_is_hip", False)
    monkeypatch.setattr("sglang.srt.layers.moe.mega_moe.should_use_mega_moe", lambda *a, **k: False)

    moe, calls = _make_fake_moe()
    x = torch.zeros((16, 64), dtype=torch.bfloat16)

    out = deepseek_v2.DeepseekV2MoE.forward(
        moe, x, skip_shared_experts=False, return_moe_output=True, leave_output_sum=True
    )
    assert out == "dual_stream_out"
    assert len(calls) == 1
    assert calls[0][0] == "dual_stream"
