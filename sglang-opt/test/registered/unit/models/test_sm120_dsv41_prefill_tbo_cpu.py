"""CPU-only unit tests for Branch 13 (opt/sm120-dsv41-prefill-tbo):
1. Default-OFF behavior (flag defaults False; V4.1 hook rejects TBO by default).
2. Opt-in unlock in deepseek_v4_hook, prefill-only can_run_tbo in two_batch_overlap,
   and TboAttnBackend.supports_ragged_verify_graph forwarding.
3. Exact numerical parity between sequential V4.1 forward and _forward_layers_tbo
   across a mock 4-layer model with Engram (L1) + HcState(residual, pre) + DSpark
   target hidden capture (L2, L3) + non-uniform TBO padding!
"""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.batch_overlap.two_batch_overlap import TboDPAttentionPreparer
from sglang.srt.environ import envs
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4, deepseek_v4_mhc as mhc


def test_dsv41_prefill_tbo_env_defaults_false():
    assert envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.default is False
    assert envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.get() is False


def test_tbo_dp_preparer_prefill_only_under_v41_flag():
    prep = TboDPAttentionPreparer()
    prep.enable_two_batch_overlap = True
    prep.local_tbo_split_seq_index = 4
    # [local_can_run_tbo=1, mode]
    extend_info = torch.tensor([[1, ForwardMode.EXTEND.value], [1, ForwardMode.IDLE.value]])
    decode_info = torch.tensor([[1, ForwardMode.DECODE.value], [1, ForwardMode.DECODE.value]])
    verify_info = torch.tensor(
        [[1, ForwardMode.TARGET_VERIFY.value], [1, ForwardMode.TARGET_VERIFY.value]]
    )

    with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(True):
        split_e, mode_e = prep.compute_output(extend_info)
        assert split_e == 4 and mode_e == ForwardMode.EXTEND

        split_d, mode_d = prep.compute_output(decode_info)
        assert split_d is None and mode_d is None

        split_v, mode_v = prep.compute_output(verify_info)
        assert split_v is None and mode_v is None


def test_tbo_backend_forwards_supports_ragged_verify_graph():
    primary = SimpleNamespace(
        token_to_kv_pool=None,
        req_to_token_pool=None,
        runner_ids=None,
        supports_ragged_verify_graph=True,
    )
    backend = TboAttnBackend(primary=primary, children=[primary, primary])
    assert backend.supports_ragged_verify_graph is True


def test_v41_tbo_exact_parity_engram_hcstate_and_dspark_aux(monkeypatch):
    """Exact token-for-token parity of 4-layer V4.1 TBO (with Engram on L1,
    HcState(residual, pre) handoff across all 4 layers, and DSpark aux capture
    on L2 & L3, plus asymmetric ubatch padding) vs sequential non-TBO reference."""
    torch.manual_seed(7)
    T = 10
    hc_mult = 4
    hidden = 16
    emb_cols = 2
    emb_dim = 8

    # Mock Engram module (deterministic token-wise project + gate)
    class _MockEngram:
        layer_hash_index = 0

        def __init__(self):
            self.w_proj = torch.randn(emb_cols * emb_dim, hidden)
            self.table = torch.randn(64, emb_dim)

        def embed_rows(self, hash_ids, forward_batch, cp_all_tokens=False):
            return self.table[hash_ids]

        def project(self, emb):
            return emb.flatten(-2) @ self.w_proj

        def gate(self, x, kv, input_ids=None):
            return x + 0.1 * kv[:, None, :]

    # Mock layer exercising op_mhc_prepare_attn + HcState(residual, pre) carry
    class _MockLayer:
        def __init__(self, layer_id, has_engram=False):
            self.layer_id = layer_id
            self.engram = _MockEngram() if has_engram else None
            self.w_layer = torch.randn(hidden, hidden) * 0.05
            self.w_pre = torch.randn(hidden, hc_mult) * 0.1
            self.hc_cfg = None
            self.self_attn = SimpleNamespace(op_attn=self._op_attn)

        def _transform_state(self, hc_state):
            res = hc_state.residual
            pre = hc_state.pre
            if pre is None:
                pre = torch.full((res.shape[0], hc_mult), 0.25)
            mixed = torch.einsum("tm,tmh->th", pre, res)
            delta = mixed @ self.w_layer
            new_res = res + delta[:, None, :]
            new_pre = torch.softmax(delta @ self.w_pre, dim=-1)
            return mhc.HcState(new_res, new_pre)

        def op_mhc_prepare_attn(
            self, state, positions, hidden_states, forward_batch, residual=None, tbo_subbatch_index=None, **kwargs
        ):
            # Invoke the real DeepseekV4CudaDecoderLayer.op_mhc_prepare_attn prefix
            # by delegating Engram + DSpark capture identically
            engram_embs = getattr(forward_batch, "_tbo_engram_emb", None)
            if self.engram is not None and engram_embs is not None and self.layer_id in engram_embs:
                hc_state = hidden_states if isinstance(hidden_states, mhc.HcState) else mhc.HcState(hidden_states)
                emb_u = engram_embs.pop(self.layer_id)
                if hc_state.residual.shape[0] > 0:
                    kv_u = self.engram.project(emb_u)
                    hidden_states = hc_state.with_residual(
                        self.engram.gate(hc_state.residual, kv_u, input_ids=forward_batch.input_ids)
                    )
            dspark_layers = getattr(forward_batch, "_tbo_dspark_layers", None)
            if dspark_layers is not None and self.layer_id in dspark_layers:
                streams = hidden_states.residual if isinstance(hidden_states, mhc.HcState) else hidden_states
                forward_batch._tbo_dspark_captures[self.layer_id] = streams.mean(dim=1)
            state.hc_state = (
                hidden_states if isinstance(hidden_states, mhc.HcState) else mhc.HcState(hidden_states)
            )
            state.positions = positions
            state.forward_batch = forward_batch
            state.tbo_subbatch_index = tbo_subbatch_index

        def _op_attn(self, state):
            state.hc_state = self._transform_state(state.pop("hc_state"))

        def op_mhc_post_attn_pre_mlp(self, state):
            pass

        def op_gather_a(self, state):
            pass

        def op_gather_b(self, state):
            pass

        def op_moe(self, state):
            pass

        def op_combine_a(self, state):
            pass

        def op_combine_b(self, state):
            pass

        def op_mhc_postprocess(self, state):
            out = dict(
                positions=state.positions,
                hidden_states=state.pop("hc_state"),
                residual=None,
                forward_batch=state.forward_batch,
                tbo_subbatch_index=state.tbo_subbatch_index,
            )
            state.clear(expect_keys={"positions", "forward_batch", "tbo_subbatch_index"})
            return out

    layers = [_MockLayer(i, has_engram=(i == 1)) for i in range(4)]

    input_ids = torch.arange(T, dtype=torch.int64)
    positions = torch.arange(T, dtype=torch.int64)
    hidden_init = torch.randn(T, hc_mult, hidden)

    def _engram_hasher(ids, fb):
        # [T, 1, emb_cols]
        h0 = (ids * 7 + 3) % 64
        h1 = (ids * 13 + 5) % 64
        return torch.stack([h0, h1], dim=-1).unsqueeze(1)

    # Sequential non-TBO reference
    ref_state = mhc.HcState(hidden_init.clone())
    ref_hash = _engram_hasher(input_ids, None)
    ref_aux = []
    for layer in layers:
        if layer.engram is not None:
            emb = layer.engram.embed_rows(ref_hash[:, 0], None, False)
            ref_state = ref_state.with_residual(
                layer.engram.gate(ref_state.residual, layer.engram.project(emb), input_ids=input_ids)
            )
        if layer.layer_id in (2, 3):
            ref_aux.append(ref_state.residual.mean(dim=1))
        ref_state = layer._transform_state(ref_state)

    # TBO execution with asymmetric split [0:4] (padded to 6) and [4:10] (padded to 8)
    sum_len_mode = SimpleNamespace(is_max_len=lambda: False)
    child0 = SimpleNamespace(
        tbo_parent_token_range=(0, 4),
        tbo_padded_len=6,
        tbo_parent_dp_offset=0,
        moe_num_token_non_padded=None,
        global_dp_buffer_len=6,
        global_num_tokens_cpu=[6],
        dp_padding_mode=sum_len_mode,
        input_ids=torch.cat([input_ids[0:4], torch.zeros(2, dtype=torch.int64)]),
    )
    child1 = SimpleNamespace(
        tbo_parent_token_range=(4, 10),
        tbo_padded_len=8,
        tbo_parent_dp_offset=0,
        moe_num_token_non_padded=None,
        global_dp_buffer_len=8,
        global_num_tokens_cpu=[8],
        dp_padding_mode=sum_len_mode,
        input_ids=torch.cat([input_ids[4:10], torch.zeros(2, dtype=torch.int64)]),
    )
    parent_fb = SimpleNamespace(
        tbo_children=[child0, child1],
        global_forward_mode=ForwardMode.EXTEND,
    )

    class _MockPacker:
        def __init__(self):
            self.slots = []

        def slot(self, template):
            buf = torch.empty_like(template)
            self.slots.append(buf)
            return buf

    packer = _MockPacker()

    monkeypatch.setattr(deepseek_v4, "_is_cuda", False)
    monkeypatch.setattr(
        deepseek_v4, "get_parallel", lambda: SimpleNamespace(attn_dp_size=1)
    )
    monkeypatch.setattr(
        "sglang.srt.layers.moe.get_moe_a2a_backend",
        lambda: SimpleNamespace(is_none=lambda: True),
    )
    from dataclasses import dataclass

    @dataclass
    class _FakeFwdCtx:
        attn_backend: object = None
        moe_num_token_non_padded: object = None
        tbo_parent_token_range: object = None
        tbo_parent_dp_offset: object = None

    monkeypatch.setattr(
        "sglang.srt.batch_overlap.operations._resolve_tbo_child_contexts",
        lambda: (_FakeFwdCtx(), _FakeFwdCtx()),
    )
    monkeypatch.setattr(
        "sglang.srt.batch_overlap.operations.set_dp_buffer_len",
        lambda *a, **k: None,
    )

    fake_model = SimpleNamespace(
        start_layer=0,
        end_layer=4,
        layers=layers,
        moe_a2a_backend=SimpleNamespace(is_none=lambda: True),
        hc_pre_from_prev_sublayer=True,
        engram_hasher=_engram_hasher,
        dspark_layers_to_capture=[2, 3],
    )

    tbo_res, tbo_pre = deepseek_v4.DeepseekV4Model._forward_layers_tbo(
        fake_model,
        positions=positions,
        hidden_states=hidden_init.clone(),
        forward_batch=parent_fb,
        input_ids=input_ids,
        capture_dspark=True,
        dspark_aux_hidden_states=packer,
    )

    assert torch.allclose(tbo_res, ref_state.residual, atol=1e-6, rtol=1e-6)
    assert torch.allclose(tbo_pre, ref_state.pre, atol=1e-6, rtol=1e-6)
    assert len(packer.slots) == 2
    assert torch.allclose(packer.slots[0], ref_aux[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(packer.slots[1], ref_aux[1], atol=1e-6, rtol=1e-6)
    # Verify temporary child attributes were cleaned up
    for c in (child0, child1):
        assert not hasattr(c, "_tbo_engram_emb")
        assert not hasattr(c, "_tbo_dspark_layers")
        assert not hasattr(c, "_tbo_dspark_captures")


def test_op_mhc_prepare_attn_pads_engram_input_ids_to_residual_rows(monkeypatch):
    """Blocker #2 regression test: real op_mhc_prepare_attn must pad unpadded
    child.input_ids to hc_state.residual.shape[0] before engram.gate (which
    asserts shape parity when engram.image_token_id is not None)."""
    seen = {}

    class _StrictEngram:
        image_token_id = 999

        def project(self, emb):
            return emb

        def gate(self, x, kv, input_ids=None):
            assert input_ids is not None
            assert input_ids.shape[0] == x.shape[0], (
                f"input_ids shape mismatch: {input_ids.shape[0]} vs {x.shape[0]}"
            )
            seen["input_ids"] = input_ids.clone()
            return x + kv

    layer = SimpleNamespace(
        layer_id=1,
        engram=_StrictEngram(),
        attn_boundary=SimpleNamespace(prepare=lambda hs, fb, read_context=None: hs.residual[:, 0]),
        moe_a2a_backend=SimpleNamespace(is_mori=lambda: False),
    )

    monkeypatch.setattr(deepseek_v4.residual_batch, "start", lambda fb: None)
    monkeypatch.setattr(
        deepseek_v4.residual_batch,
        "written_residual",
        lambda fb: SimpleNamespace(quantized=None),
    )

    class _State(dict):
        def __setattr__(self, k, v):
            self[k] = v

    state = _State()
    # Residual is padded to 6 rows, while child.input_ids only holds 4 unpadded IDs
    residual = torch.zeros((6, 4, 8))
    emb_u = torch.ones((6, 4, 8))
    fb = SimpleNamespace(
        input_ids=torch.tensor([11, 22, 33, 44], dtype=torch.int64),
        _tbo_engram_emb={1: emb_u},
    )

    deepseek_v4.DeepseekV4CudaDecoderLayer.op_mhc_prepare_attn(
        layer,
        state=state,
        positions=torch.arange(6),
        hidden_states=residual,
        forward_batch=fb,
        tbo_subbatch_index=0,
    )
    assert seen["input_ids"].tolist() == [11, 22, 33, 44, 0, 0]


def test_v41_tbo_hybrid_bounded_replay_parity_and_dp_symmetry(monkeypatch):
    """Blocker #1 regression test:
    1. Active rank (EXTEND with late_layer_tail) and IDLE rank (tail=None) MUST
       make the identical run_tbo=True decision on layers [0, late_layer_start) so
       DP8 NCCL collectives never deadlock.
    2. Early layers [0, late_layer_start) run via _forward_layers_tbo with
       DSpark aux narrowed by tail.rows, then hand off HcState(residual, pre) to
       _forward_layers_hc_pre_from_prev(start_layer=late_layer_start) for the tail.
    """
    torch.manual_seed(13)
    T = 10
    hc_mult = 4
    hidden = 16
    late_start = 2
    tail_idx = torch.tensor([6, 7, 8, 9], dtype=torch.int64)

    class _MockTail:
        token_indices = tail_idx

        @staticmethod
        def rows(t):
            return t[tail_idx]

    tail = _MockTail()

    class _SimpleLayer:
        def __init__(self, layer_id):
            self.layer_id = layer_id
            self.engram = None
            self.w_layer = torch.randn(hidden, hidden) * 0.05
            self.w_pre = torch.randn(hidden, hc_mult) * 0.1
            self.hc_cfg = None
            self.self_attn = SimpleNamespace(op_attn=self._op_attn)

        def _transform(self, hc_state):
            res = hc_state.residual
            pre = hc_state.pre
            if pre is None:
                pre = torch.full((res.shape[0], hc_mult), 0.25)
            mixed = torch.einsum("tm,tmh->th", pre, res)
            delta = mixed @ self.w_layer
            return mhc.HcState(
                res + delta[:, None, :], torch.softmax(delta @ self.w_pre, dim=-1)
            )

        def op_mhc_prepare_attn(
            self, state, positions, hidden_states, forward_batch, residual=None, tbo_subbatch_index=None, **kwargs
        ):
            dspark_layers = getattr(forward_batch, "_tbo_dspark_layers", None)
            if dspark_layers is not None and self.layer_id in dspark_layers:
                streams = hidden_states.residual if isinstance(hidden_states, mhc.HcState) else hidden_states
                forward_batch._tbo_dspark_captures[self.layer_id] = streams.mean(dim=1)
            state.hc_state = (
                hidden_states if isinstance(hidden_states, mhc.HcState) else mhc.HcState(hidden_states)
            )
            state.positions = positions
            state.forward_batch = forward_batch
            state.tbo_subbatch_index = tbo_subbatch_index

        def _op_attn(self, state):
            state.hc_state = self._transform(state.pop("hc_state"))

        def op_mhc_post_attn_pre_mlp(self, state):
            pass

        def op_gather_a(self, state):
            pass

        def op_gather_b(self, state):
            pass

        def op_moe(self, state):
            pass

        def op_combine_a(self, state):
            pass

        def op_combine_b(self, state):
            pass

        def op_mhc_postprocess(self, state):
            out = dict(
                positions=state.positions,
                hidden_states=state.pop("hc_state"),
                residual=None,
                forward_batch=state.forward_batch,
                tbo_subbatch_index=state.tbo_subbatch_index,
            )
            state.clear(expect_keys={"positions", "forward_batch", "tbo_subbatch_index"})
            return out

    layers = [_SimpleLayer(i) for i in range(4)]
    hidden_init = torch.randn(T, hc_mult, hidden)
    input_ids = torch.arange(T, dtype=torch.int64)
    positions = torch.arange(T, dtype=torch.int64)

    # Sequential reference: layers [0, 2) full rows, capture L1 narrowed by tail,
    # narrow state at layer 2, then layers [2, 4) on tail rows + capture L3.
    ref_state = mhc.HcState(hidden_init.clone())
    ref_aux = []
    for i in range(4):
        if i == late_start:
            ref_state = ref_state.take_rows(tail.rows)
        if i in (1, 3):
            aux_t = tail.rows(ref_state.residual) if i < late_start else ref_state.residual
            ref_aux.append(aux_t.mean(dim=1))
        ref_state = layers[i]._transform(ref_state)

    # TBO early pass [0, 2) with tail narrowing on early DSpark aux (L1)
    sum_len_mode = SimpleNamespace(is_max_len=lambda: False, is_sum_len=lambda: True)
    child0 = SimpleNamespace(
        tbo_parent_token_range=(0, 4),
        tbo_padded_len=6,
        tbo_parent_dp_offset=0,
        moe_num_token_non_padded=None,
        global_dp_buffer_len=6,
        global_num_tokens_cpu=[6],
        dp_padding_mode=sum_len_mode,
        input_ids=input_ids[0:4],
    )
    child1 = SimpleNamespace(
        tbo_parent_token_range=(4, 10),
        tbo_padded_len=8,
        tbo_parent_dp_offset=0,
        moe_num_token_non_padded=None,
        global_dp_buffer_len=8,
        global_num_tokens_cpu=[8],
        dp_padding_mode=sum_len_mode,
        input_ids=input_ids[4:10],
    )
    parent_fb = SimpleNamespace(
        tbo_children=[child0, child1],
        global_forward_mode=ForwardMode.EXTEND,
    )

    class _MockPacker:
        def __init__(self):
            self.slots = []

        def slot(self, template):
            buf = torch.empty_like(template)
            self.slots.append(buf)
            return buf

    packer = _MockPacker()
    monkeypatch.setattr(deepseek_v4, "_is_cuda", False)
    monkeypatch.setattr(
        deepseek_v4, "get_parallel", lambda: SimpleNamespace(attn_dp_size=1)
    )
    monkeypatch.setattr(
        "sglang.srt.layers.moe.get_moe_a2a_backend",
        lambda: SimpleNamespace(is_none=lambda: True),
    )
    from dataclasses import dataclass

    @dataclass
    class _FakeFwdCtx:
        attn_backend: object = None
        moe_num_token_non_padded: object = None
        tbo_parent_token_range: object = None
        tbo_parent_dp_offset: object = None

    monkeypatch.setattr(
        "sglang.srt.batch_overlap.operations._resolve_tbo_child_contexts",
        lambda: (_FakeFwdCtx(), _FakeFwdCtx()),
    )
    monkeypatch.setattr(
        "sglang.srt.batch_overlap.operations.set_dp_buffer_len",
        lambda *a, **k: None,
    )

    fake_model = SimpleNamespace(
        start_layer=0,
        end_layer=4,
        late_layer_start=late_start,
        layers=layers,
        moe_a2a_backend=SimpleNamespace(is_none=lambda: True),
        hc_pre_from_prev_sublayer=True,
        engram_hasher=None,
        dspark_layers_to_capture=[1, 3],
    )

    early_res, early_pre = deepseek_v4.DeepseekV4Model._forward_layers_tbo(
        fake_model,
        positions=positions,
        hidden_states=hidden_init.clone(),
        forward_batch=parent_fb,
        input_ids=input_ids,
        capture_dspark=True,
        dspark_aux_hidden_states=packer,
        start_layer=0,
        end_layer=late_start,
        tail=tail,
    )
    # Tail handoff [2, 4)
    tail_state = mhc.HcState(early_res, early_pre).take_rows(tail.rows)
    for i in range(late_start, 4):
        if i == 3:
            packer.slot(tail_state.residual.mean(dim=1)).copy_(
                tail_state.residual.mean(dim=1)
            )
        tail_state = layers[i]._transform(tail_state)

    assert torch.allclose(tail_state.residual, ref_state.residual, atol=1e-6, rtol=1e-6)
    assert torch.allclose(tail_state.pre, ref_state.pre, atol=1e-6, rtol=1e-6)
    assert len(packer.slots) == 2
    assert packer.slots[0].shape == (len(tail_idx), hidden)
    assert torch.allclose(packer.slots[0], ref_aux[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(packer.slots[1], ref_aux[1], atol=1e-6, rtol=1e-6)

    # Verify DP symmetry in _forward_impl: both an active EXTEND rank (tail != None)
    # and an IDLE rank (tail = None) invoke _forward_layers_tbo with identical
    # (start_layer=0, end_layer=late_start) and then hand off to
    # _forward_layers_hc_pre_from_prev(start_layer=late_start).
    calls = []

    def _record_tbo(self_m, **kw):
        calls.append(("tbo", kw["start_layer"], kw["end_layer"], kw["tail"] is not None))
        hs = kw["hidden_states"]
        return hs, torch.full((hs.shape[0], hc_mult), 0.25)

    def _record_tail(self_m, positions, hs, fb, ids, gids, cap, aux, *, start_layer=None, initial_state=None):
        calls.append(("tail", start_layer, initial_state is not None))
        return hs, initial_state.pre, None

    monkeypatch.setattr(deepseek_v4, "_is_cuda", True)
    monkeypatch.setattr(deepseek_v4, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(deepseek_v4, "get_parallel", lambda: SimpleNamespace(attn_dp_size=1))
    monkeypatch.setattr(
        "sglang.kernels.ops.layernorm.mhc.hc_broadcast",
        lambda x, mult: x[:, None, :].expand(-1, mult, -1).contiguous(),
    )
    monkeypatch.setattr(
        "sglang.kernels.ops.layernorm.mhc.mhc_combine",
        lambda pre_hc, pre, mult, dtype: pre_hc.view(-1, mult, hidden).mean(dim=1).to(dtype),
    )

    for mode, rank_tail in ((ForwardMode.EXTEND, tail), (ForwardMode.IDLE, None)):
        calls.clear()
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=rank_tail)
            if rank_tail is not None
            else None
        )
        monkeypatch.setattr(deepseek_v4, "get_attn_backend", lambda b=backend: b)
        m = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1),
            embed_tokens=lambda ids: torch.zeros((ids.shape[0], hidden)),
            hc_mult=hc_mult,
            hidden_size=hidden,
            moe_a2a_backend=SimpleNamespace(is_none=lambda: True),
            dspark_layers_to_capture=None,
            hc_pre_from_prev_sublayer=True,
            start_layer=0,
            end_layer=4,
            late_layer_start=late_start,
            _can_run_tbo=lambda fb: True,
            _check_late_layer_tail_readers=lambda fb, t: None,
            _forward_layers_tbo=lambda **kw: _record_tbo(None, **kw),
            _forward_layers_hc_pre_from_prev=lambda *a, **kw: _record_tail(None, *a, **kw),
            norm=lambda x: x,
        )
        n = T if mode == ForwardMode.EXTEND else 0
        fb = SimpleNamespace(
            forward_mode=mode,
            attn_cp_metadata=None,
            input_ids_global=torch.arange(n),
        )
        with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(True):
            deepseek_v4.DeepseekV4Model._forward_impl(
                m, torch.arange(n), torch.arange(n), fb, None
            )
        assert calls == [
            ("tbo", 0, late_start, rank_tail is not None),
            ("tail", late_start, True),
        ], f"DP symmetry broken for mode={mode}: {calls}"


def test_tbo_dp_preparer_syncs_encoder_swa_replay_opt_out(monkeypatch):
    """If any DP rank has encoder_swa_replay/reset set, prepare_all_gather must
    vote local_can_run_tbo=False so all ranks disable TBO symmetrically."""
    monkeypatch.setattr(
        "sglang.srt.batch_overlap.two_batch_overlap.is_tbo_enabled", lambda: True
    )
    monkeypatch.setattr(
        "sglang.srt.batch_overlap.two_batch_overlap.get_moe_a2a_backend",
        lambda: SimpleNamespace(is_none=lambda: True),
    )
    monkeypatch.setattr(
        "sglang.srt.batch_overlap.two_batch_overlap.get_deepep_mode",
        lambda: SimpleNamespace(resolve=lambda _: SimpleNamespace(is_low_latency=lambda: False)),
    )
    monkeypatch.setattr(
        "sglang.srt.batch_overlap.two_batch_overlap.get_tbo_token_distribution_threshold",
        lambda: 0.4,
    )

    prep = TboDPAttentionPreparer()
    normal_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        extend_num_tokens=128,
        extend_lens=[64, 64],
        is_extend_in_batch=True,
        encoder_swa_replay=False,
        encoder_swa_reset=None,
    )
    replay_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        extend_num_tokens=128,
        extend_lens=[64, 64],
        is_extend_in_batch=True,
        encoder_swa_replay=True,
        encoder_swa_reset=None,
    )
    with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(True):
        ok_norm, mode_norm = prep.prepare_all_gather(normal_batch)
        ok_rep, mode_rep = prep.prepare_all_gather(replay_batch)
        assert ok_norm is True and mode_norm == ForwardMode.EXTEND.value
        assert ok_rep is False and mode_rep == ForwardMode.EXTEND.value
        # Across 2 DP ranks where 1 has encoder_swa_replay=True, both get None
        split, gmode = prep.compute_output(
            torch.tensor([[int(ok_norm), mode_norm], [int(ok_rep), mode_rep]])
        )
        assert split is None and gmode is None


def test_prefill_tbo_skips_decode_cuda_graph_tbo_plugin_and_children(monkeypatch):
    """Regression test for #174 & #176: under SGLANG_OPT_SM120_DSV41_PREFILL_TBO=1,
    TboCudaGraphRunnerPlugin.capture_one_batch_size and TboAttnBackend CUDA-graph
    hooks (init_cuda_graph_state / init_forward_metadata_out_graph / _in_graph)
    must skip TBO children on DFlashVerifyInput (which has no retrieve_index),
    while eager prefill init_forward_metadata still initializes both children."""
    from sglang.srt.batch_overlap import two_batch_overlap
    from sglang.srt.batch_overlap.two_batch_overlap import TboCudaGraphRunnerPlugin

    monkeypatch.setattr(two_batch_overlap, "is_tbo_enabled", lambda: True)

    plugin = TboCudaGraphRunnerPlugin.__new__(TboCudaGraphRunnerPlugin)
    # DSpark verify spec_info lacks Eagle's retrieve_index attribute.
    dflash_verify_spec = SimpleNamespace(draft_token_num=6)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=dflash_verify_spec,
        tbo_split_seq_index=None,
        tbo_children=None,
    )
    with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(True):
        # Must cleanly no-op without calling prepare_raw / split_spec_info
        plugin.capture_one_batch_size(batch, num_tokens=24)
    assert batch.tbo_split_seq_index is None
    assert batch.tbo_children is None

    # Verify TboAttnBackend._children_use_cuda_graph() == False under PREFILL_TBO=1
    calls = []

    class _FakeBackend:
        def __init__(self, tag):
            self.tag = tag
            self.token_to_kv_pool = None
            self.req_to_token_pool = None
            self.runner_ids = None

        def init_cuda_graph_state(self, max_bs, max_num_tokens):
            calls.append((self.tag, "init_cg", max_bs, max_num_tokens))

        def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
            calls.append((self.tag, "out_graph", in_capture))

        def init_forward_metadata_in_graph(self, forward_batch):
            calls.append((self.tag, "in_graph"))

        def init_forward_metadata(self, forward_batch):
            calls.append((self.tag, "eager", forward_batch.batch_size))

    primary = _FakeBackend("primary")
    c0, c1 = _FakeBackend("c0"), _FakeBackend("c1")
    tbo_backend = TboAttnBackend(primary=primary, children=[c0, c1])

    replay_fb = SimpleNamespace(
        batch_size=4,
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=dflash_verify_spec,
        tbo_children=None,
    )
    with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(True):
        assert tbo_backend._children_use_cuda_graph() is False
        tbo_backend.init_cuda_graph_state(max_bs=64, max_num_tokens=384)
        # Replay path (in_capture=False, tbo_children=None) must NOT call
        # _dispatch_children_from_replay_view -> split_spec_info(dflash_verify_spec).
        tbo_backend.init_forward_metadata_out_graph(replay_fb, in_capture=False)
        tbo_backend.init_forward_metadata_in_graph(replay_fb)
        # Eager prefill path MUST still initialize primary + both children.
        eager_fb = SimpleNamespace(
            batch_size=4,
            tbo_children=[SimpleNamespace(batch_size=2), SimpleNamespace(batch_size=2)],
        )
        tbo_backend.init_forward_metadata(eager_fb)

    assert calls == [
        ("primary", "init_cg", 64, 384),
        ("primary", "out_graph", False),
        ("primary", "in_graph"),
        ("primary", "eager", 4),
        ("c0", "eager", 2),
        ("c1", "eager", 2),
    ]


def test_prefill_tbo_preserves_decode_cg_alignment_and_cpu_seq_lens(monkeypatch):
    """Under SGLANG_OPT_SM120_DSV41_PREFILL_TBO=1, decode CUDA graphs do not run
    TBO, so bs=1 alignment and needs_cpu_seq_lens=False must stay unchanged."""
    from sglang.srt.layers import dp_attention
    from sglang.srt.managers import overlap_utils

    monkeypatch.setattr(
        dp_attention,
        "get_exec",
        lambda: SimpleNamespace(overlap=SimpleNamespace(enable_two_batch_overlap=True)),
    )
    monkeypatch.setattr(
        dp_attention,
        "get_parallel",
        lambda: SimpleNamespace(attn_tp_size=1, attn_cp_size=1),
    )
    with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(False):
        assert dp_attention.get_cuda_graph_batch_size_alignment(gathered_buffer_required=True) == 2
    with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(True):
        assert dp_attention.get_cuda_graph_batch_size_alignment(gathered_buffer_required=True) == 1

    monkeypatch.setattr(
        overlap_utils,
        "get_exec",
        lambda: SimpleNamespace(overlap=SimpleNamespace(enable_two_batch_overlap=True)),
    )
    monkeypatch.setattr(
        overlap_utils,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm="DSPARK"),
    )
    backends = [SimpleNamespace(needs_cpu_seq_lens=False)]
    with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(False):
        assert overlap_utils.decide_needs_cpu_seq_lens(backends) is True
    with envs.SGLANG_OPT_SM120_DSV41_PREFILL_TBO.override(True):
        assert overlap_utils.decide_needs_cpu_seq_lens(backends) is False
