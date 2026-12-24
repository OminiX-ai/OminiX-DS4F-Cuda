"""CPU unit tests for bit-exact SM120 CUDA routed-row MXFP8 DP gather."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import DpPaddingMode
from sglang.srt.models.deepseek_common import sm120_routed_mxfp8_gather as sm120_rmg


class TestSm120RoutedMxfp8GatherCpu(unittest.TestCase):
    def test_row_bytes_alignment_and_compression(self):
        # hidden=5120, topk=6: 5120 + 160 + 24 + 24 = 5328 (16B aligned, -48.0% vs 10240B bf16)
        rb = sm120_rmg._row_bytes(5120, 6)
        self.assertEqual(rb, 5328)
        self.assertEqual(rb % 16, 0)
        self.assertLess(rb, 5120 * 2 * 0.53)
        # Non-aligned topk still rounds up to 16B
        rb5 = sm120_rmg._row_bytes(5120, 5)
        self.assertEqual(rb5 % 16, 0)
        self.assertGreaterEqual(rb5, 5120 + 160 + 40)

    def test_env_defaults_off(self):
        self.assertFalse(envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.get())
        self.assertFalse(envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER_PREFILL.get())
        self.assertEqual(envs.SGLANG_SM120_ROUTED_MXFP8_MIN_ROWS.get(), 64)
        self.assertFalse(envs.SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK.default)
        self.assertFalse(envs.SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK.get())
        self.assertFalse(envs.SGLANG_SM120_HIER_PREFILL_AG.default)
        self.assertFalse(envs.SGLANG_SM120_HIER_PREFILL_AG.get())

    def test_admission_guards_rank_uniformity(self):
        sm120_rmg._warned.clear()
        backend = SimpleNamespace(is_flashinfer_mxfp4=lambda: True)
        quant_info = SimpleNamespace(
            mxfp4_weight_global_scale=torch.ones(1), padded_hidden=None
        )
        moe = SimpleNamespace(
            is_nextn=False,
            hidden_size=5120,
            experts=SimpleNamespace(
                dispatcher=SimpleNamespace(runner_backend=backend),
                moe_runner_quant_info=quant_info,
            ),
        )
        fb = SimpleNamespace(
            dp_padding_mode=DpPaddingMode.MAX_LEN,
            num_token_non_padded=torch.tensor(8, dtype=torch.int32),
        )
        local = torch.empty((16, 5120), dtype=torch.bfloat16)
        fake_par = SimpleNamespace(attn_tp_size=1, attn_cp_size=1, tp_size=8)

        with (
            envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.override(True),
            envs.SGLANG_SM120_ROUTED_MXFP8_MIN_ROWS.override(64),
            patch.object(sm120_rmg, "is_cuda", return_value=True),
            patch.object(sm120_rmg, "is_hip", return_value=False),
            patch.object(sm120_rmg, "_has_flashinfer_mxfp8", return_value=True),
            patch.object(sm120_rmg, "get_parallel", return_value=fake_par),
            patch.object(sm120_rmg, "world_dp_gather_enabled", return_value=False),
        ):
            # Admits when shared expert is local and global_rows=128 >= 64
            self.assertTrue(
                sm120_rmg.sm120_routed_mxfp8_gather_applies(
                    moe, local, fb, 128, do_shared_local=True
                )
            )
            # Rejects when shared expert is not local
            self.assertFalse(
                sm120_rmg.sm120_routed_mxfp8_gather_applies(
                    moe, local, fb, 128, do_shared_local=False
                )
            )
            # Rejects below min_rows threshold
            self.assertFalse(
                sm120_rmg.sm120_routed_mxfp8_gather_applies(
                    moe, torch.empty((4, 5120), dtype=torch.bfloat16), fb, 32, do_shared_local=True
                )
            )
            # Rejects non-DSV4 draft/nextn MoE layers cleanly
            moe.is_nextn = True
            self.assertFalse(
                sm120_rmg.sm120_routed_mxfp8_gather_applies(
                    moe, local, fb, 128, do_shared_local=True
                )
            )
            # Admits DeepSeek-V4.1 DSpark draft MoE layers (is_nextn=True, is_deepseek_v4=True)
            moe.is_deepseek_v4 = True
            self.assertTrue(
                sm120_rmg.sm120_routed_mxfp8_gather_applies(
                    moe, local, fb, 128, do_shared_local=True
                )
            )


    def test_moe_row_transport_cuda_invokes_sm120_routed_gather(self):
        from sglang.srt.models.deepseek_common import moe_transport

        sm120_rmg._warned.clear()
        backend = SimpleNamespace(is_flashinfer_mxfp4=lambda: True)
        quant_info = SimpleNamespace(
            mxfp4_weight_global_scale=torch.ones(1), padded_hidden=None
        )
        shared_called = []
        moe = SimpleNamespace(
            is_nextn=False,
            hidden_size=5120,
            shared_experts=object(),
            _shared_expert_tp1=True,
            _routed_prequant=None,
            _forward_shared_experts=lambda x: (shared_called.append(x.shape) or x),
            experts=SimpleNamespace(
                dispatcher=SimpleNamespace(runner_backend=backend),
                moe_runner_quant_info=quant_info,
            ),
        )
        fb = SimpleNamespace(
            dp_padding_mode=DpPaddingMode.MAX_LEN,
            num_token_non_padded=torch.tensor(8, dtype=torch.int32),
        )
        local = torch.empty((16, 5120), dtype=torch.bfloat16)
        fake_routed = sm120_rmg.Sm120RoutedMxfp8(
            hidden_q=torch.empty((128, 5120), dtype=torch.float8_e4m3fn),
            scale=torch.empty((128, 160), dtype=torch.uint8),
            topk_output=None,
        )
        fake_par = SimpleNamespace(
            attn_tp_size=1, attn_cp_size=1, attn_dp_size=8, tp_size=8
        )
        fake_a2a = SimpleNamespace(is_none=lambda: True)
        with (
            envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.override(True),
            envs.SGLANG_SM120_ROUTED_MXFP8_MIN_ROWS.override(64),
            patch.object(moe_transport, "_is_hip", False),
            patch.object(moe_transport, "is_cp_active", return_value=False),
            patch.object(moe_transport, "get_moe_a2a_backend", return_value=fake_a2a),
            patch.object(moe_transport, "get_parallel", return_value=fake_par),
            patch.object(moe_transport, "select_dp_return", return_value=None),
            patch.object(moe_transport, "get_global_dp_buffer_len", return_value=128),
            patch.object(moe_transport, "dp_gather") as mock_dp_gather,
            patch.object(
                moe_transport, "gather_sm120_routed_mxfp8", return_value=fake_routed
            ) as mock_sm120_gather,
            patch.object(sm120_rmg, "is_cuda", return_value=True),
            patch.object(sm120_rmg, "is_hip", return_value=False),
            patch.object(sm120_rmg, "_has_flashinfer_mxfp8", return_value=True),
            patch.object(sm120_rmg, "get_parallel", return_value=fake_par),
            patch.object(sm120_rmg, "world_dp_gather_enabled", return_value=False),
        ):
            self.assertTrue(moe_transport.shared_expert_runs_locally(moe))
            tr = moe_transport.MoeRowTransport(
                moe, local, fb, None, None, boundary_reduction="rsv"
            )
        mock_sm120_gather.assert_called_once()
        mock_dp_gather.assert_not_called()
        self.assertIs(tr.input, fake_routed.hidden_q)
        self.assertIs(moe._routed_prequant, fake_routed)
        self.assertEqual(shared_called, [(16, 5120)])


if __name__ == "__main__":
    unittest.main()



def test_pad_ids_use_out_of_range_sentinel_not_gpu0():
    """Dead pad rows must emit NUM_EXPERTS (rejected by all EP ranks) instead
    of wrapping into rank 0 experts 0..31."""
    import inspect
    src = inspect.getsource(sm120_rmg._pack_routed_rows_kernel.fn)
    assert "+ NUM_EXPERTS" in src
    assert "% NUM_EXPERTS" not in src
    src_p = inspect.getsource(sm120_rmg._pack_routed_rows_prefix_kernel.fn)
    assert "+ NUM_EXPERTS" in src_p
    assert "% NUM_EXPERTS" not in src_p
    src_v = inspect.getsource(sm120_rmg.gather_sm120_routed_mxfp8_varlen)
    assert "torch.full((slot, topk), num_experts" in src_v


def test_set_dp_real_num_tokens_idle_and_compact_ragged():
    """_set_dp_real_num_tokens updates buffers.num_token_non_padded on CUDA
    (even when _dp_tp_moe_masks_pad_rows() is False!) under
    SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER: writes 0 on idle,
    total_verify_tokens on host compact layout, and qo_indptr_device[raw_bs]
    on device-only ONLINE_SPS."""
    from unittest import mock
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.runner import decode_cuda_graph_runner as dcgr

    buf = torch.tensor([99], dtype=torch.int32)
    runner = SimpleNamespace(buffers=SimpleNamespace(num_token_non_padded=buf))

    idle_fb = SimpleNamespace(
        batch_size=1,
        forward_mode=SimpleNamespace(is_idle=lambda: True),
    )
    active_fb = SimpleNamespace(
        batch_size=3,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )
    host_layout = SimpleNamespace(
        total_verify_tokens=11,
        qo_indptr_device=torch.tensor([0, 4, 8, 11], dtype=torch.int32),
    )
    dev_layout = SimpleNamespace(
        total_verify_tokens=None,
        qo_indptr_device=torch.tensor([0, 3, 7, 10], dtype=torch.int32),
    )

    # Simulate CUDA: _dp_tp_moe_masks_pad_rows() is False on CUDA!
    with (
        mock.patch.object(dcgr, "_dp_tp_moe_masks_pad_rows", return_value=False),
        envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.override(True),
    ):
        dcgr.DecodeCudaGraphRunner._set_dp_real_num_tokens(
            runner, 48, forward_batch=idle_fb, ragged_layout=host_layout
        )
        assert int(buf.item()) == 0

        dcgr.DecodeCudaGraphRunner._set_dp_real_num_tokens(
            runner, 48, forward_batch=active_fb, ragged_layout=host_layout
        )
        assert int(buf.item()) == 11

        dcgr.DecodeCudaGraphRunner._set_dp_real_num_tokens(
            runner, 48, forward_batch=active_fb, ragged_layout=dev_layout
        )
        assert int(buf.item()) == 10

        dcgr.DecodeCudaGraphRunner._set_dp_real_num_tokens(
            runner, 24, forward_batch=active_fb, ragged_layout=None
        )
        assert int(buf.item()) == 24

    # When both _dp_tp_moe_masks_pad_rows() and routed-MXFP8 are False -> untouched
    buf.fill_(77)
    with (
        mock.patch.object(dcgr, "_dp_tp_moe_masks_pad_rows", return_value=False),
        envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.override(False),
    ):
        dcgr.DecodeCudaGraphRunner._set_dp_real_num_tokens(
            runner, 48, forward_batch=idle_fb, ragged_layout=host_layout
        )
        assert int(buf.item()) == 77


def test_fused_pack_unpack_gate_dispatch_and_transpose_bijection(monkeypatch):
    """Verify SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK gating, fused kernel dispatch,
    zero-transpose 2x4 handoff to hierarchical AG, and 2x4 row bijection."""
    # 1) Gate honors env default OFF and refuses batch-invariant mode
    dev = torch.device("cpu")
    with envs.SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK.override(False):
        assert sm120_rmg._use_fused_routed_mxfp8_pack(dev) is False
    with (
        envs.SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK.override(True),
        patch(
            "sglang.srt.layers.quantization.batch_invariant_quant.use_flashinfer_bi_quantizers",
            return_value=False,
        ),
    ):
        assert sm120_rmg._use_fused_routed_mxfp8_pack(dev) is True
    with (
        envs.SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK.override(True),
        patch(
            "sglang.srt.layers.quantization.batch_invariant_quant.use_flashinfer_bi_quantizers",
            return_value=True,
        ),
    ):
        assert sm120_rmg._use_fused_routed_mxfp8_pack(dev) is False

    # 2) Verify [K_ISLAND=4, 2, L] -> [2, 4, L] row bijection used in _unpack_and_swizzle_routed_rows_kernel
    for L in (1, 16, 30, 60, 128):
        canonical = torch.arange(8 * L).view(2, 4, L)
        pair_major = canonical.transpose(0, 1).contiguous().view(8 * L)
        reconstructed = []
        for row in range(8 * L):
            island_rows = 4 * L
            isl = row // island_rows
            rem = row - isl * island_rows
            loc = rem // L
            r_loc = rem - loc * L
            src_row = (loc * 2 + isl) * L + r_loc
            reconstructed.append(int(pair_major[src_row].item()))
        assert reconstructed == list(range(8 * L))

    # 3) Verify gather_sm120_routed_mxfp8 dispatches fused kernels + skip_transpose=True
    events = []

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                events.append((self.name, grid, kwargs))

            return _launch

    class _FakeHierComm:
        disabled = False
        island_size = 4
        supports_skip_ag_transpose = True

        def should_hierarchical_ag(self, out, inp):
            return True

        def hierarchical_all_gather(self, out, inp, *, skip_transpose=False):
            events.append(("hier_ag", skip_transpose))

    fake_tp = SimpleNamespace(
        world_size=8,
        hierarchical_numa_comm=_FakeHierComm(),
        all_gather_into_tensor=lambda out, inp: events.append(("tp_ag",)),
    )
    moe = SimpleNamespace(
        experts=SimpleNamespace(num_experts=384),
        gate=SimpleNamespace(weight=torch.empty((384, 128))),
    )
    fb = SimpleNamespace(num_token_non_padded=torch.tensor(12, dtype=torch.int32))
    local = torch.randn((30, 128), dtype=torch.bfloat16)

    with (
        envs.SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK.override(True),
        patch.object(sm120_rmg, "_use_fused_routed_mxfp8_pack", return_value=True),
        patch.object(
            sm120_rmg,
            "_route_local_cuda",
            return_value=(
                torch.zeros((30, 6), dtype=torch.int32),
                torch.ones((30, 6), dtype=torch.float32),
            ),
        ),
        patch.object(
            sm120_rmg,
            "_quantize_local_mxfp8",
            side_effect=AssertionError("must not call standalone mxfp8_quantize when fused"),
        ),
        patch.object(
            sm120_rmg, "_quantize_and_pack_routed_rows_kernel", _FakeKernel("quant_pack")
        ),
        patch.object(
            sm120_rmg,
            "_unpack_and_swizzle_routed_rows_kernel",
            _FakeKernel("unpack_swizzle"),
        ),
        patch.object(
            sm120_rmg, "get_parallel", return_value=SimpleNamespace(tp_group=fake_tp)
        ),
    ):
        res = sm120_rmg.gather_sm120_routed_mxfp8(moe, local, fb, None)

    assert [e[0] for e in events] == ["quant_pack", "hier_ag", "unpack_swizzle"]
    assert events[1] == ("hier_ag", True)
    assert events[2][1][0] == 256  # t_pad = align_up(8 * 30 = 240, 128)
    assert events[2][2]["TRANSPOSED_2X4"] is True
    assert res.scale.ndim == 1
    assert res.scale.shape == (256 * 4,)
    assert res.hidden_q.shape == (240, 128)


def test_moe_row_transport_sparse_rs_hint_plumbing_and_cleanup():
    """MoeRowTransport extracts exact (topk_ids, ep_start, ep_end) only for pure EP-sharded
    routed MoE, passes it via hier_comm.sparse_rs_hint around return_to_dp_local, and clears it."""
    from contextlib import contextmanager
    from sglang.srt.models.deepseek_common import moe_transport

    ids = torch.zeros((128, 6), dtype=torch.int32)
    routed = SimpleNamespace(topk_output=SimpleNamespace(topk_ids=ids))
    moe = SimpleNamespace(
        num_fused_shared_experts=0,
        experts=SimpleNamespace(
            moe_ep_size=8, moe_ep_rank=3, num_local_experts=48, num_experts=384
        ),
    )

    with patch.object(
        moe_transport, "get_parallel", return_value=SimpleNamespace(tp_size=8)
    ):
        hint = moe_transport._extract_sparse_rs_hint(moe, routed)
        assert hint == (ids, 144, 192)

        # Fused shared experts -> refuse (inactive rows are NOT guaranteed zero!)
        moe.num_fused_shared_experts = 1
        assert moe_transport._extract_sparse_rs_hint(moe, routed) is None
        moe.num_fused_shared_experts = 0

        # Non-EP (ep_size=1) -> refuse
        moe.experts.moe_ep_size = 1
        assert moe_transport._extract_sparse_rs_hint(moe, routed) is None

    # Verify return_output wraps return_to_dp_local in sparse_rs_hint and clears _sparse_rs_hint
    trace = []

    class _FakeHier:
        disabled = False

        @contextmanager
        def sparse_rs_hint(self, topk_ids, ep_start, ep_end):
            trace.append(("enter", topk_ids is ids, ep_start, ep_end))
            try:
                yield
            finally:
                trace.append(("exit",))

    tr = object.__new__(moe_transport.MoeRowTransport)
    tr.batch = None
    tr._use_cp = False
    tr._use_tp_moe_gather = True
    tr._use_tp_attn_a2a_scatter = False
    tr._shared_local = None
    tr._a2a_scatter_chunks = None
    tr.dp_return = None
    tr._sparse_rs_hint = (ids, 144, 192)

    fake_par = SimpleNamespace(tp_group=SimpleNamespace(hierarchical_numa_comm=_FakeHier()))
    with (
        patch.object(moe_transport, "get_parallel", return_value=fake_par),
        patch.object(
            moe_transport,
            "return_to_dp_local",
            side_effect=lambda x, fb, fn: (trace.append(("return_to_dp_local",)) or x),
        ),
    ):
        tr.return_output(torch.empty((128, 16)))

    assert trace == [
        ("enter", True, 144, 192),
        ("return_to_dp_local",),
        ("exit",),
    ]
    assert tr._sparse_rs_hint is None


def test_dspark_draft_row_bytes_ep_range_and_chunked_prefill_ag():
    """Verify DSpark draft width (top_k=3 -> 5312 B / 2656 bf16), draft EP range
    (E=128 -> 16/rank), and exact 8-rank bit-for-bit chunked hierarchical prefill AG."""
    from sglang.srt.models.deepseek_common import moe_transport

    # 1) DSpark V4.1 draft wire row width (H=5120, top_k=3): 5120 + 160 + 24 = 5304 -> 5312 B (2656 bf16)
    assert sm120_rmg._row_bytes(5120, 3) == 5312
    assert sm120_rmg._row_bytes(5120, 3) // 2 == 2656

    # 2) DSpark V4.1 draft EP range (E=128, EP=8 -> 16 experts/rank)
    draft_ids = torch.zeros((128, 3), dtype=torch.int32)
    draft_routed = SimpleNamespace(topk_output=SimpleNamespace(topk_ids=draft_ids))
    draft_moe = SimpleNamespace(
        is_nextn=True,
        is_deepseek_v4=True,
        num_fused_shared_experts=0,
        experts=SimpleNamespace(
            moe_ep_size=8, moe_ep_rank=5, num_local_experts=16, num_experts=128
        ),
    )
    with patch.object(
        moe_transport, "get_parallel", return_value=SimpleNamespace(tp_size=8)
    ):
        assert moe_transport._extract_sparse_rs_hint(draft_moe, draft_routed) == (
            draft_ids,
            80,
            96,
        )

    # 3) Chunked hierarchical prefill AG: exact 8-rank bit-for-bit equivalence on uniform sizes=[1280]*8
    rows = 1280
    row_bytes = 5328
    width_bf16 = row_bytes // 2
    torch.manual_seed(123)
    per_rank_local = [
        torch.randint(0, 256, (rows, row_bytes), dtype=torch.uint8) for _ in range(8)
    ]
    ref_global = torch.cat(per_rank_local, dim=0)

    chunk_sizes_seen = []

    class _FakeHierAg:
        disabled = False
        island_size = 4
        supports_skip_ag_transpose = True

        def max_ag_chunk_rows(self, w):
            assert w == width_bf16
            return 512

        def should_hierarchical_ag(self, out_t, in_t):
            return in_t.shape[0] <= 512

        def hierarchical_all_gather(self, out_t, in_t, *, skip_transpose=False):
            assert skip_transpose is True
            c = in_t.shape[0]
            # Locate which chunk slice `in_t` came from by matching rank 0's local buffer
            off = sum(chunk_sizes_seen)
            chunk_sizes_seen.append(c)
            # Emit pair-major [k=4, isl=2, c, width_bf16] directly into out_t
            canon_chunk = torch.stack(
                [per_rank_local[r][off : off + c].view(torch.bfloat16) for r in range(8)],
                dim=0,
            ).view(2, 4, c, width_bf16)
            out_t.view(4, 2, c, width_bf16).copy_(canon_chunk.transpose(0, 1))

    fake_tp = SimpleNamespace(
        world_size=8,
        hierarchical_numa_comm=_FakeHierAg(),
        all_gatherv=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not call all_gatherv")),
    )
    out_global = torch.empty((8 * rows, row_bytes), dtype=torch.uint8)
    with (
        envs.SGLANG_SM120_HIER_PREFILL_AG.override(True),
        patch.object(sm120_rmg, "_is_cuda_stream_capturing", return_value=False),
    ):
        ok = sm120_rmg._try_chunked_hier_prefill_ag(
            fake_tp, per_rank_local[0], out_global, [rows] * 8, row_bytes
        )
    assert ok is True
    assert chunk_sizes_seen == [512, 512, 256]
    assert torch.equal(out_global, ref_global)

    # Uneven sizes (e.g. prefill_32k_c4 idle ranks) -> cleanly returns False so all_gatherv runs
    with (
        envs.SGLANG_SM120_HIER_PREFILL_AG.override(True),
        patch.object(sm120_rmg, "_is_cuda_stream_capturing", return_value=False),
    ):
        assert (
            sm120_rmg._try_chunked_hier_prefill_ag(
                fake_tp,
                per_rank_local[0],
                torch.empty((4 * rows, row_bytes), dtype=torch.uint8),
                [rows, rows, rows, rows, 0, 0, 0, 0],
                row_bytes,
            )
            is False
        )


def test_varlen_captured_uniform_replay_tail_uses_hier_ag_zero_transpose():
    """Captured uniform SUM_LEN batches (DecoderReplayTail CUDA Graph) must dispatch
    to CUDA-Graph-safe hierarchical_all_gather(skip_transpose=True) and pass
    ag_local_rows + TRANSPOSED_2X4=True into _unpack_and_swizzle_routed_rows_kernel."""
    events = []

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                events.append((self.name, args, kwargs))

            return _launch

    class _FakeHierComm:
        disabled = False
        island_size = 4
        supports_skip_ag_transpose = True

        def should_hierarchical_ag(self, out_t, in_t):
            return True

        def hierarchical_all_gather(self, out_t, in_t, *, skip_transpose=False):
            events.append(("hier_ag", tuple(in_t.shape), skip_transpose))

        def should_varlen_routed_ag(self, *a, **kw):
            raise AssertionError("should not enter eager varlen path during graph capture")

    fake_tp = SimpleNamespace(
        world_size=8,
        rank_in_group=0,
        hierarchical_numa_comm=_FakeHierComm(),
        all_gatherv=lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("must not fall back to NCCL all_gatherv on captured uniform tail")
        ),
    )
    moe = SimpleNamespace(
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=6)),
        experts=SimpleNamespace(num_experts=384),
        gate=SimpleNamespace(weight=torch.empty((384, 128))),
    )
    local = torch.randn((32, 128), dtype=torch.bfloat16)

    with (
        envs.SGLANG_SM120_HIER_PREFILL_AG.override(True),
        envs.SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK.override(True),
        patch.object(sm120_rmg, "_use_fused_routed_mxfp8_pack", return_value=True),
        patch.object(sm120_rmg, "_is_cuda_stream_capturing", return_value=True),
        patch.object(sm120_rmg, "_note_dp_gather_in_prefill_graph"),
        patch.object(sm120_rmg, "get_dp_global_num_tokens", return_value=[32] * 8),
        patch.object(sm120_rmg, "dp_slot_in", return_value=0),
        patch.object(
            sm120_rmg,
            "_route_local_cuda",
            return_value=(
                torch.zeros((32, 6), dtype=torch.int32),
                torch.ones((32, 6), dtype=torch.float32),
            ),
        ),
        patch.object(
            sm120_rmg, "_quantize_and_pack_routed_rows_prefix_kernel", _FakeKernel("quant_pack_prefix")
        ),
        patch.object(
            sm120_rmg, "_unpack_and_swizzle_routed_rows_kernel", _FakeKernel("unpack_swizzle")
        ),
        patch.object(
            sm120_rmg, "get_parallel", return_value=SimpleNamespace(tp_group=fake_tp)
        ),
    ):
        sm120_rmg.gather_sm120_routed_mxfp8_varlen(moe, local, SimpleNamespace(), None)

    assert ("hier_ag", (32, sm120_rmg._row_bytes(128, 6) // 2), True) in events
    unpack_ev = [e for e in events if e[0] == "unpack_swizzle"]
    assert len(unpack_ev) == 1
    # arg[5] = total (256), arg[6] = ag_local_rows (32), TRANSPOSED_2X4=True
    assert unpack_ev[0][1][5] == 256
    assert unpack_ev[0][1][6] == 32
    assert unpack_ev[0][2]["TRANSPOSED_2X4"] is True


def test_skip_dead_input_ids_global_gather_guards():
    """Verify SGLANG_SM120_SKIP_DEAD_INPUT_IDS_GATHER opt-in gating, zero-reader
    skip, routed-MXFP8 reader skip, and strict rejection on fallback conditions."""
    from sglang.srt.models import deepseek_v4 as dsv4
    from sglang.srt.models.deepseek_common import moe_transport

    def _make_model(has_vl_bias: bool = True, is_hash: bool = False):
        m = object.__new__(dsv4.DeepseekV4Model)
        m.start_layer = 0
        m.end_layer = 2
        m.hidden_size = 5120
        m._can_run_tbo = lambda fb: False
        gate = SimpleNamespace(
            e_score_correction_bias_vl=torch.zeros(1) if has_vl_bias else None
        )
        mlp = SimpleNamespace(is_hash=is_hash, gate=gate, shared_experts=object(), _shared_expert_tp1=True)
        m.layers = [SimpleNamespace(mlp=mlp), SimpleNamespace(mlp=mlp)]
        return m

    max_len_fb = SimpleNamespace(
        dp_padding_mode=SimpleNamespace(is_max_len=lambda: True),
        num_token_non_padded=torch.tensor([4], dtype=torch.int32),
    )
    sum_len_fb = SimpleNamespace(
        dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
        num_token_non_padded=None,
    )
    fake_par = SimpleNamespace(attn_tp_size=1, attn_cp_size=1, tp_size=8)

    # 1) Default OFF -> False
    m = _make_model(has_vl_bias=True)
    with envs.SGLANG_SM120_SKIP_DEAD_INPUT_IDS_GATHER.override(False):
        assert m._can_skip_dead_input_ids_global_gather(max_len_fb, hidden_dtype=torch.bfloat16, local_rows=8) is False

    # 2) Zero hash/VL readers -> True when enabled on CUDA
    m_noreader = _make_model(has_vl_bias=False, is_hash=False)
    with (
        envs.SGLANG_SM120_SKIP_DEAD_INPUT_IDS_GATHER.override(True),
        patch.object(dsv4, "_is_cuda", True),
        patch.object(dsv4, "_is_hip", False),
        patch.object(dsv4, "is_cp_active", return_value=False),
    ):
        assert m_noreader._can_skip_dead_input_ids_global_gather(max_len_fb, hidden_dtype=torch.bfloat16, local_rows=8) is True

    # 3) VL-bias readers -> True ONLY when routed-MXFP8 gather is guaranteed active
    with (
        envs.SGLANG_SM120_SKIP_DEAD_INPUT_IDS_GATHER.override(True),
        envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.override(True),
        envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER_PREFILL.override(True),
        envs.SGLANG_SM120_ROUTED_MXFP8_MIN_ROWS.override(64),
        patch.object(dsv4, "_is_cuda", True),
        patch.object(dsv4, "_is_hip", False),
        patch.object(dsv4, "is_cp_active", return_value=False),
        patch.object(dsv4, "get_parallel", return_value=fake_par),
        patch.object(dsv4, "get_global_dp_buffer_len", return_value=64),
        patch("sglang.srt.layers.dp_attention.world_dp_gather_enabled", return_value=False),
        patch("sglang.srt.layers.dp_attention.is_dp_gatherv_active", return_value=True),
        patch("sglang.srt.layers.dp_attention.get_dp_global_num_tokens", return_value=[8] * 8),
        patch.object(moe_transport, "shared_expert_runs_locally", return_value=True),
        patch.object(sm120_rmg, "_experts_support_sm120_mxfp8", return_value=True),
        patch.object(sm120_rmg, "_has_flashinfer_mxfp8", return_value=True),
    ):
        # MAX_LEN decode (global_rows=64 == 8*8 >= 64) -> True
        assert m._can_skip_dead_input_ids_global_gather(max_len_fb, hidden_dtype=torch.bfloat16, local_rows=8) is True
        # SUM_LEN prefill -> True
        assert m._can_skip_dead_input_ids_global_gather(sum_len_fb, hidden_dtype=torch.bfloat16, local_rows=0) is True
        # Replay tail uniform_rows=8 -> 8*8=64 >= 64 -> True; uniform_rows=4 -> 32 < 64 -> False
        assert m._can_skip_dead_input_ids_global_gather(sum_len_fb, hidden_dtype=torch.bfloat16, uniform_rows=8, layer_start=0) is True
        assert m._can_skip_dead_input_ids_global_gather(sum_len_fb, hidden_dtype=torch.bfloat16, uniform_rows=4, layer_start=0) is False
        # Eager late-layer override_sizes -> checks sum >= min_rows
        assert m._can_skip_dead_input_ids_global_gather(sum_len_fb, hidden_dtype=torch.bfloat16, override_sizes=[8] * 8, layer_start=0) is True
        assert m._can_skip_dead_input_ids_global_gather(sum_len_fb, hidden_dtype=torch.bfloat16, override_sizes=[4] * 8, layer_start=0) is False
        # Non-BF16, None dtype, or missing num_token_non_padded -> False
        assert m._can_skip_dead_input_ids_global_gather(max_len_fb, hidden_dtype=torch.float16, local_rows=8) is False
        assert m._can_skip_dead_input_ids_global_gather(max_len_fb, hidden_dtype=None, local_rows=8) is False
        bad_fb = SimpleNamespace(dp_padding_mode=SimpleNamespace(is_max_len=lambda: True), num_token_non_padded=None)
        assert m._can_skip_dead_input_ids_global_gather(bad_fb, hidden_dtype=torch.bfloat16, local_rows=8) is False
        # TBO active -> False
        m._can_run_tbo = lambda fb: True
        assert m._can_skip_dead_input_ids_global_gather(sum_len_fb, hidden_dtype=torch.bfloat16, local_rows=0) is False


def test_resolve_hidden_dtype_handles_released_and_pending_states():
    """_resolve_hidden_dtype and _state_hidden_dtype never assert on released
    (streams=None) or HcPending states."""
    from sglang.srt.models import deepseek_v4 as dsv4
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.models import deepseek_v4_replay_tail as replay_tail

    bf16 = torch.empty((0, 4, 16), dtype=torch.bfloat16)
    fp16 = torch.empty((0, 4, 16), dtype=torch.float16)

    m = object.__new__(dsv4.DeepseekV4Model)
    m.embed_tokens = SimpleNamespace(weight=torch.empty((8, 16), dtype=torch.bfloat16))

    live_state = mhc.HcState(bf16)
    pending_state = mhc.HcState(mhc.HcPending(bf16, bf16, bf16, bf16))
    released_state = mhc.HcState(bf16)
    released_state.release()
    assert released_state.streams is None

    assert m._resolve_hidden_dtype(bf16) is torch.bfloat16
    assert m._resolve_hidden_dtype(live_state) is torch.bfloat16
    assert m._resolve_hidden_dtype(pending_state) is torch.bfloat16
    assert m._resolve_hidden_dtype(released_state, fallback_dtype=torch.float16) is torch.float16
    assert m._resolve_hidden_dtype(released_state) is torch.bfloat16
    assert replay_tail._state_hidden_dtype(live_state, m) is torch.bfloat16
    assert replay_tail._state_hidden_dtype(pending_state, m) is torch.bfloat16
    assert replay_tail._state_hidden_dtype(released_state, m) is torch.bfloat16

    m_no_embed = object.__new__(dsv4.DeepseekV4Model)
    assert m_no_embed._resolve_hidden_dtype(released_state) is None
    assert replay_tail._state_hidden_dtype(released_state, m_no_embed) is None
    assert m._resolve_hidden_dtype(fp16) is torch.float16


def test_idle_rank_eager_late_dp_counts_released_state_no_crash():
    """Regression (#358): idle DP ranks running eager late_dp_counts (tail=None,
    use_tail_graph=False) have state.release() called by earlier CUDA layers so
    state.streams is None at i == late_layer_start. Verify zero AssertionError
    and exact late_layer_vl_routing / skip_dead_input_ids_global_gather behavior."""
    from sglang.srt.models import deepseek_v4 as dsv4
    from sglang.srt.models import deepseek_v4_mhc as mhc

    for late_vl, skip_ret, expect_gather, expect_skip_calls in [
        (False, True, False, 0),
        (True, True, False, 1),
        (True, False, True, 1),
    ]:
        held_state = {}
        late_layer_seen_ids = []
        skip_calls = []
        gather_calls = []
        exit_dp_calls = []

        class _FakeResidualBatch:
            def start(self, fb):
                pass

            def set_written(self, st, fb):
                held_state["state"] = st
                return st

            def read_output(self, hs, fb, read_op, extra):
                return mhc.HcState(torch.zeros((0, 4, 16), dtype=torch.bfloat16))

            def clear(self, fb):
                pass

        class _Layer0:
            engram = None
            hc_cfg = None

            def __call__(self, *, positions, hidden_states, input_ids, forward_batch, input_ids_global):
                # Mirrors deepseek_v4_boundary.py releasing consumed HcState on CUDA.
                held_state["state"].release()
                assert held_state["state"].streams is None
                return hidden_states

        class _Layer1:
            engram = None
            hc_cfg = None

            def __call__(self, *, positions, hidden_states, input_ids, forward_batch, input_ids_global):
                late_layer_seen_ids.append(input_ids_global)
                return hidden_states

        m = object.__new__(dsv4.DeepseekV4Model)
        m.pp_group = SimpleNamespace(world_size=1)
        m.start_layer = 0
        m.end_layer = 2
        m.late_layer_start = 1
        m.late_layer_vl_routing = late_vl
        m.engram_hasher = None
        m.decoder_replay_tail = None
        m.dspark_layers_to_capture = None
        m.moe_a2a_backend = SimpleNamespace(is_none=lambda: True)
        m.layers = [_Layer0(), _Layer1()]
        m._hoist_engram_kv = lambda *a, **kw: None

        def _fake_can_skip(fb, **kwargs):
            skip_calls.append(kwargs)
            return skip_ret

        m._can_skip_dead_input_ids_global_gather = _fake_can_skip

        def _fake_gather_late(ids, counts, fb):
            gather_calls.append(counts)
            return torch.zeros((sum(counts),), dtype=torch.int64)

        idle_fb = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_extend=lambda: False,
                is_extend_without_speculative=lambda: False,
                is_idle=lambda: True,
            ),
            is_extend_in_batch=True,
        )
        fake_par = SimpleNamespace(attn_dp_size=8, tp_size=8, attn_tp_size=1, attn_cp_size=1)
        fake_fwd = SimpleNamespace(sp_active=False)

        with (
            patch.object(dsv4, "_is_cuda", True),
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "is_cp_active", return_value=False),
            patch.object(dsv4, "get_parallel", return_value=fake_par),
            patch.object(dsv4, "get_forward", return_value=fake_fwd),
            patch.object(dsv4, "late_layer_dp_counts", return_value=[1024, 0, 0, 0, 0, 0, 0, 0]),
            patch.object(dsv4, "enter_late_layer_dp", return_value="saved_dp"),
            patch.object(dsv4, "exit_late_layer_dp", side_effect=lambda fb, s: exit_dp_calls.append(s)),
            patch.object(dsv4, "_gather_late_layer_ids", side_effect=_fake_gather_late),
            patch.object(dsv4, "residual_batch", _FakeResidualBatch()),
            patch.object(dsv4, "check_cuda_graph_backend", return_value=True),
        ):
            residual, pre, tail = m._forward_layers_hc_pre_from_prev(
                positions=torch.empty((0,), dtype=torch.int64),
                hidden_states=torch.empty((0, 4, 16), dtype=torch.bfloat16),
                forward_batch=idle_fb,
                input_ids=torch.empty((0,), dtype=torch.int64),
                input_ids_global=None,
                capture_dspark=False,
                dspark_aux_hidden_states=None,
            )

        assert residual.dtype is torch.bfloat16
        assert pre is None and tail is None
        assert exit_dp_calls == ["saved_dp"]
        assert len(skip_calls) == expect_skip_calls
        if expect_skip_calls:
            assert skip_calls[0]["hidden_dtype"] is torch.bfloat16
            assert skip_calls[0]["override_sizes"] == [1024, 0, 0, 0, 0, 0, 0, 0]
            assert skip_calls[0]["layer_start"] == 1
        assert len(gather_calls) == (1 if expect_gather else 0)
        assert len(late_layer_seen_ids) == 1
        if expect_gather:
            assert late_layer_seen_ids[0] is not None and late_layer_seen_ids[0].shape == (1024,)
        else:
            assert late_layer_seen_ids[0] is None


def test_p4_routed_mxfp8_gather_records_ag_meta_and_nreal_hint():
    """Verify Phase 4 routed-MXFP8 gather wiring:
    1) MAX_LEN dense hierarchical_all_gather wraps ag_nreal_hint and records
       note_routed_ag_meta(topk_ids_complete=True, n_real_ptr=n_real, rows=rows).
    2) MAX_LEN sparse hierarchical_sparse_routed_ag records topk_ids_complete=False.
    3) SUM_LEN varlen gather activates via p4_striped_ag_enabled=True even when
       SGLANG_SM120_VARLEN_HIER_PREFILL=False, and calls note_routed_ag_meta
       with n_real_ptr=None, rows=slot (no NameError!).
    4) Dead-CTA branch skip in _unpack_and_swizzle_routed_rows_kernel.
    """
    import contextlib
    import inspect

    src = inspect.getsource(sm120_rmg._unpack_and_swizzle_routed_rows_kernel.fn)
    assert "if pid1 * BLOCK < H:" in src
    assert "if (pid1 + 1) * BLOCK > H:" in src

    events = []

    class _FakeKernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: None

    @contextlib.contextmanager
    def _ag_nreal_hint(n_real, **kw):
        events.append(("ag_nreal_hint", n_real, kw["rows"], kw["row_bytes"]))
        yield

    def _make_hier(*, sparse_max_len=False, striped_varlen=False):
        return SimpleNamespace(
            disabled=False,
            supports_skip_ag_transpose=True,
            island_size=4,
            p4_striped_ag_enabled=striped_varlen,
            ag_nreal_hint=_ag_nreal_hint,
            should_sparse_routed_ag=lambda *a, **kw: sparse_max_len,
            hierarchical_sparse_routed_ag=lambda *a, **kw: events.append(("sparse_ag",)),
            should_hierarchical_ag=lambda *a, **kw: True,
            hierarchical_all_gather=lambda *a, **kw: events.append(("hier_ag",)),
            should_varlen_routed_ag=lambda *a, **kw: striped_varlen,
            hierarchical_varlen_routed_ag=lambda *a, **kw: events.append(("varlen_ag", tuple(kw["sizes"]))),
            note_routed_ag_meta=lambda **kw: events.append(
                ("ag_meta", kw["topk_ids_complete"], kw["n_real_ptr"] is not None, kw["rows"])
            ),
        )

    moe = SimpleNamespace(
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=6)),
        experts=SimpleNamespace(num_experts=384),
        gate=SimpleNamespace(weight=torch.empty((384, 128))),
    )
    local = torch.randn((32, 128), dtype=torch.bfloat16)
    n_real = torch.tensor([12], dtype=torch.int32)
    fb = SimpleNamespace(num_token_non_padded=n_real)

    # 1) MAX_LEN dense hierarchical AG -> ag_nreal_hint + topk_ids_complete=True
    events.clear()
    fake_tp = SimpleNamespace(world_size=8, hierarchical_numa_comm=_make_hier(sparse_max_len=False))
    with (
        envs.SGLANG_SM120_SPARSE_IPC_AG.override(False),
        patch.object(sm120_rmg, "_use_fused_routed_mxfp8_pack", return_value=True),
        patch.object(sm120_rmg, "_note_dp_gather_in_prefill_graph"),
        patch.object(sm120_rmg, "_route_local_cuda", return_value=(torch.zeros((32, 6), dtype=torch.int32), torch.ones((32, 6)))),
        patch.object(sm120_rmg, "_quantize_and_pack_routed_rows_kernel", _FakeKernel()),
        patch.object(sm120_rmg, "_unpack_and_swizzle_routed_rows_kernel", _FakeKernel()),
        patch.object(sm120_rmg, "get_parallel", return_value=SimpleNamespace(tp_group=fake_tp)),
    ):
        sm120_rmg.gather_sm120_routed_mxfp8(moe, local, fb, None)
    assert any(e[0] == "ag_nreal_hint" and e[2] == 32 for e in events)
    assert ("ag_meta", True, True, 32) in events

    # 2) MAX_LEN sparse AG -> topk_ids_complete=False
    events.clear()
    fake_tp = SimpleNamespace(world_size=8, hierarchical_numa_comm=_make_hier(sparse_max_len=True))
    with (
        envs.SGLANG_SM120_SPARSE_IPC_AG.override(True),
        envs.SGLANG_SM120_SPARSE_IPC_AG_MIN_ROWS.override(1),
        patch.object(sm120_rmg, "_use_fused_routed_mxfp8_pack", return_value=True),
        patch.object(sm120_rmg, "_can_use_sparse_ag_for_moe", return_value=True),
        patch.object(sm120_rmg, "_note_dp_gather_in_prefill_graph"),
        patch.object(sm120_rmg, "_route_local_cuda", return_value=(torch.zeros((32, 6), dtype=torch.int32), torch.ones((32, 6)))),
        patch.object(sm120_rmg, "_quantize_and_pack_routed_rows_kernel", _FakeKernel()),
        patch.object(sm120_rmg, "_unpack_and_swizzle_routed_rows_kernel", _FakeKernel()),
        patch.object(sm120_rmg, "get_parallel", return_value=SimpleNamespace(tp_group=fake_tp)),
    ):
        sm120_rmg.gather_sm120_routed_mxfp8(moe, local, fb, None)
    assert ("sparse_ag",) in events
    assert ("ag_meta", False, True, 32) in events

    # 3) SUM_LEN varlen gather with p4_striped_ag_enabled=True (even with VARLEN_HIER_PREFILL=False)
    events.clear()
    fake_tp = SimpleNamespace(world_size=8, hierarchical_numa_comm=_make_hier(striped_varlen=True))
    c1_sizes = [64, 0, 0, 0, 0, 0, 0, 0]
    with (
        envs.SGLANG_SM120_VARLEN_HIER_PREFILL.override(False),
        envs.SGLANG_SM120_SPARSE_IPC_AG.override(False),
        patch.object(sm120_rmg, "_use_fused_routed_mxfp8_pack", return_value=True),
        patch.object(sm120_rmg, "_can_use_sparse_ag_for_moe", return_value=True),
        patch.object(sm120_rmg, "_is_cuda_stream_capturing", return_value=False),
        patch.object(sm120_rmg, "_note_dp_gather_in_prefill_graph"),
        patch.object(sm120_rmg, "get_dp_global_num_tokens", return_value=c1_sizes),
        patch.object(sm120_rmg, "dp_slot_in", return_value=0),
        patch.object(sm120_rmg, "_route_local_cuda", return_value=(torch.zeros((32, 6), dtype=torch.int32), torch.ones((32, 6)))),
        patch.object(sm120_rmg, "_quantize_and_pack_routed_rows_prefix_kernel", _FakeKernel()),
        patch.object(sm120_rmg, "_unpack_and_swizzle_routed_rows_kernel", _FakeKernel()),
        patch.object(sm120_rmg, "get_parallel", return_value=SimpleNamespace(tp_group=fake_tp)),
    ):
        sm120_rmg.gather_sm120_routed_mxfp8_varlen(moe, local, SimpleNamespace(), None)
    assert ("varlen_ag", tuple(c1_sizes)) in events
    assert ("ag_meta", False, False, 64) in events
