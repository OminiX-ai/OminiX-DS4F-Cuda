"""CPU unit tests for SM120 pure-Triton BF16x3 mHC projection and DP prefill fusion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import sglang.kernels.ops.layernorm.mhc as kernels_mhc
from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4_mhc as model_mhc
from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayerBase
from sglang.srt.runtime_context import override_platform

HIDDEN = 5120
HC_MULT = 4
SINKHORN_ITERS = 20
RMS_EPS = 1e-6
HC_EPS = 1e-6
MIX = (2 + HC_MULT) * HC_MULT  # 24
K = HC_MULT * HIDDEN  # 20480


def _sm120_platform():
    return override_platform(
        is_sm90=False, is_sm100=False, is_sm120=True, is_blackwell=True
    )


def _make_layer(w: torch.Tensor, scale: torch.Tensor, base: torch.Tensor):
    norm = SimpleNamespace(
        weight=torch.ones(HIDDEN, dtype=torch.bfloat16),
        variance_epsilon=RMS_EPS,
    )
    layer = SimpleNamespace(
        input_layernorm=norm,
        post_attention_layernorm=norm,
        config=SimpleNamespace(model_type="deepseek_v41"),
        hc_pre_from_prev_sublayer=True,
        hc_attn_fn=w,
        hc_ffn_fn=-w,
        hc_attn_scale=scale,
        hc_ffn_scale=scale,
        hc_attn_base=base,
        hc_ffn_base=base,
        hc_cfg=model_mhc.HcConfig(
            HC_MULT, SINKHORN_ITERS, HC_EPS, RMS_EPS, HIDDEN, True, False
        ),
        hc_mult=HC_MULT,
        hc_sinkhorn_iters=SINKHORN_ITERS,
        rms_norm_eps=RMS_EPS,
        hc_eps=HC_EPS,
    )
    layer._init_hyper_connections = lambda: (
        DeepseekV4DecoderLayerBase._init_hyper_connections(layer)
    )
    return layer


def _fp64_reference(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, base: torch.Tensor):
    xd = x.flatten(1).double()
    wd = w.double()
    z = (xd @ wd.T) * torch.rsqrt(xd.square().mean(-1, keepdim=True) + RMS_EPS)
    pre = torch.sigmoid(z[:, :HC_MULT] * scale[0].double() + base[:HC_MULT].double()) + HC_EPS
    post = 2.0 * torch.sigmoid(
        z[:, HC_MULT : 2 * HC_MULT] * scale[1].double() + base[HC_MULT : 2 * HC_MULT].double()
    )
    comb = (z[:, 2 * HC_MULT :] * scale[2].double() + base[2 * HC_MULT :].double()).reshape(
        -1, HC_MULT, HC_MULT
    )
    comb = (comb - comb.amax(-1, keepdim=True)).exp()
    comb = comb / comb.sum(-1, keepdim=True) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return pre, post, comb


def _simulate_packed_bf16x3(
    x_flat: torch.Tensor,
    weight_parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scale: torch.Tensor,
    base: torch.Tensor,
    slices: int,
):
    """Exact CPU mathematical mirror of _hc_mix_stats_bf16x3_packed_kernel + reduce_sinkhorn."""
    m, k = x_flat.shape
    k_per_slice = k // slices
    pack_stride = max(kernels_mhc._HC_MIX_PACKED_STRIDE, 32)
    part_buf = torch.zeros((m, slices, pack_stride), dtype=torch.float32)
    w_hi, w_mid, w_lo = weight_parts
    for s in range(slices):
        sl = slice(s * k_per_slice, (s + 1) * k_per_slice)
        xs = x_flat[:, sl].float()
        hi = xs @ w_hi[:, sl].float().T
        mid = xs @ w_mid[:, sl].float().T
        lo = xs @ w_lo[:, sl].float().T
        part_buf[:, s, :MIX] = (hi + mid) + lo
        part_buf[:, s, MIX] = xs.square().sum(dim=1)

    reduced = part_buf.sum(dim=1)
    a_pre = reduced[:, :HC_MULT]
    a_post = reduced[:, HC_MULT : 2 * HC_MULT]
    a_comb = reduced[:, 2 * HC_MULT : MIX].reshape(m, HC_MULT, HC_MULT)
    sq = reduced[:, MIX]
    rsqrt = 1.0 / torch.sqrt(sq * (1.0 / k) + RMS_EPS)

    pre = torch.sigmoid(a_pre * rsqrt[:, None] * scale[0] + base[:HC_MULT]) + HC_EPS
    post = 2.0 * torch.sigmoid(
        a_post * rsqrt[:, None] * scale[1] + base[HC_MULT : 2 * HC_MULT]
    )
    comb = (
        a_comb * rsqrt[:, None, None] * scale[2]
        + base[2 * HC_MULT :].reshape(HC_MULT, HC_MULT)
    )
    comb = torch.exp(comb - comb.amax(dim=-1, keepdim=True))
    comb = comb / comb.sum(dim=-1, keepdim=True) + HC_EPS
    comb = comb / (comb.sum(dim=-2, keepdim=True) + HC_EPS)
    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + HC_EPS)
    return pre, post, comb


def test_env_defaults_are_off():
    assert envs.SGLANG_OPT_SM120_MHC_BF16X3.default is False
    assert envs.SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS.default == 1
    assert envs.SGLANG_OPT_SM120_MHC_DP_PREFILL_FUSION.default is False


@pytest.mark.parametrize(
    "m,k,expected",
    [
        (1, 20480, (64, 16)),
        (16, 20480, (64, 16)),
        (17, 20480, (64, 32)),
        (24, 20480, (64, 32)),
        (32, 20480, (64, 32)),
        (64, 20480, (64, 32)),
        (128, 20480, (64, 64)),
        (256, 20480, (32, 64)),
        (512, 20480, (16, 64)),
        (1024, 20480, (16, 64)),
        (2048, 20480, (16, 128)),
        (4096, 20480, (16, 128)),
        (16384, 20480, (16, 128)),
        (65536, 20480, (16, 128)),
        (64, 4096, (64, 32)),
        (512, 1024, (16, 64)),
        (512, 192, (3, 64)),
        (32, 64, (1, 32)),
    ],
)
def test_sm120_bf16x3_grid_divisibility_and_bands(m, k, expected):
    slices, block_m = kernels_mhc._sm120_bf16x3_grid(m, k)
    assert (slices, block_m) == expected
    assert k % (slices * kernels_mhc._HC_MIX_BF16X3_BLOCK_K) == 0


def test_sm120_opt_in_builds_bf16_parts_without_deepgemm_flag():
    torch.manual_seed(11)
    w = torch.randn(MIX, K, dtype=torch.float32) * 0.01
    scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
    base = torch.randn(MIX, dtype=torch.float32)
    layer = _make_layer(w, scale, base)

    # Default OFF: nothing built when DEEPGEMM_HC_PRENORM is False.
    with (
        _sm120_platform(),
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(False),
        envs.SGLANG_OPT_SM120_MHC_BF16X3.override(False),
    ):
        DeepseekV4DecoderLayerBase.refresh_mhc_norm_weight_cache(layer)
    assert layer._hc_attn_bf16_parts is None
    assert layer.attn_hc.bf16_parts is None

    # Opt-in ON: builds pure-Triton bf16_parts even with DEEPGEMM_HC_PRENORM=False
    # and never populates tf32_parts.
    with (
        _sm120_platform(),
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(False),
        envs.SGLANG_OPT_SM120_MHC_BF16X3.override(True),
    ):
        DeepseekV4DecoderLayerBase.refresh_mhc_norm_weight_cache(layer)
    assert layer._hc_attn_bf16_parts is not None
    assert len(layer._hc_attn_bf16_parts) == 3
    assert all(p.shape == (MIX, K) and p.dtype == torch.bfloat16 for p in layer._hc_attn_bf16_parts)
    assert layer._hc_attn_tf32_parts is None
    assert layer.attn_hc.bf16_parts is layer._hc_attn_bf16_parts


def test_sm120_mix_stats_dispatch_for_decode_and_prefill():
    torch.manual_seed(17)
    w = torch.randn(MIX, K, dtype=torch.float32) * 0.01
    scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
    base = torch.randn(MIX, dtype=torch.float32)
    layer = _make_layer(w, scale, base)

    with (
        _sm120_platform(),
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(False),
        envs.SGLANG_OPT_SM120_MHC_BF16X3.override(True),
    ):
        DeepseekV4DecoderLayerBase.refresh_mhc_norm_weight_cache(layer)

    bf16_calls = []
    partial_calls = []

    def fake_bf16(*args, **kwargs):
        bf16_calls.append((args[0].shape[0], kwargs))
        m = args[0].shape[0]
        return torch.zeros(m, HC_MULT), torch.zeros(m, HC_MULT), torch.zeros(m, HC_MULT, HC_MULT)

    def fake_partial(*args, **kwargs):
        partial_calls.append(args[0].shape[0])
        m = args[0].shape[0]
        return torch.zeros(m, HC_MULT), torch.zeros(m, HC_MULT), torch.zeros(m, HC_MULT, HC_MULT)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def make_fake_cuda(m: int):
        t = torch.zeros((m, HC_MULT, HIDDEN), dtype=torch.bfloat16)
        return t.as_subclass(_FakeCudaTensor)

    with (
        _sm120_platform(),
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(False),
        envs.SGLANG_OPT_SM120_MHC_BF16X3.override(True),
        patch.object(torch.version, "cuda", "12.8"),
        patch.object(kernels_mhc, "hc_mix_stats_sinkhorn_bf16x3", side_effect=fake_bf16),
        patch.object(kernels_mhc, "hc_mix_stats_sinkhorn", side_effect=fake_partial),
    ):
        for m in (1, 16, 24, 32, 64, 128, 512, 4096):
            model_mhc._mix_stats_impl(layer.attn_hc, make_fake_cuda(m))
        model_mhc._mix_stats_impl(layer.attn_hc, make_fake_cuda(0))

    assert [(m, kw.get("sm120_packed")) for m, kw in bf16_calls] == [
        (1, True),
        (16, True),
        (24, True),
        (32, True),
        (64, True),
        (128, True),
        (512, True),
        (4096, True),
    ]
    assert partial_calls == [0]

    # Custom MIN_TOKENS threshold routes smaller rows to hc_mix_stats_sinkhorn.
    bf16_calls.clear()
    partial_calls.clear()
    with (
        _sm120_platform(),
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(False),
        envs.SGLANG_OPT_SM120_MHC_BF16X3.override(True),
        envs.SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS.override(24),
        patch.object(torch.version, "cuda", "12.8"),
        patch.object(kernels_mhc, "hc_mix_stats_sinkhorn_bf16x3", side_effect=fake_bf16),
        patch.object(kernels_mhc, "hc_mix_stats_sinkhorn", side_effect=fake_partial),
    ):
        for m in (1, 16, 24, 32):
            model_mhc._mix_stats_impl(layer.attn_hc, make_fake_cuda(m))
    assert [(m, kw.get("sm120_packed")) for m, kw in bf16_calls] == [
        (24, True),
        (32, True),
    ]
    assert partial_calls == [1, 16]

    # Batch-invariant mode must bypass bf16x3 even when opt-in is True.
    bf16_calls.clear()
    partial_calls.clear()
    with (
        _sm120_platform(),
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(False),
        envs.SGLANG_OPT_SM120_MHC_BF16X3.override(True),
        patch.object(torch.version, "cuda", "12.8"),
        patch.object(model_mhc, "is_batch_invariant_mode_enabled", return_value=True),
        patch("sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled", return_value=True),
        patch.object(kernels_mhc, "hc_mix_stats_sinkhorn_bf16x3", side_effect=fake_bf16),
        patch.object(kernels_mhc, "hc_mix_stats_sinkhorn", side_effect=fake_partial),
    ):
        model_mhc._mix_stats_impl(layer.attn_hc, make_fake_cuda(512))
    assert bf16_calls == []
    assert partial_calls == [512]


@pytest.mark.parametrize("num_tokens", [1, 8, 16, 24, 32, 64, 128, 512])
def test_sm120_packed_bf16x3_matches_fp64_reference(num_tokens):
    torch.manual_seed(100 + num_tokens)
    x = torch.randn(num_tokens, HC_MULT, HIDDEN, dtype=torch.bfloat16)
    w = torch.randn(MIX, K, dtype=torch.float32) * 0.01
    scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
    base = torch.randn(MIX, dtype=torch.float32)
    parts = kernels_mhc.split_bf16_hc_weight(w)
    slices, _ = kernels_mhc._sm120_bf16x3_grid(num_tokens, K)

    actual = _simulate_packed_bf16x3(x.flatten(1), parts, scale, base, slices)
    expected = _fp64_reference(x, w, scale, base)
    for res, exp in zip(actual, expected):
        torch.testing.assert_close(res.double(), exp, rtol=1e-5, atol=2e-6)


def test_packed_launcher_contract_and_empty_rows():
    torch.manual_seed(7)
    w = torch.randn(MIX, K, dtype=torch.float32) * 0.01
    parts = kernels_mhc.split_bf16_hc_weight(w)
    scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
    base = torch.randn(MIX, dtype=torch.float32)

    # m == 0 returns empty outputs without launching any kernel.
    empty_x = torch.empty((0, K), dtype=torch.bfloat16)
    pre, post, comb = kernels_mhc.hc_mix_stats_sinkhorn_bf16x3(
        empty_x, parts, scale, base, SINKHORN_ITERS, RMS_EPS, HC_EPS, sm120_packed=True
    )
    assert pre.shape == (0, HC_MULT)
    assert post.shape == (0, HC_MULT)
    assert comb.shape == (0, HC_MULT, HC_MULT)

    # Verify packed kernel grid, buffer layout, and launch kwargs on m=512.
    recorded = {}

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                recorded[self.name] = (grid, args, kwargs)

            return _launch

    x = torch.randn((512, K), dtype=torch.bfloat16)
    with (
        patch.object(kernels_mhc, "_hc_mix_stats_bf16x3_packed_kernel", _FakeKernel("stats")),
        patch.object(kernels_mhc, "_hc_mix_reduce_sinkhorn_packed_kernel", _FakeKernel("reduce")),
    ):
        kernels_mhc.hc_mix_stats_sinkhorn_bf16x3(
            x, parts, scale, base, SINKHORN_ITERS, RMS_EPS, HC_EPS, sm120_packed=True
        )

    stats_grid, stats_args, stats_kw = recorded["stats"]
    reduce_grid, reduce_args, reduce_kw = recorded["reduce"]
    assert stats_grid == (8, 16)
    part_buf = stats_args[4]
    assert part_buf.shape == (512, 16, 32)
    assert stats_kw["NUM_SLICES"] == 16
    assert stats_kw["BLOCK_M"] == 64
    assert stats_kw["PACK_STRIDE"] == 32
    assert stats_kw["num_warps"] == 4
    assert stats_kw["num_stages"] == 3
    assert reduce_grid == (512,)
    assert reduce_args[0] is part_buf
    assert reduce_kw["NUM_SLICES"] == 16
    assert reduce_kw["PACK_STRIDE"] == 32
    assert reduce_kw["num_warps"] == 1


def test_dp_prefill_post_combine_fusion_dispatch():
    cfg = model_mhc.HcConfig(HC_MULT, SINKHORN_ITERS, HC_EPS, RMS_EPS, HIDDEN, True, False)
    hc = SimpleNamespace(cfg=cfg)
    norm = SimpleNamespace(
        weight=torch.ones(HIDDEN, dtype=torch.bfloat16),
        variance_epsilon=RMS_EPS,
    )
    nxt = model_mhc.HcNextBoundary(
        norm=norm, norm_fusable=True, accepts_mxfp8=False, extend=True
    )

    def make_inputs(m: int):
        y = torch.zeros((m, HIDDEN), dtype=torch.bfloat16)
        res = torch.zeros((m, HC_MULT, HIDDEN), dtype=torch.bfloat16)
        pre = torch.zeros((m, HC_MULT), dtype=torch.float32)
        post = torch.zeros((m, HC_MULT), dtype=torch.float32)
        comb = torch.zeros((m, HC_MULT, HC_MULT), dtype=torch.float32)
        return y, res, (pre, post, comb)

    prefill_calls = []
    post_calls = []

    def fake_prefill(x, residual, post_mix, comb, pre, weight, eps):
        prefill_calls.append(x.shape[0])
        return residual, x

    def fake_post(cfg_, y, residual, post_mix, comb):
        post_calls.append(y.shape[0])
        return residual

    dp8 = SimpleNamespace(attn_dp_size=8)

    # Default OFF: DP8 @ M=4096 and DP8 @ M=3072 do NOT use mhc_post_combine_norm_prefill.
    with (
        _sm120_platform(),
        envs.SGLANG_OPT_SM120_MHC_DP_PREFILL_FUSION.override(False),
        patch.object(model_mhc, "get_parallel", return_value=dp8),
        patch.object(model_mhc, "post", side_effect=fake_post),
        patch(
            "sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill.mhc_post_combine_norm_prefill",
            side_effect=fake_prefill,
        ),
    ):
        for m in (3072, 4096):
            y, res, coeffs = make_inputs(m)
            model_mhc._post_fusion(hc, y, res, coeffs, nxt)
    assert prefill_calls == []
    assert post_calls == [3072, 4096]

    # Opt-in ON: DP8 @ M=2049, 3072, 4096 all use mhc_post_combine_norm_prefill;
    # non-contiguous tensor falls back safely to post().
    prefill_calls.clear()
    post_calls.clear()
    with (
        _sm120_platform(),
        envs.SGLANG_OPT_SM120_MHC_DP_PREFILL_FUSION.override(True),
        patch.object(model_mhc, "get_parallel", return_value=dp8),
        patch.object(model_mhc, "post", side_effect=fake_post),
        patch(
            "sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill.mhc_post_combine_norm_prefill",
            side_effect=fake_prefill,
        ),
    ):
        for m in (2049, 3072, 4096):
            y, res, coeffs = make_inputs(m)
            model_mhc._post_fusion(hc, y, res, coeffs, nxt)
        # Non-contiguous slice must skip fused kernel cleanly.
        y_big, res_big, _ = make_inputs(6144)
        y_nc = y_big[::2]
        res_nc = res_big[::2]
        coeffs_nc = (
            torch.zeros((3072, HC_MULT)),
            torch.zeros((3072, HC_MULT)),
            torch.zeros((3072, HC_MULT, HC_MULT)),
        )
        assert not y_nc.is_contiguous()
        model_mhc._post_fusion(hc, y_nc, res_nc, coeffs_nc, nxt)
    assert prefill_calls == [2049, 3072, 4096]
    assert post_calls == [3072]


def test_prefill_cuh_relaxes_row_lower_bound():
    cuh = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh"
    )
    src = cuh.read_text(encoding="utf-8")
    assert "CHECK_HOST(m.unwrap() >= 1 && m.unwrap() <= 65536)" in src
