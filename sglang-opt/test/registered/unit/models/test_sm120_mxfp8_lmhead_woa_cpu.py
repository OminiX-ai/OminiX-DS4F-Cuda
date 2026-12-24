"""CPU-only unit tests for Branch 12:
1. SM120 MXFP8 DSpark lm_head backend="auto" dispatch (dspark.py)
2. SM120 MXFP8 wo_a BMM opt-in guards, scale prep, padding, and parity (deepseek_v4.py)
3. SM120 verify indexer grouped K-reuse gate (fp4_indexer.py)
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.models import deepseek_v4, dspark


def _make_v41_config(**overrides):
    cfg = dict(
        model_type="deepseek_v41",
        o_lora_rank=1024,
        o_groups=8,
        num_attention_heads=64,
        head_dim=512,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def _make_mxfp8_quant_config(block=(32, 32), scale_fmt="ue8m0"):
    return Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=list(block),
        scale_fmt=scale_fmt,
    )


def test_woa_env_defaults_false():
    assert envs.SGLANG_OPT_SM120_WOA_BMM_MXFP8.default is False
    assert envs.SGLANG_OPT_SM120_WOA_BMM_MXFP8.get() is False
    assert envs.SGLANG_OPT_SM120_WOA_TRITON_MXFP8.default is False
    assert envs.SGLANG_OPT_SM120_WOA_TRITON_MXFP8.get() is False


def test_sm120_mxfp8_wo_a_enabled_guards(monkeypatch):
    cfg = _make_v41_config()
    qcfg = _make_mxfp8_quant_config()

    monkeypatch.setattr(deepseek_v4, "_is_cuda", True)
    monkeypatch.setattr(
        deepseek_v4, "get_platform", lambda: SimpleNamespace(is_sm120=True)
    )

    # Default OFF
    with envs.SGLANG_OPT_SM120_WOA_TRITON_MXFP8.override(False):
        assert deepseek_v4.sm120_mxfp8_wo_a_enabled(qcfg, config=cfg) is False

    # Opt-in ON with exact V4.1 SM120 [32,32] ue8m0 config -> True
    with envs.SGLANG_OPT_SM120_WOA_TRITON_MXFP8.override(True):
        assert deepseek_v4.sm120_mxfp8_wo_a_enabled(qcfg, config=cfg) is True

        # DSpark draft passes wo_a_fp8=False / wo_a_keeps_quant_config=False -> MUST refuse
        assert (
            deepseek_v4.sm120_mxfp8_wo_a_enabled(
                qcfg, config=cfg, wo_a_fp8=False
            )
            is False
        )
        assert (
            deepseek_v4.sm120_mxfp8_wo_a_enabled(
                qcfg, config=cfg, wo_a_keeps_quant_config=False
            )
            is False
        )

        # Wrong block size or scale_fmt -> False
        assert (
            deepseek_v4.sm120_mxfp8_wo_a_enabled(
                _make_mxfp8_quant_config(block=(128, 128)), config=cfg
            )
            is False
        )
        assert (
            deepseek_v4.sm120_mxfp8_wo_a_enabled(
                _make_mxfp8_quant_config(scale_fmt=None), config=cfg
            )
            is False
        )

        # Non-DSV4 model (e.g. ernie55) or unaligned rank/dim -> False
        assert (
            deepseek_v4.sm120_mxfp8_wo_a_enabled(
                qcfg, config=_make_v41_config(model_type="ernie55")
            )
            is False
        )
        assert (
            deepseek_v4.sm120_mxfp8_wo_a_enabled(
                qcfg, config=_make_v41_config(o_lora_rank=192)
            )
            is False
        )

        # Non-SM120 platform -> False
        monkeypatch.setattr(
            deepseek_v4, "get_platform", lambda: SimpleNamespace(is_sm120=False)
        )
        assert deepseek_v4.sm120_mxfp8_wo_a_enabled(qcfg, config=cfg) is False


def test_setup_sm120_mxfp8_wo_a_scales_exact_ue8m0():
    G, R, D = 2, 128, 256
    # Power-of-two fp32 checkpoint block scales [G*R//32, D//32]
    exps = torch.randint(-6, 7, (G * R // 32, D // 32), dtype=torch.int32)
    scale_fp32 = torch.pow(2.0, exps.float())

    attn = SimpleNamespace(
        use_sm120_mxfp8_wo_a=True,
        n_local_groups=G,
        o_lora_rank=R,
        wo_a=SimpleNamespace(
            weight=torch.zeros((G * R, D), dtype=torch.float8_e4m3fn),
            weight_scale_inv=torch.nn.Parameter(scale_fp32, requires_grad=False),
        ),
        _sm120_wo_a_mxfp8_sf=None,
    )
    fake_model = SimpleNamespace(
        model=SimpleNamespace(
            start_layer=0,
            end_layer=1,
            layers=[SimpleNamespace(self_attn=attn)],
        )
    )

    deepseek_v4.DeepseekV4ForCausalLM._setup_sm120_mxfp8_wo_a_scales(
        fake_model, is_nextn=False
    )

    sf = attn._sm120_wo_a_mxfp8_sf
    assert sf.shape == (G, R, D // 32)
    assert sf.dtype == torch.uint8
    assert sf.is_contiguous() is True
    # Check UE8M0 encoding: 2^e <-> uint8(127 + e) repeated 32x along rows
    expected_u8 = (
        (exps + 127).to(torch.uint8).repeat_interleave(32, dim=0).view(G, R, D // 32)
    )
    assert torch.equal(sf, expected_u8)


def test_sm120_wo_a_triton_config_tiers():
    from sglang.kernels.ops.gemm.sm120_wo_a_mxfp8 import select_sm120_wo_a_triton_config

    assert select_sm120_wo_a_triton_config(16, 1024, 4096, tma_available=True) == (
        "inline",
        16,
        64,
        128,
        4,
        3,
        True,
    )
    assert select_sm120_wo_a_triton_config(32, 1024, 4096, tma_available=True) == (
        "inline",
        32,
        64,
        128,
        4,
        3,
        True,
    )
    assert select_sm120_wo_a_triton_config(64, 1024, 4096, tma_available=True) == (
        "prequant",
        64,
        64,
        128,
        4,
        3,
        True,
    )
    assert select_sm120_wo_a_triton_config(96, 1024, 4096, tma_available=True) == (
        "prequant",
        64,
        64,
        128,
        4,
        3,
        True,
    )
    assert select_sm120_wo_a_triton_config(160, 1024, 4096, tma_available=True) == (
        "prequant",
        64,
        64,
        128,
        4,
        3,
        True,
    )
    assert select_sm120_wo_a_triton_config(1024, 1024, 4096, tma_available=True) == (
        "prequant",
        128,
        64,
        128,
        4,
        3,
        True,
    )
    assert select_sm120_wo_a_triton_config(4096, 1024, 4096, tma_available=True) == (
        "prequant",
        128,
        64,
        128,
        4,
        3,
        True,
    )
    assert select_sm120_wo_a_triton_config(8192, 1024, 4096, tma_available=True) == (
        "prequant",
        128,
        128,
        128,
        8,
        2,
        True,
    )
    # Without TMA, inline & prefill tiers gracefully fall back to use_tma=False
    assert select_sm120_wo_a_triton_config(32, 1024, 4096, tma_available=False)[-1] is False
    assert select_sm120_wo_a_triton_config(4096, 1024, 4096, tma_available=False)[-1] is False


@pytest.mark.parametrize("T", [0, 1, 32, 60, 108, 256])
@pytest.mark.parametrize("fuse_mxfp8_quant", [False, True])
def test_apply_sm120_mxfp8_wo_a_dispatch_and_contracts(monkeypatch, T, fuse_mxfp8_quant):
    from sglang.kernels.ops.gemm import sm120_wo_a_mxfp8 as wo_a_mod
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

    G, R, D = 2, 128, 128
    o = torch.randn((T, G, D), dtype=torch.bfloat16)
    w_fp8 = torch.zeros((G * R, D), dtype=torch.float8_e4m3fn)
    w_sf = torch.full((G, R, D // 32), 127, dtype=torch.uint8)

    calls = []

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append((self.name, grid, args, kwargs))

            return _launch

    monkeypatch.setattr(wo_a_mod, "_has_tma", lambda: False)
    monkeypatch.setattr(
        wo_a_mod,
        "_quant_o_prequant",
        lambda x, **kw: (
            calls.append(("quant_o", x.shape, kw, None))
            or (
                torch.zeros(
                    (x.shape[1], kw.get("t_pad_m") or x.shape[0], x.shape[2]),
                    dtype=torch.float8_e4m3fn,
                ),
                torch.full(
                    (x.shape[1], kw.get("t_pad_m") or x.shape[0], x.shape[2] // 32),
                    127,
                    dtype=torch.uint8,
                ),
                kw.get("t_pad_m") or x.shape[0],
            )
        ),
    )
    monkeypatch.setattr(
        wo_a_mod,
        "_wo_a_mxfp8_swapab_prequant_kernel",
        _FakeKernel("prequant"),
    )
    monkeypatch.setattr(
        wo_a_mod,
        "_wo_a_mxfp8_inline_quant_fused_wob_kernel",
        _FakeKernel("inline"),
    )

    out = deepseek_v4._apply_sm120_mxfp8_wo_a(
        o, w_fp8, w_sf, G, R, fuse_mxfp8_quant=fuse_mxfp8_quant
    )

    if T == 0:
        assert isinstance(out, torch.Tensor)
        assert out.shape == (0, G, R)
        assert calls == []
        return

    if not fuse_mxfp8_quant:
        assert isinstance(out, torch.Tensor)
        assert out.shape == (T, G, R)
        assert out.dtype == torch.bfloat16
    else:
        assert isinstance(out, Mxfp8SwizzledInput)
        assert out.data.shape == (T, G * R)
        assert out.data.dtype == torch.float8_e4m3fn
        t_pad = ((T + 127) // 128) * 128
        groups_pad = (((G * R) // 32 + 3) // 4) * 4
        assert out.scales.shape == (t_pad * groups_pad,)
        assert out.scales.dtype == torch.uint8

    if T <= 32:
        assert [c[0] for c in calls] == ["inline"]
    else:
        assert [c[0] for c in calls] == ["quant_o", "prequant"]


def test_sm120_wo_a_triton_zero_tokens_and_wob_fusion_gate(monkeypatch):
    from sglang.kernels.ops.gemm.sm120_wo_a_mxfp8 import sm120_wo_a_mxfp8_triton
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend

    # Direct kernel API with T=0 must return matching tuple when fuse_mxfp8_quant=True
    o0 = torch.empty((0, 2, 128), dtype=torch.bfloat16)
    w_fp8 = torch.zeros((256, 128), dtype=torch.float8_e4m3fn)
    w_sf = torch.full((2, 128, 4), 127, dtype=torch.uint8)
    yq0, ys0 = sm120_wo_a_mxfp8_triton(o0, w_fp8, w_sf, 2, 128, fuse_mxfp8_quant=True)
    assert yq0.shape == (0, 256) and yq0.dtype == torch.float8_e4m3fn
    assert ys0.shape == (0,) and ys0.dtype == torch.uint8

    # SM120 wo_b fusion gate must enable for BOTH FLASHINFER_CUTLASS (SM120 b12x/cutlass)
    # and FLASHINFER_CUTEDSL, and refuse batch-invariant or unsupported backends.
    def _make_fake_layer(backend, *, block_ready=True, input_is_parallel=True, bi=False):
        qm = object.__new__(Fp8LinearMethod)
        qm.mxfp8_dense_backend = backend
        qm.use_mxfp8 = False
        qm.block_fp8_as_mxfp8 = True
        wo_b = SimpleNamespace(
            quant_method=qm,
            block_fp8_mxfp8_ready=block_ready,
            input_is_parallel=input_is_parallel,
            weight=torch.zeros((16, 16), dtype=torch.float8_e4m3fn),
        )
        monkeypatch.setattr(deepseek_v4, "use_flashinfer_bi_quantizers", lambda dev: bi)
        layer = SimpleNamespace(wo_b=wo_b)
        return deepseek_v4.MQALayer.use_flashinfer_mxfp8_wo_b_sm120.func(layer)

    assert _make_fake_layer(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS) is True
    assert _make_fake_layer(Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL) is True
    assert _make_fake_layer(Mxfp8DenseGemmBackend.DEEP_GEMM) is False
    assert _make_fake_layer(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS, block_ready=False) is False
    assert _make_fake_layer(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS, input_is_parallel=False) is False
    assert _make_fake_layer(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS, bi=True) is False


@pytest.mark.parametrize(
    "is_sm120,batch_inv,expected_backend",
    [
        (True, False, "auto"),
        (True, True, "auto"),
        (False, False, "cute-dsl"),
        (False, True, "auto"),
    ],
)
def test_dspark_mxfp8_lm_head_backend_dispatch(
    monkeypatch, is_sm120, batch_inv, expected_backend
):
    recorded = {}

    def _fake_quant(x, is_sf_swizzled_layout=True, batch_invariant=False):
        assert is_sf_swizzled_layout is True
        m, k = x.shape
        recorded["quant_calls"] = recorded.get("quant_calls", 0) + 1
        return (
            torch.zeros((m, k), dtype=torch.float8_e4m3fn),
            torch.full((m * (k // 32),), 127, dtype=torch.uint8),
        )

    def _fake_mm(a, b, a_sf, b_sf, backend="auto", batch_invariant=False, out=None):
        recorded["backend"] = backend
        recorded["batch_invariant"] = batch_invariant
        recorded["a_sf_ndim"] = a_sf.ndim
        recorded["b_sf_ndim"] = b_sf.ndim
        recorded["passed_out"] = out is not None
        res = torch.zeros((a.shape[0], b.shape[1]), dtype=torch.bfloat16)
        if out is not None:
            out.copy_(res)
            return out
        return res

    fake_fi = ModuleType("flashinfer")
    fake_fi.mxfp8_quantize = _fake_quant
    fake_fi.mm_mxfp8 = _fake_mm
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setattr(
        dspark, "get_platform", lambda: SimpleNamespace(is_sm120=is_sm120)
    )
    monkeypatch.setattr(
        "sglang.srt.layers.quantization.batch_invariant_quant.use_flashinfer_bi_quantizers",
        lambda device: batch_inv,
    )

    lm_head = SimpleNamespace(weight=torch.zeros((256, 128), dtype=torch.bfloat16))
    hidden = torch.zeros((16, 128), dtype=torch.bfloat16)
    out = dspark._mxfp8_lm_head_matmul(hidden, lm_head)
    assert out.shape == (16, 256)
    assert recorded["backend"] == expected_backend
    assert recorded["batch_invariant"] is batch_inv
    assert recorded["a_sf_ndim"] == 1
    assert recorded["b_sf_ndim"] == 1
    assert recorded["quant_calls"] == 2  # 1 weight cache + 1 hidden
    assert lm_head._mxfp8_weight_cache[1].ndim == 1

    # Second call reuses cached weight (0 extra weight quant) and forwards out=
    out_buf = torch.empty((16, 256), dtype=torch.bfloat16)
    out2 = dspark._mxfp8_lm_head_matmul(hidden, lm_head, out=out_buf)
    assert out2 is out_buf
    assert recorded["passed_out"] is True
    assert recorded["quant_calls"] == 3  # only hidden quantized


def test_target_lm_head_mxfp8_opt_in_guards(monkeypatch):
    from sglang.srt.layers import logits_processor as lp

    assert envs.SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8.default is False

    class _FakeCuda:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = True

        def dim(self):
            return len(self.shape)

    hidden = _FakeCuda((60, 5120))
    weight = _FakeCuda((129280, 5120))
    lm_head = SimpleNamespace(weight=weight)

    monkeypatch.setattr(lp, "get_platform", lambda: SimpleNamespace(is_sm120=True))
    monkeypatch.setattr(lp, "_is_cuda_stream_capturing", lambda: False)

    # Default OFF -> False
    with envs.SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8.override(False):
        assert lp._sm120_target_lm_head_mxfp8_applies(hidden, lm_head, None) is False

    with envs.SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8.override(True):
        assert lp._sm120_target_lm_head_mxfp8_applies(hidden, lm_head, None) is True
        # Float32 next_token_logits_buffer is allowed (caller ignores `out` and
        # returns BF16 logits, matching the standard BF16 matmul branch).
        assert (
            lp._sm120_target_lm_head_mxfp8_applies(
                hidden, lm_head, _FakeCuda((60, 129280), dtype=torch.float32)
            )
            is True
        )
        # Non-bf16 hidden_states -> False
        assert (
            lp._sm120_target_lm_head_mxfp8_applies(
                _FakeCuda((60, 5120), dtype=torch.float16), lm_head, None
            )
            is False
        )
        # Unaligned N -> False
        assert (
            lp._sm120_target_lm_head_mxfp8_applies(
                hidden, SimpleNamespace(weight=_FakeCuda((129200, 5120))), None
            )
            is False
        )
        # During CUDA graph capture without warm cache -> MUST refuse
        monkeypatch.setattr(lp, "_is_cuda_stream_capturing", lambda: True)
        assert lp._sm120_target_lm_head_mxfp8_applies(hidden, lm_head, None) is False
        # With warm 1D cache -> allowed during capture!
        lm_head._mxfp8_weight_cache = (
            _FakeCuda((129280, 5120), dtype=torch.float8_e4m3fn),
            torch.zeros((10,), dtype=torch.uint8),
        )
        assert lp._sm120_target_lm_head_mxfp8_applies(hidden, lm_head, None) is True


@pytest.mark.parametrize(
    "sm_major,rows_per_req,expect_grouped",
    [
        (12, 6, True),
        (9, 6, True),
        (12, 1, False),
        (8, 6, False),
        (10, 6, False),
    ],
)
def test_fp4_indexer_sm120_grouped_verify_gate(
    monkeypatch, sm_major, rows_per_req, expect_grouped
):
    from sglang.kernels.ops.attention.dsv4 import fp4_indexer

    calls = []

    class _FakeArch:
        num_sms = 188

        def is_sm(self, major):
            return major == sm_major

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append(("grouped", grid, kwargs))
            return _launch

    monkeypatch.setattr(fp4_indexer, "current_arch", lambda: _FakeArch())
    monkeypatch.setattr(fp4_indexer, "_fp4_index_logits_paged_grouped_kernel", _FakeKernel())
    monkeypatch.setattr(
        fp4_indexer,
        "_launch_fp4_index_logits_paged_balanced",
        lambda *args, **kwargs: calls.append(("balanced", args)),
    )

    batch = 12
    q = torch.zeros((batch, 32, fp4_indexer.INDEX_HEAD_DIM), dtype=torch.bfloat16)
    w = torch.zeros((batch, 32), dtype=torch.bfloat16)
    req = torch.zeros((batch,), dtype=torch.int32)
    req_table = torch.zeros((4, 256), dtype=torch.int32)
    lens = torch.full((batch,), 128, dtype=torch.int32)
    table = torch.zeros((16, 68 * 16), dtype=torch.uint8)

    fp4_indexer.fp4_index_logits_paged(
        q,
        w,
        req,
        req_table,
        lens,
        table,
        page_size=16,
        max_len=128,
        ratio=1,
        candidate_mask=None,
        rows_per_request=rows_per_req,
    )
    assert len(calls) == 1
    assert (calls[0][0] == "grouped") is expect_grouped
