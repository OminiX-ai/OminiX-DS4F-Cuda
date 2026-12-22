// PyTorch binding for the SM120 small-M block-FP8 GEMV family.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdlib>
#include <mutex>
#include <unordered_map>

#include "sm120_fp8_block_gemv.h"

namespace {

int env_int(const char* name, int dflt) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : dflt;
}

// Heuristic knobs, overridable at run time for sweeps.
sm120gemv::Tune tune_from_env() {
  sm120gemv::Tune t;
  t.target_blocks_per_sm = env_int("SM120GEMV_TARGET_BPS", t.target_blocks_per_sm);
  t.min_k_per_warp = env_int("SM120GEMV_MINK", t.min_k_per_warp);
  t.max_gridk = env_int("SM120GEMV_MAXGK", t.max_gridk);
  return t;
}

int num_sms_of(const torch::Tensor& t) {
  return at::cuda::getDeviceProperties(t.get_device())->multiProcessorCount;
}

// Persistent split-K state per device: fp32 partials (grown on demand, never
// zeroed) and arrival counters (zeroed once; kernels reset them). Launches that
// share a device must be stream-ordered (one stream / CUDA graph), which is how
// decode runs; warm up before CUDA-graph capture so no allocation happens inside.
struct SplitState {
  torch::Tensor ws;
  torch::Tensor counters;
};
constexpr int64_t kCounters = 1 << 16;

SplitState& split_state(const torch::Tensor& like, size_t ws_floats, int64_t counters_needed) {
  static std::mutex mu;
  static std::unordered_map<int, SplitState> states;
  std::lock_guard<std::mutex> lock(mu);
  SplitState& st = states[like.get_device()];
  if (!st.counters.defined()) {
    st.counters = torch::zeros({kCounters}, like.options().dtype(torch::kInt32));
  }
  TORCH_CHECK(counters_needed <= kCounters, "too many split-K tiles");
  if (!st.ws.defined() || (size_t)st.ws.numel() < ws_floats) {
    st.ws = torch::empty({(int64_t)ws_floats}, like.options().dtype(torch::kFloat32));
  }
  return st;
}

// path: 0 auto, 1 bf16 (W8A16), 2 f8 (W8A8 with per-32 activation quantization)
bool use_f8(int64_t path, int M) {
  if (path == 1) return false;
  if (path == 2) return true;
  return M >= env_int("SM120GEMV_F8_MIN_M", 1 << 30);  // auto: bf16 unless enabled by measurement
}

// pdl: -1 auto, 0 off, 1 on. Auto = on unless the op exceeds SM120GEMV_PDL_MAX_MB (12-12 RTX PRO 6000:
// with the tuned configs PDL helps every chain, TP8 and DP).
bool use_pdl(int64_t pdl, size_t weight_bytes) {
  if (pdl >= 0) return pdl != 0;
  return weight_bytes <= (size_t)env_int("SM120GEMV_PDL_MAX_MB", 1 << 20) << 20;
}

sm120gemv::Config make_config(int M, int n_out, int K, bool act, int num_sms, int groups, bool f8, bool exact,
                              int64_t kw, int64_t gridk, int64_t rt, int64_t lb) {
  const sm120gemv::Tune tn = tune_from_env();
  sm120gemv::Config c = sm120gemv::choose_config(M, n_out, K, act, num_sms, groups, f8, !exact, tn);
  if (rt > 0) {
    TORCH_CHECK(rt == 2 || (rt == 1 && !act && (f8 || !exact)) || (rt == 4 && c.mt <= 2 && !f8 && !exact),
                "rt must be 2, 1 (no SwiGLU, not exact) or 4 (bf16 folded, M <= 16)");
    c.rt = (int)rt;
  }
  if (rt == 4) c.lb = 8;
  if (lb > 0) {
    TORCH_CHECK(lb == 8 || ((lb == 16 || lb == 32) && c.fold), "lb must be 8, or 16/32 with folded scales (exact=False)");
    TORCH_CHECK(K % (4 * lb) == 0, "K must be a multiple of 4*lb");
    TORCH_CHECK(lb <= 8 || (lb == 16 ? c.mt <= 4 : c.mt <= 2), "lb 16 needs M <= 32, lb 32 needs M <= 16");
    TORCH_CHECK(lb == 8 || c.rt != 4, "rt 4 needs lb 8");
    c.lb = (int)lb;
  }
  if (kw > 0) {
    TORCH_CHECK(kw == 1 || kw == 2 || kw == 4 || kw == 8, "kw must be 1, 2, 4 or 8");
    c.kw = (int)kw;
  }
  sm120gemv::refresh_gridn(c, n_out);
  sm120gemv::refresh_split(c, K, groups, num_sms, tn, true);
  if (gridk > 0) c.gridk = (int)gridk;
  return c;
}

void check_inputs(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& s) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && s.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bf16");
  TORCH_CHECK(w.element_size() == 1, "w must be float8_e4m3fn or uint8");
  TORCH_CHECK(s.scalar_type() == torch::kFloat32, "s must be fp32");
  TORCH_CHECK(x.stride(-1) == 1 && w.is_contiguous() && s.is_contiguous(), "bad layout");
}

// Activation quantization for the f8 path: x [M, Ktot] -> (xq [M, Ktot] e4m3 bytes, sx [Ktot/32, M] fp32).
std::vector<torch::Tensor> quant_act(torch::Tensor x, bool pdl) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.stride(-1) == 1, "x bf16 [M,K]");
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = (int)x.size(0), Kt = (int)x.size(1);
  TORCH_CHECK(Kt % 32 == 0 && x.stride(0) % 8 == 0, "K % 32 == 0 and 16-byte aligned rows");
  auto xq = torch::empty({M, Kt}, x.options().dtype(torch::kUInt8));
  auto sx = torch::empty({Kt / 32, M}, x.options().dtype(torch::kFloat32));
  cudaError_t e = sm120gemv::launch_quant(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), M, Kt,
                                          xq.data_ptr<uint8_t>(), Kt, sx.data_ptr<float>(), pdl,
                                          at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "quant launch failed: ", cudaGetErrorString(e));
  return {xq, sx};
}

// Shared launcher for linear (groups = 1) and grouped bmm.
void run(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& s, torch::Tensor& out, int M, int N,
         int K, int groups, int n_out, bool is_act, double swiglu_limit, int64_t pdl, int64_t kw, int64_t gridk,
         int64_t rt, int64_t lb, bool exact, int64_t path, const c10::optional<torch::Tensor>& xq_in,
         const c10::optional<torch::Tensor>& sx_in) {
  const bool f8 = use_f8(path, M) || (xq_in.has_value() && path != 1);
  const size_t wbytes = (size_t)groups * N * K;
  const bool pdl_on = use_pdl(pdl, wbytes);
  sm120gemv::Config c = make_config(M, n_out, K, is_act, num_sms_of(x), groups, f8, exact, kw, gridk, rt, lb);
  auto st = at::cuda::getCurrentCUDAStream();

  sm120gemv::Params p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ldx = x.stride(0);
  p.x_gstride = groups > 1 ? K : 0;
  p.w = reinterpret_cast<const uint8_t*>(w.data_ptr());
  p.w_gstride = (long long)N * K;
  p.s = s.data_ptr<float>();
  p.s_gstride = groups > 1 ? (long long)s.size(-2) * s.size(-1) : 0;
  p.s_ld = K / 32;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ldo = out.stride(0);
  p.o_gstride = groups > 1 ? n_out : 0;
  p.M = M;
  p.N = N;
  p.K = K;
  p.n_out = n_out;
  p.act_inter = is_act ? n_out : 0;
  p.swiglu_limit = (float)swiglu_limit;

  torch::Tensor xq, sx;
  if (f8) {
    if (xq_in.has_value()) {
      TORCH_CHECK(sx_in.has_value(), "xq needs sx");
      xq = *xq_in;
      sx = *sx_in;
      TORCH_CHECK(xq.size(0) == M && xq.size(1) == (int64_t)groups * K && xq.is_contiguous(), "xq shape");
      TORCH_CHECK(sx.size(0) == (int64_t)groups * K / 32 && sx.size(1) == M && sx.is_contiguous(), "sx shape");
    } else {
      auto q = quant_act(x, pdl_on);
      xq = q[0];
      sx = q[1];
    }
    p.xq = xq.data_ptr<uint8_t>();
    p.ldxq = xq.stride(0);
    p.xq_gstride = groups > 1 ? K : 0;
    p.sx = sx.data_ptr<float>();
    p.sx_gstride = groups > 1 ? (long long)(K / 32) * M : 0;
  }
  if (c.gridk > 1) {
    SplitState& ss = split_state(x, sm120gemv::workspace_floats(c, groups, M, N), (int64_t)groups * c.gridn);
    p.ws = ss.ws.data_ptr<float>();
    p.counters = reinterpret_cast<unsigned int*>(ss.counters.data_ptr<int>());
  }
  cudaError_t e = sm120gemv::launch(p, c, groups, pdl_on, st);
  TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}

// out[M, n_out] = x @ dequant(w)^T ; act: 0 none, 1 SwiGLU (w = [gate; up], n_out = N/2)
torch::Tensor fp8_block_linear(torch::Tensor x, torch::Tensor w, torch::Tensor s, int64_t act, double swiglu_limit,
                               int64_t pdl, int64_t kw, int64_t gridk, int64_t rt, int64_t lb, bool exact,
                               int64_t path, c10::optional<torch::Tensor> xq, c10::optional<torch::Tensor> sx) {
  check_inputs(x, w, s);
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && s.dim() == 2, "x [M,K], w [N,K], s [N/32,K/32]");
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
  TORCH_CHECK(w.size(1) == K, "K mismatch");
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64]");
  TORCH_CHECK(K % 32 == 0 && N % 16 == 0, "need K % 32 == 0 and N % 16 == 0");
  TORCH_CHECK(x.stride(0) % 8 == 0, "x rows must be 16-byte aligned");
  TORCH_CHECK(s.size(0) == (N + 31) / 32 && s.size(1) == K / 32, "scale shape");
  const bool is_act = act != 0;
  TORCH_CHECK(!is_act || N % 32 == 0, "SwiGLU needs N % 32 == 0");
  const int n_out = is_act ? N / 2 : N;
  auto out = torch::empty({M, n_out}, x.options());
  run(x, w, s, out, M, N, K, 1, n_out, is_act, swiglu_limit, pdl, kw, gridk, rt, lb, exact, path, xq, sx);
  return out;
}

// Grouped (bmk,bnk->bmn) for DeepSeek-V4.1 wo_a:
//   x [M, G*K] (group g uses columns [g*K, (g+1)*K)), w [G, N, K], s [G, N/32, K/32] -> out [M, G*N]
torch::Tensor fp8_block_bmm(torch::Tensor x, torch::Tensor w, torch::Tensor s, int64_t pdl, int64_t kw,
                            int64_t gridk, int64_t rt, int64_t lb, bool exact, int64_t path,
                            c10::optional<torch::Tensor> xq, c10::optional<torch::Tensor> sx) {
  check_inputs(x, w, s);
  TORCH_CHECK(x.dim() == 2 && w.dim() == 3 && s.dim() == 3, "x [M,G*K], w [G,N,K], s [G,N/32,K/32]");
  const c10::cuda::CUDAGuard guard(x.device());
  const int G = (int)w.size(0), N = (int)w.size(1), K = (int)w.size(2), M = (int)x.size(0);
  TORCH_CHECK(x.size(1) == (int64_t)G * K, "x columns must be G*K");
  TORCH_CHECK(M >= 1 && M <= 64 && K % 32 == 0 && N % 16 == 0, "shape constraints");
  TORCH_CHECK(x.stride(0) % 8 == 0 && K % 8 == 0, "alignment");
  auto out = torch::empty({M, (int64_t)G * N}, x.options());
  run(x, w, s, out, M, N, K, G, N, false, 0.0, pdl, kw, gridk, rt, lb, exact, path, xq, sx);
  return out;
}

std::vector<int64_t> get_config(int64_t M, int64_t n_out, int64_t K, bool act, int64_t num_sms, int64_t groups,
                                int64_t path, bool exact) {
  const bool f8 = use_f8(path, (int)M);
  auto c = sm120gemv::choose_config((int)M, (int)n_out, (int)K, act, (int)num_sms, (int)groups, f8, !exact,
                                    tune_from_env());
  return {c.mt, c.rt, c.kw, c.gridk, c.gridn, (int64_t)sm120gemv::smem_bytes(c), (int64_t)f8, c.lb, (int64_t)c.fold};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp8_block_linear", &fp8_block_linear, "SM120 small-M block-FP8 linear", py::arg("x"), py::arg("w"),
        py::arg("s"), py::arg("act") = 0, py::arg("swiglu_limit") = 0.0, py::arg("pdl") = -1, py::arg("kw") = -1,
        py::arg("gridk") = -1, py::arg("rt") = -1, py::arg("lb") = -1, py::arg("exact") = false,
        py::arg("path") = 0, py::arg("xq") = py::none(),
        py::arg("sx") = py::none());
  m.def("fp8_block_bmm", &fp8_block_bmm, "SM120 small-M grouped block-FP8 bmm", py::arg("x"), py::arg("w"),
        py::arg("s"), py::arg("pdl") = -1, py::arg("kw") = -1, py::arg("gridk") = -1, py::arg("rt") = -1,
        py::arg("lb") = -1, py::arg("exact") = false, py::arg("path") = 0, py::arg("xq") = py::none(), py::arg("sx") = py::none());
  m.def("quant_act", &quant_act, "bf16 [M,K] -> (e4m3 bytes [M,K], fp32 scales [K/32, M])", py::arg("x"),
        py::arg("pdl") = false);
  m.def("get_config", &get_config, "heuristic config: [mt, rt, kw, gridk, gridn, smem, f8, lb, fold]",
        py::arg("M"), py::arg("n_out"), py::arg("K"), py::arg("act"), py::arg("num_sms"), py::arg("groups") = 1,
        py::arg("path") = 0, py::arg("exact") = false);
}
