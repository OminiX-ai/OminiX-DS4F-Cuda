// PyTorch binding for the SM120 small-M block-FP8 GEMV family.
// Hardened for CUDA Graph capture safety and concurrent multi-stream isolation:
//   - SplitState is backed by a fixed per-device pool of kMaxSlots (8) slots.
//     When slot < 0 (the default), run() resolves a unique slot per concurrent
//     cudaStream_t automatically: eager streams map persistently per stream,
//     while capture-time streams map per active CUDA Graph capture_id so
//     concurrent streams within one graph (e.g. main + alt_streams[0..2] +
//     shared_expert_stream) get distinct slots without exhausting the pool
//     across sequential graph captures.
//   - preallocate_split_state(dev, ws_floats, slot=-1) allocates static
//     workspace + zeroed counters outside CUDA Graph capture (0 B capture-pool
//     allocation) and synchronizes the stream once after initial counter zeroing
//     so other streams never observe unzeroed counters.
//   - Any superseded ws tensor is retained in retired_ws (never freed while an
//     earlier CUDA Graph may hold its raw p.ws pointer).
//   - Inside stream capture, run() never allocates into the capture pool; if
//     a slot is unavailable/undersized it safely falls back to gridk=1.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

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

// Persistent split-K state per (device, slot): fp32 partials (preallocated
// outside CUDA graph capture, never zeroed), arrival counters (zeroed once and
// stream-synchronized before cross-stream use; kernels reset them via atomicExch
// on the last arriving block), and retired_ws to prevent CUDA Graph UAF if ws
// ever grows outside capture.
struct SplitState {
  torch::Tensor ws;
  torch::Tensor counters;
  std::vector<torch::Tensor> retired_ws;
};

struct SplitPtrs {
  float* ws = nullptr;
  unsigned int* counters = nullptr;
  int64_t slot = -1;
};

struct DeviceStreamSlots {
  std::unordered_map<uintptr_t, int64_t> eager_stream_to_slot;
  unsigned long long active_capture_id = 0ULL;
  std::unordered_map<uintptr_t, int64_t> capture_stream_to_slot;
};

constexpr int64_t kCounters = 1 << 16;
// Default static preallocation per slot: 1M floats = 4.0 MiB (covers gridk<=16, M<=8, N<=8192).
constexpr int64_t kDefaultWsFloats = 1 << 20;
constexpr int64_t kMaxSlots = 8;

std::mutex g_split_mu;
std::unordered_map<int64_t, SplitState> g_split_states;
std::unordered_map<int, DeviceStreamSlots> g_device_stream_slots;

inline int64_t split_key(int device_index, int64_t slot) {
  TORCH_CHECK(slot >= 0 && slot < kMaxSlots, "slot must be in [0, ", kMaxSlots - 1, "], got ", slot);
  return ((int64_t)device_index << 8) | slot;
}

bool get_stream_capture_info(cudaStream_t st, unsigned long long* capture_id_out) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0ULL;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
  const cudaError_t err =
      cudaStreamGetCaptureInfo(st, &status, &cid, nullptr, nullptr, nullptr, nullptr);
#else
  const cudaError_t err = cudaStreamGetCaptureInfo(st, &status, &cid);
#endif
  const bool capturing = (err != cudaSuccess) || (status != cudaStreamCaptureStatusNone);
  if (capture_id_out != nullptr) {
    *capture_id_out = (err == cudaSuccess && status != cudaStreamCaptureStatusNone) ? cid : 0ULL;
  }
  return capturing;
}

int64_t resolve_slot_locked(int device_index, cudaStream_t st, int64_t req_slot,
                            bool is_capturing, unsigned long long capture_id) {
  if (req_slot >= 0) {
    TORCH_CHECK(req_slot < kMaxSlots, "slot must be in [0, ", kMaxSlots - 1, "], got ", req_slot);
    return req_slot;
  }
  DeviceStreamSlots& routing = g_device_stream_slots[device_index];
  const uintptr_t st_key = reinterpret_cast<uintptr_t>(st);
  if (is_capturing) {
    if (capture_id == 0ULL) {
      return -1;
    }
    if (routing.active_capture_id != capture_id) {
      routing.active_capture_id = capture_id;
      routing.capture_stream_to_slot.clear();
    }
    auto it = routing.capture_stream_to_slot.find(st_key);
    if (it != routing.capture_stream_to_slot.end()) {
      return it->second;
    }
    const int64_t next = (int64_t)routing.capture_stream_to_slot.size();
    if (next >= kMaxSlots) {
      return -1;
    }
    routing.capture_stream_to_slot.emplace(st_key, next);
    return next;
  }
  auto it = routing.eager_stream_to_slot.find(st_key);
  if (it != routing.eager_stream_to_slot.end()) {
    return it->second;
  }
  const int64_t next = (int64_t)routing.eager_stream_to_slot.size();
  if (next >= kMaxSlots) {
    return -1;
  }
  routing.eager_stream_to_slot.emplace(st_key, next);
  return next;
}

void preallocate_split_state(int64_t device_index, int64_t ws_floats, int64_t slot) {
  const c10::cuda::CUDAGuard guard((c10::DeviceIndex)device_index);
  cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(!get_stream_capture_info(st, nullptr),
              "preallocate_split_state must be called outside CUDA graph capture");
  TORCH_CHECK(slot < 0 || slot < kMaxSlots,
              "slot must be < 0 (all slots) or in [0, ", kMaxSlots - 1, "], got ", slot);
  const int64_t target_ws = std::max<int64_t>(ws_floats, kDefaultWsFloats);
  auto opts_base = torch::TensorOptions().device(torch::kCUDA, (c10::DeviceIndex)device_index);
  const int64_t slot_lo = (slot < 0) ? 0 : slot;
  const int64_t slot_hi = (slot < 0) ? kMaxSlots : (slot + 1);

  std::lock_guard<std::mutex> lock(g_split_mu);
  bool zeroed_any_counters = false;
  for (int64_t s = slot_lo; s < slot_hi; ++s) {
    SplitState& state = g_split_states[split_key((int)device_index, s)];
    if (!state.counters.defined()) {
      state.counters = torch::zeros({kCounters}, opts_base.dtype(torch::kInt32));
      zeroed_any_counters = true;
    }
    if (!state.ws.defined() || state.ws.numel() < target_ws) {
      if (state.ws.defined()) {
        state.retired_ws.push_back(std::move(state.ws));
      }
      state.ws = torch::empty({target_ws}, opts_base.dtype(torch::kFloat32));
    }
  }
  if (zeroed_any_counters) {
    // Ensure initial counter zero-fill is globally visible before any other stream uses these slots.
    const cudaError_t err = cudaStreamSynchronize(st);
    TORCH_CHECK(err == cudaSuccess,
                "cudaStreamSynchronize after counter init failed: ", cudaGetErrorString(err));
  }
}

std::vector<int64_t> split_state_info(int64_t device_index, int64_t slot) {
  std::lock_guard<std::mutex> lock(g_split_mu);
  const auto it = g_split_states.find(split_key((int)device_index, slot));
  if (it == g_split_states.end()) {
    return {0, 0, 0};
  }
  const int64_t ws_n = it->second.ws.defined() ? it->second.ws.numel() : 0;
  const int64_t cnt_n = it->second.counters.defined() ? it->second.counters.numel() : 0;
  const int64_t retired_n = (int64_t)it->second.retired_ws.size();
  return {ws_n, cnt_n, retired_n};
}

int64_t current_stream_slot(int64_t device_index) {
  const c10::cuda::CUDAGuard guard((c10::DeviceIndex)device_index);
  cudaStream_t st = at::cuda::getCurrentCUDAStream((c10::DeviceIndex)device_index).stream();
  unsigned long long capture_id = 0ULL;
  const bool is_capturing = get_stream_capture_info(st, &capture_id);
  std::lock_guard<std::mutex> lock(g_split_mu);
  const auto dev_it = g_device_stream_slots.find((int)device_index);
  if (dev_it == g_device_stream_slots.end()) {
    return -1;
  }
  const uintptr_t st_key = reinterpret_cast<uintptr_t>(st);
  const DeviceStreamSlots& routing = dev_it->second;
  if (is_capturing) {
    if (capture_id == 0ULL || routing.active_capture_id != capture_id) {
      return -1;
    }
    const auto it = routing.capture_stream_to_slot.find(st_key);
    return it == routing.capture_stream_to_slot.end() ? -1 : it->second;
  }
  const auto it = routing.eager_stream_to_slot.find(st_key);
  return it == routing.eager_stream_to_slot.end() ? -1 : it->second;
}

int64_t max_split_slots() {
  return kMaxSlots;
}

SplitPtrs try_get_split_ptrs(const torch::Tensor& like, size_t ws_floats, int64_t counters_needed,
                             int64_t req_slot, cudaStream_t st, bool is_capturing,
                             unsigned long long capture_id) {
  TORCH_CHECK(counters_needed <= kCounters, "too many split-K tiles");
  const int dev = like.get_device();
  std::lock_guard<std::mutex> lock(g_split_mu);
  const int64_t slot = resolve_slot_locked(dev, st, req_slot, is_capturing, capture_id);
  if (slot < 0) {
    return {};
  }
  SplitState& state = g_split_states[split_key(dev, slot)];
  if (is_capturing) {
    if (!state.counters.defined() || !state.ws.defined() || (size_t)state.ws.numel() < ws_floats) {
      return {};
    }
    return {state.ws.data_ptr<float>(),
            reinterpret_cast<unsigned int*>(state.counters.data_ptr<int>()), slot};
  }
  bool zeroed_counters = false;
  if (!state.counters.defined()) {
    state.counters = torch::zeros({kCounters}, like.options().dtype(torch::kInt32));
    zeroed_counters = true;
  }
  if (!state.ws.defined() || (size_t)state.ws.numel() < ws_floats) {
    if (state.ws.defined()) {
      state.retired_ws.push_back(std::move(state.ws));
    }
    const int64_t target_ws = std::max<int64_t>((int64_t)ws_floats, kDefaultWsFloats);
    state.ws = torch::empty({target_ws}, like.options().dtype(torch::kFloat32));
  }
  if (zeroed_counters) {
    const cudaError_t err = cudaStreamSynchronize(st);
    TORCH_CHECK(err == cudaSuccess,
                "cudaStreamSynchronize after counter init failed: ", cudaGetErrorString(err));
  }
  return {state.ws.data_ptr<float>(),
          reinterpret_cast<unsigned int*>(state.counters.data_ptr<int>()), slot};
}

// path: 0 auto, 1 bf16 (W8A16), 2 f8 (W8A8 with per-32 activation quantization)
bool use_f8(int64_t path, int M) {
  if (path == 1) return false;
  if (path == 2) return true;
  return M >= env_int("SM120GEMV_F8_MIN_M", 1 << 30);  // auto: bf16 unless enabled by measurement
}

// pdl: -1 auto, 0 off, 1 on.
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
    TORCH_CHECK(lb == 8 || ((lb == 16 || lb == 32) && c.fold),
                "lb must be 8, or 16/32 with folded scales (exact=False)");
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
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0,
              "x data_ptr must be 16-byte aligned");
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
         const c10::optional<torch::Tensor>& sx_in, int64_t slot) {
  const bool f8 = use_f8(path, M) || (xq_in.has_value() && path != 1);
  const size_t wbytes = (size_t)groups * N * K;
  const bool pdl_on = use_pdl(pdl, wbytes);
  sm120gemv::Config c = make_config(M, n_out, K, is_act, num_sms_of(x), groups, f8, exact, kw, gridk, rt, lb);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0,
              "x data_ptr must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) & (size_t)(c.lb - 1)) == 0,
              "w data_ptr must be ", c.lb, "-byte aligned");
  cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
  unsigned long long capture_id = 0ULL;
  const bool is_capturing = get_stream_capture_info(st, &capture_id);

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
      TORCH_CHECK((reinterpret_cast<uintptr_t>(xq.data_ptr()) & 7) == 0, "xq data_ptr must be 8-byte aligned");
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
    SplitPtrs ss = try_get_split_ptrs(
        x, sm120gemv::workspace_floats(c, groups, M, N), (int64_t)groups * c.gridn, slot, st,
        is_capturing, capture_id);
    if (ss.ws == nullptr || ss.counters == nullptr) {
      // Never allocate persistent global workspace inside a CUDA Graph capture pool,
      // and never share a slot across concurrent streams when the fixed pool is full.
      c.gridk = 1;
    } else {
      p.ws = ss.ws;
      p.counters = ss.counters;
    }
  }
  cudaError_t e = sm120gemv::launch(p, c, groups, pdl_on, st);
  TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}

// out[M, n_out] = x @ dequant(w)^T ; act: 0 none, 1 SwiGLU (w = [gate; up], n_out = N/2)
torch::Tensor fp8_block_linear(torch::Tensor x, torch::Tensor w, torch::Tensor s, int64_t act, double swiglu_limit,
                               int64_t pdl, int64_t kw, int64_t gridk, int64_t rt, int64_t lb, bool exact,
                               int64_t path, c10::optional<torch::Tensor> xq, c10::optional<torch::Tensor> sx,
                               int64_t slot) {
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
  run(x, w, s, out, M, N, K, 1, n_out, is_act, swiglu_limit, pdl, kw, gridk, rt, lb, exact, path, xq, sx, slot);
  return out;
}

// Grouped (bmk,bnk->bmn) for DeepSeek-V4.1 wo_a:
//   x [M, G*K] (group g uses columns [g*K, (g+1)*K)), w [G, N, K], s [G, N/32, K/32] -> out [M, G*N]
torch::Tensor fp8_block_bmm(torch::Tensor x, torch::Tensor w, torch::Tensor s, int64_t pdl, int64_t kw,
                            int64_t gridk, int64_t rt, int64_t lb, bool exact, int64_t path,
                            c10::optional<torch::Tensor> xq, c10::optional<torch::Tensor> sx, int64_t slot) {
  check_inputs(x, w, s);
  TORCH_CHECK(x.dim() == 2 && w.dim() == 3 && s.dim() == 3, "x [M,G*K], w [G,N,K], s [G,N/32,K/32]");
  const c10::cuda::CUDAGuard guard(x.device());
  const int G = (int)w.size(0), N = (int)w.size(1), K = (int)w.size(2), M = (int)x.size(0);
  TORCH_CHECK(x.size(1) == (int64_t)G * K, "x columns must be G*K");
  TORCH_CHECK(M >= 1 && M <= 64 && K % 32 == 0 && N % 16 == 0, "shape constraints");
  TORCH_CHECK(x.stride(0) % 8 == 0 && K % 8 == 0, "alignment");
  auto out = torch::empty({M, (int64_t)G * N}, x.options());
  run(x, w, s, out, M, N, K, G, N, false, 0.0, pdl, kw, gridk, rt, lb, exact, path, xq, sx, slot);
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
        py::arg("path") = 0, py::arg("xq") = py::none(), py::arg("sx") = py::none(), py::arg("slot") = -1);
  m.def("fp8_block_bmm", &fp8_block_bmm, "SM120 small-M grouped block-FP8 bmm", py::arg("x"), py::arg("w"),
        py::arg("s"), py::arg("pdl") = -1, py::arg("kw") = -1, py::arg("gridk") = -1, py::arg("rt") = -1,
        py::arg("lb") = -1, py::arg("exact") = false, py::arg("path") = 0, py::arg("xq") = py::none(),
        py::arg("sx") = py::none(), py::arg("slot") = -1);
  m.def("quant_act", &quant_act, "bf16 [M,K] -> (e4m3 bytes [M,K], fp32 scales [K/32, M])", py::arg("x"),
        py::arg("pdl") = false);
  m.def("get_config", &get_config, "heuristic config: [mt, rt, kw, gridk, gridn, smem, f8, lb, fold]",
        py::arg("M"), py::arg("n_out"), py::arg("K"), py::arg("act"), py::arg("num_sms"), py::arg("groups") = 1,
        py::arg("path") = 0, py::arg("exact") = false);
  m.def("preallocate_split_state", &preallocate_split_state,
        "Preallocate static split-K workspace & counters outside CUDA graph capture (slot < 0 allocates all slots)",
        py::arg("device_index"), py::arg("ws_floats") = kDefaultWsFloats, py::arg("slot") = -1);
  m.def("split_state_info", &split_state_info,
        "Return [ws_numel, counters_numel, retired_ws_count] for (device_index, slot)",
        py::arg("device_index"), py::arg("slot") = 0);
  m.def("current_stream_slot", &current_stream_slot,
        "Return the split-K slot currently assigned to the current CUDA stream on device_index (-1 if unassigned)",
        py::arg("device_index"));
  m.def("max_split_slots", &max_split_slots,
        "Return the fixed number of per-device split-K pool slots");
}
