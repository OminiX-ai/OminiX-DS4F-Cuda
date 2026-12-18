"""Populate per-version FlashInfer caches without loading GPU weights."""
from concurrent.futures import ThreadPoolExecutor
from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module
from flashinfer.jit.mla import gen_sparse_mla_sm120_module
from flashinfer.jit.fp4_quantization import gen_fp4_quantization_sm120f_module
from flashinfer.jit.fp8_quantization import gen_mxfp8_quantization_sm100_module
from flashinfer.jit.gemm.core import gen_gemm_sm120_module_cutlass_mxfp8


def build(spec):
    print('Building',spec.jit_library_path,flush=True)
    spec.build(need_lock=True)
    if not spec.jit_library_path.is_file():
        raise RuntimeError('no library')
    print('Ready',spec.jit_library_path,flush=True)


if __name__=='__main__':
    specs=[make() for make in (gen_cutlass_fused_moe_sm120_module, gen_sparse_mla_sm120_module,
                   gen_fp4_quantization_sm120f_module,gen_mxfp8_quantization_sm100_module,
                   gen_gemm_sm120_module_cutlass_mxfp8)]
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(build,specs))
