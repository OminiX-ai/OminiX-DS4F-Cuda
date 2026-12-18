#!/usr/bin/env bash
# Source inside a throwaway service shell. The default tree is <workspace>/<repo>.
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
P=$ROOT/.phase1
TLS_DIR=$P/tls
case "$ROOT" in
    /workspace/submission/larry_cx|/scratch/submission/larry_cx) TLS_DIR=${ROOT%/submission/larry_cx}/.submission-private/tls ;;
esac
M=$ROOT/OminiX-ds4f-Cuda
engine=$1
runtime=$engine
export SGLANG_BASE_ROOT="$ROOT/OminiX-ds4f-SGLang-base/upstream/main"
if [[ ${OMX_MAIN_BATCH:-} != "" && $engine == base ]]; then
    [[ $OMX_MAIN_BATCH == 99420f1a ]] || return 2
    export SGLANG_BASE_ROOT="$P/upstream/$OMX_MAIN_BATCH"
    [[ $(git -C "$SGLANG_BASE_ROOT" rev-parse HEAD) == 99420f1ad6be9c46c4b953b60d09c37ba66c63a8 ]] || return 2
    dirty=$(git -C "$SGLANG_BASE_ROOT" status --porcelain --untracked-files=all) || return 2
    [[ -z $dirty ]] || return 2
fi
case "$engine" in
    base) tree=$SGLANG_BASE_ROOT ;;
    opt) tree=$M/sglang-opt ;;
    cross) tree=$M/sglang-opt; runtime=base ;;
    *) echo "Unknown phase 1 engine" >&2; return 2 ;;
esac
venv="$P/${runtime}env"
export SGLANG_PYTHON=$venv/bin/python
export DEEPSEEK_MODEL_PATH=$P/DeepSeek-V4.1-Flash-1214
if [[ ${OMX_ARENA:-0} == 1 ]]; then
    export CUDA_HOME=/usr/local/cuda
    export PATH=$venv/bin:$CUDA_HOME/bin:$PATH
    export XDG_CACHE_HOME=$P/cache
    export PYTHONPATH=$tree/python PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
    export TORCH_CUDA_ARCH_LIST=12.0 CUDA_DEVICE_ORDER=PCI_BUS_ID FLASHINFER_CUDA_ARCH_LIST=12.0f
    export SGLANG_CACHE_DIR=$P/cache/shared TRITON_CACHE_DIR=$P/cache/shared/triton
    export TORCH_EXTENSIONS_DIR=$P/cache/shared/extensions FLASHINFER_WORKSPACE_BASE=$P/cache/shared/flashinfer
    export PYTHONUNBUFFERED=1 MAX_JOBS=8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    unset DEEPSEEK_PROJECT_ROOT
    return 0
fi
export CUDA_HOME=$venv/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$venv/bin:$P/tools/cargo/bin:/usr/local/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$venv/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export CARGO_HOME=$P/tools/cargo RUSTUP_HOME=$P/tools/rust
export PYTHONPATH=$tree/python PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
if [[ "$engine" == cross ]]; then
    export PYTHONPATH="$PYTHONPATH:$P/run/crossdeps"
fi
export TORCH_CUDA_ARCH_LIST=12.0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export MAX_JOBS=6 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export SGLANG_CACHE_DIR=$P/cache/$engine
export TRITON_CACHE_DIR=$P/cache/$engine/triton
export TORCH_EXTENSIONS_DIR=$P/cache/$engine/extensions
export FLASHINFER_WORKSPACE_BASE=$P/cache/$engine/flashinfer
export PYTHONUNBUFFERED=1
unset DEEPSEEK_PROJECT_ROOT

