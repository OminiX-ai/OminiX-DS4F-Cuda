#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh" "$1"
shift
cd "$M"
exec 9>"$P/run/gpu.lock"
flock -n 9 || { echo 'Another managed engine owns the GPUs'; exit 11; }
until [[ -f "$DEEPSEEK_MODEL_PATH/.verified" && -f "$P/run/${runtime}env.ready" ]]; do
    sleep 5
done
test "$(cat "$DEEPSEEK_MODEL_PATH/.verified")" = 1589ebaad349c28fa53ee02584ff0b48c1728522
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
until /usr/bin/python3 -B "$M/ops/phase1/resources.py"; do
    echo "$(date -Is) WAIT_GPU 8"
    sleep 15
done
export SGLANG_API_KEY=$(cat "$TLS_DIR/engine.key")
if [[ "$engine" == cross ]]; then
    python -B -c 'import orjson,sys,torch,flashinfer,triton; print("cross",sys.prefix,torch.__version__,flashinfer.__version__,triton.__version__,orjson.__file__,flush=True)'
fi
python -c 'import sglang,torch,os;print(sglang.__file__,torch.__version__,torch.cuda.device_count());assert torch.cuda.device_count()==8;assert os.path.realpath(sglang.__file__).startswith(os.path.realpath(os.environ["PYTHONPATH"].split(os.pathsep)[0])+"/")'
exec /usr/bin/python3 -B scripts/start_ds4f.py --engine "$engine" --port 31010 --phase1-graphs "$@"

