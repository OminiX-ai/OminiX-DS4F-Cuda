#!/usr/bin/env python3
"""Launch an explicitly selected DS4F-1017 checkout. No Supervisor is required."""
import argparse
import os
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "sglang_opt"))
import common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("opt", "base"), default="opt")
    parser.add_argument("--port", type=int)
    parser.add_argument("--model-path", default=os.environ.get("DEEPSEEK_MODEL_PATH"))
    parser.add_argument("--python", default=common.BASE_PY)
    parser.add_argument("--a05", action="store_true", help="enable the two historical A05 flags")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.model_path:
        parser.error("set DEEPSEEK_MODEL_PATH or --model-path")
    model = Path(args.model_path).expanduser().resolve()
    engine = common.OPT_REPO if args.engine == "opt" else common.BASE_SRC
    engine = engine.resolve()
    if not (engine / "python/sglang/launch_server.py").is_file():
        parser.error(f"missing SGLang checkout: {engine}")
    flags = dict(common.BASELINE_ARGS)
    flags["--model-path"] = str(model)
    flags["--enable-cache-report"] = None
    port = args.port if args.port is not None else (31010 if args.engine == "opt" else 31000)
    if not 1 <= port <= 65535:
        parser.error("port must be 1..65535")
    flags.update({"--port": str(port), "--host": "127.0.0.1"})
    env = os.environ.copy()
    env.update(common.BASELINE_ENV)
    env["PYTHONPATH"] = str(engine / "python")
    for name in ("SGLANG_ENABLE_PCIE_IPC_ALLREDUCE", "NCCL_P2P_READ_ENABLE"):
        if args.a05:
            env[name] = "1"
        else:
            env.pop(name, None)
    # Do not silently inherit lossy or experimental options from another trial.
    for name in ("SGLANG_ENABLE_PCIE_IPC_ALLGATHER", "SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS",
                 "SGLANG_INT8_AG_ALLREDUCE_BACKEND", "SGLANG_DECODE_ACTIVE_CHUNK_SIZE",
                 "SGLANG_DSPARK_COMPACT_MIN_BS"):
        env.pop(name, None)
    cmd = [args.python, "-m", "sglang.launch_server", *common.argv_from(flags)]
    if args.dry_run:
        print(f"engine={engine} a05={args.a05}")
        print(shlex.join(cmd))
        return
    if not (model / "config.json").is_file():
        parser.error(f"missing model config in {model}")
    os.chdir(engine)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
