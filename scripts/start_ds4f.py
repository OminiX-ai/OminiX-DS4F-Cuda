#!/usr/bin/env python3
"""Launch an explicitly selected DS4F-1214 checkout. No Supervisor is required."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "sglang_opt"))
import common


def phase1_shapes(max_tokens):
    # At a break in the 9b0ad08 SM120 graph, the C2 compressor sees live
    # rows but the cache locations have bucket size. Keep measured workloads
    # on exact shapes. Include full prompts as well as Radix suffix lengths.
    fixed={1,6,12,17,37,40,52,92,96,133,142,174,193,256,338,340,389,398,430,449}
    return sorted(fixed | set(range(256,max_tokens+1,256)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("opt", "base", "cross"), default="opt",
                        help="cross is the diagnostic opt source with the base numerical stack")
    parser.add_argument("--dspark", type=int, choices=[3, 5], default=5)
    parser.add_argument("--chunk", type=int, choices=[2048, 4096, 8192, 16384, 32768, 65536])
    parser.add_argument("--context", type=int, choices=[32768,65536,131072,262144],
                        default=os.getenv("OMX_CONTEXT","32768"))
    parser.add_argument("--graph-context", type=int, default=12288)
    parser.add_argument("--attention-dp", type=int, choices=[1,2,4,8], default=1)
    parser.add_argument("--dp-lm-head", action="store_true")
    parser.add_argument("--engram-lookup", choices=("auto", "all_reduce", "all_to_all", "reduce_scatter"),
                        default="auto", help="CPU per-node Engram diagnostic. auto preserves upstream dispatch.")
    parser.add_argument("--engram-replication", choices=("per_node", "per_numa_vmm"),
                        default=None, help="CPU Engram replication mode (per_numa_vmm uses 2MB HOST_NUMA VMM + POSIX FD)")
    parser.add_argument("--no-woa-mxfp8", action="store_true",
                        help="ablation toggle: keep BF16 bmm for wo_a inside --sm120-opt-profile")
    parser.add_argument("--sm120-opt-profile", action="store_true",
                        help="opt-in verified SM120 optimization bundle (opt engine only; keeps baseline untouched)")
    parser.add_argument("--priority-scheduling", action="store_true",
                        help="enable SGLang native priority scheduling queue")
    parser.add_argument("--oasp-kv-pin", action="store_true",
                        help="enable SGLang physical RadixCache KV pin endpoints for OASP (opt engine only)")
    parser.add_argument("--max-total-tokens", type=int,
                        help="optional KV cache token cap (e.g., for controlled multi-tenant KV pressure tests)")
    parser.add_argument("--static-memory", type=float, choices=[0.7,0.75,0.8,0.82,0.85,0.88,0.9,0.92])
    parser.add_argument("--dev-4gpu", action="store_true",
                        help="non-submission 4-GPU dev mode (TP4/EP4 on intact NUMA-0 GPU 0..3; default stays TP8/EP8)")
    parser.add_argument("--running", type=int, choices=[128,256,512])
    parser.add_argument("--decode-bs", type=int, choices=[32,64,128])
    parser.add_argument("--max-prefill-tokens", type=int)
    parser.add_argument("--interleave", type=int)
    parser.add_argument("--interleave-min-bs", type=int, default=0)
    parser.add_argument("--p2p-level", choices=["auto","NODE","PXB","PHB","SYS"], default="NODE")
    parser.add_argument("--allow-unsafe-sys-p2p", action="store_true",
                        help="override SM120 dual-socket PCIe hard-reboot guard for --p2p-level SYS")
    parser.add_argument("--model-id", default=common.SERVED)
    parser.add_argument("--port", type=int)
    parser.add_argument("--model-path", default=os.environ.get("DEEPSEEK_MODEL_PATH"))
    parser.add_argument("--python", default=common.BASE_PY)
    parser.add_argument("--packed-gate",action="store_true",help="experimental static-weight CUDA gate (opt only)")
    parser.add_argument("--ipc",action="store_true",help="opt PCIe IPC only")
    parser.add_argument("--p2p-read",action="store_true",help="NCCL P2P read only")
    parser.add_argument("--a05", action="store_true", help="enable the two historical A05 flags")
    parser.add_argument("--seed",type=int,choices=[1214],help="fixed seed for the paired rerun")
    parser.add_argument("--phase1-graphs",action="store_true",help="exact buckets for the frozen 1214 suites")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.model_path:
        parser.error("set DEEPSEEK_MODEL_PATH or --model-path")
    model = Path(args.model_path).expanduser().resolve()
    engine = common.BASE_SRC if args.engine == "base" else common.OPT_REPO
    engine = engine.resolve()
    if not (engine / "python/sglang/launch_server.py").is_file():
        parser.error(f"missing SGLang checkout: {engine}")
    flags = dict(common.BASELINE_ARGS)
    flags["--model-path"] = str(model)
    flags["--served-model-name"] = args.model_id
    flags["--context-length"] = str(args.context)
    flags["--enable-cache-report"] = None
    flags["--language-model-only"] = None
    if args.dev_4gpu:
        flags["--tp"] = "4"
        flags["--ep-size"] = "4"
        if args.attention_dp > 4:
            parser.error("--dev-4gpu supports --attention-dp up to 4")
        if args.static_memory is None:
            flags["--mem-fraction-static"] = "0.92"
    elif flags["--tp"]!="8" or flags["--ep-size"]!="8":
        parser.error("DS4F-1214 requires TP8/EP8")
    if args.chunk:
        flags["--chunked-prefill-size"]=str(args.chunk)
    if args.context not in (32768,65536,131072,262144) or (
            os.getenv("OMX_CONTEXT") and int(os.environ["OMX_CONTEXT"]) != args.context):
        parser.error("mismatched engine and gateway context")
    if not 0 < args.graph_context <= args.context:
        parser.error("invalid prefill graph context")
    global_chunk=int(flags["--chunked-prefill-size"])
    rank_chunk=global_chunk//args.attention_dp
    if global_chunk > args.context or rank_chunk > args.graph_context:
        parser.error("chunk exceeds context or per-rank graph range")
    if args.dp_lm_head and args.attention_dp==1:
        parser.error("DP LM head requires attention DP")
    if args.attention_dp>1 and not args.dp_lm_head:
        parser.error("DSpark with Attention DP requires --dp-lm-head")
    if args.engram_lookup in ("all_to_all", "reduce_scatter") and args.attention_dp==1:
        parser.error("this Engram lookup requires Attention DP on CUDA")
    if args.engram_lookup != "auto" or args.engram_replication or args.sm120_opt_profile:
        config = json.loads(flags["--engram-config"])
        if args.engram_lookup != "auto":
            config["lookup"] = args.engram_lookup
        if args.engram_replication:
            config["replication"] = args.engram_replication
        elif args.sm120_opt_profile:
            config["replication"] = "per_numa_vmm"
        flags["--engram-config"] = json.dumps(config)
    if args.attention_dp>1:
        flags["--attn-dp-size"]=str(args.attention_dp)
    if args.dp_lm_head:
        flags["--enable-dp-lm-head"]=None
    if args.priority_scheduling:
        flags["--enable-priority-scheduling"]=None
        flags["--default-priority-value"]="140"
    if args.max_prefill_tokens is not None and args.max_prefill_tokens<rank_chunk:
        parser.error("max-prefill-tokens below per-rank chunk")
    if args.interleave is not None:
        if min(args.interleave, args.interleave_min_bs)<0:
            parser.error("negative interleave parameter")
        flags["--prefill-decode-interval"]=str(args.interleave)
        flags["--prefill-decode-interval-min-bs"]=str(args.interleave_min_bs)
    elif args.interleave_min_bs:
        parser.error("missing interleave interval")
    for k,v in (("--max-prefill-tokens",args.max_prefill_tokens),("--max-running-requests",args.running),
                ("--mem-fraction-static",args.static_memory),("--cuda-graph-max-bs-decode",args.decode_bs),
                ("--max-total-tokens",args.max_total_tokens)):
        if v is not None:
            flags[k]=str(v)
    flags["--cuda-graph-max-bs-prefill"]=str(rank_chunk)
    flags["--cuda-graph-max-seq-len-prefill"]=str(args.graph_context)
    flags["--cuda-graph-prefill-max-context"]=str(args.graph_context)
    flags["--speculative-algorithm"] = "DSPARK"
    flags["--speculative-dspark-block-size"] = str(args.dspark)
    port = args.port if args.port is not None else (31000 if args.engine == "base" else 31010)
    if not 1 <= port <= 65535:
        parser.error("port must be 1..65535")
    flags.update({"--port": str(port), "--host": "127.0.0.1"})
    env = os.environ.copy()
    env.update(common.BASELINE_ENV)
    env["NCCL_IB_DISABLE"] = "1"
    env.pop("NCCL_IB_HCA", None)
    if args.p2p_level=="SYS" and not args.allow_unsafe_sys_p2p:
        parser.error("NCCL_P2P_LEVEL=SYS triggers host hard-reboot on SM120 dual-socket PCIe during CG capture; use NODE or pass --allow-unsafe-sys-p2p")
    if args.p2p_level=="auto":
        env.pop("NCCL_P2P_LEVEL",None)
    else:
        env["NCCL_P2P_LEVEL"]=args.p2p_level
    env["PYTHONPATH"] = str(engine / "python")
    if os.environ.get("OMX_EXTRA_PYTHONPATH"):
        env["PYTHONPATH"] += os.pathsep + os.environ["OMX_EXTRA_PYTHONPATH"]
    if args.engine == "cross":
        work = common.ROOT.parent / ".phase1"
        deps = work/"run/crossdeps"
        if Path(args.python).absolute() != work/"baseenv/bin/python":
            parser.error("cross requires baseenv/bin/python")
        if not deps.is_dir() or {p.name for p in deps.iterdir()} != {"orjson"} or not (deps/"orjson/__init__.py").is_file():
            parser.error("cross requires an isolated orjson import")
        env["PYTHONPATH"] += os.pathsep + str(deps)
    env.pop("OMINIX_PACKED_GATE",None)
    if args.engine == "base" and (args.packed_gate or args.ipc or args.p2p_read or args.sm120_opt_profile or args.oasp_kv_pin or args.engram_replication == "per_numa_vmm"):
        parser.error("B0 cannot load candidate options")
    # Clear opt-in SM120 env flags so trials never inherit stale shell overrides.
    for name in (
        "SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK",
        "SGLANG_OPT_SM120_MHC_BF16X3",
        "SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS",
        "SGLANG_OPT_SM120_WOA_TRITON_MXFP8",
        "SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8",
        "SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER",
        "SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK",
        "SGLANG_ENABLE_SM120_P2_COMM_RS",
        "SGLANG_SHARED_EXPERT_TP1",
        "SGLANG_DP_SHARED_EXPERT_LOCAL",
        "SGLANG_ENABLE_OASP_KV_PIN",
    ):
        env.pop(name, None)
    if args.oasp_kv_pin:
        env["SGLANG_ENABLE_OASP_KV_PIN"] = "1"
    if args.sm120_opt_profile:
        env["SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK"] = "1"
        env["SGLANG_OPT_SM120_MHC_BF16X3"] = "1"
        env["SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS"] = "32"
        if args.attention_dp > 1 and not args.no_woa_mxfp8:
            env["SGLANG_OPT_SM120_WOA_TRITON_MXFP8"] = "1"
        env["SGLANG_ENABLE_OASP_KV_PIN"] = "1"
        if args.attention_dp > 1:
            # Tier 0 verified: DP8 full vocab lm_head (1.56x-2.90x) & routed MXFP8 gather (-48%, 2.1x)
            env["SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8"] = "1"
            env["SGLANG_SHARED_EXPERT_TP1"] = "1"
            env["SGLANG_DP_SHARED_EXPERT_LOCAL"] = "1"
            env["SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER"] = "1"
            env["SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK"] = "1"
            if args.attention_dp == 8 and not args.dev_4gpu:
                env["SGLANG_ENABLE_SM120_P2_COMM_RS"] = "1"
    if args.packed_gate:
        kernels = common.ROOT.parent/"OminiX-Cuda/python"
        if not (kernels/"ominix_cuda/gate.py").is_file():
            parser.error("missing sibling OminiX-Cuda/python")
        env["OMINIX_PACKED_GATE"]="1"
        env["PYTHONPATH"] += os.pathsep + str(kernels)
    for name, single in [("SGLANG_ENABLE_PCIE_IPC_ALLREDUCE",args.ipc or (args.sm120_opt_profile and args.attention_dp == 1)),("NCCL_P2P_READ_ENABLE",args.p2p_read or args.sm120_opt_profile)]:
        if args.a05 or single:
            env[name] = "1"
        else:
            env.pop(name, None)
    # Do not silently inherit lossy or experimental options from another trial.
    for name in ("SGLANG_ENABLE_PCIE_IPC_ALLGATHER", "SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS",
                 "SGLANG_INT8_AG_ALLREDUCE_BACKEND", "SGLANG_DECODE_ACTIVE_CHUNK_SIZE",
                 "SGLANG_DSPARK_COMPACT_MIN_BS"):
        env.pop(name, None)
    if args.seed is not None:
        flags["--random-seed"]=str(args.seed)
    server_args=common.argv_from(flags)
    if args.phase1_graphs:
        shapes=[x for x in phase1_shapes(rank_chunk) if x<=rank_chunk]
        server_args.extend(["--cuda-graph-bs-prefill",*map(str,shapes)])
    cmd = [args.python, "-m", "sglang.launch_server", *server_args]
    if args.dry_run:
        print(f"engine={engine} a05={args.a05}")
        print(shlex.join(cmd))
        return
    if not (model / "config.json").is_file():
        parser.error(f"missing model config in {model}")
    if env.get("SGLANG_API_KEY"):
        # Keep the key out of argv and the launch preview.
        _serve_inline = (
            "import os, runpy, sys; "
            "sys.argv.extend(['--api-key', os.environ['SGLANG_API_KEY']]); "
            "runpy.run_module('sglang.launch_server', run_name='__main__', alter_sys=True)"
        )
        cmd = [args.python, "-c", _serve_inline, *server_args]
    os.chdir(engine)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
