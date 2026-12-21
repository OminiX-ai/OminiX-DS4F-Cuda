#!/usr/bin/env python3
"""Tier 0 2-GPU / 4-GPU SM120 communication probe (works on 7-GPU G1).

Benchmarks & verifies bit-exactness + 50x CUDA Graph replay for:
  1. mode=pair2 (2-GPU cross-NUMA, e.g. GPU 0 & GPU 4):
       PinnedShmPairWorkspace (AG / RS, zero mbind, zero cross-UPI GPU P2P)
       vs 2-rank NCCL (NCCL_P2P_LEVEL=NODE, NCCL_IB_DISABLE=1).
  2. mode=intra4 (4-GPU intact NUMA-0, GPU 0,1,2,3):
       IntraNumaSparseIpcWorkspace (bit-exact sparse active-row PCIe IPC RS)
       vs 4-rank NCCL (NCCL_P2P_LEVEL=NODE, NCCL_IB_DISABLE=1).

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,4 /opt/sglang/bin/python3 \
      scripts/sglang_opt/microbench/sm120_comm_probe.py --mode pair2 --check-idle
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 /opt/sglang/bin/python3 \
      scripts/sglang_opt/microbench/sm120_comm_probe.py --mode intra4 --check-idle
"""
import argparse
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[3]
SGLANG_PY = ROOT / "sglang-opt/python"
COMM_MOD_PATH = SGLANG_PY / "sglang/srt/distributed/device_communicators/sm120_p2_comm.py"


def _load_comm_module():
    spec = importlib.util.spec_from_file_location("sm120_p2_comm", COMM_MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_gpus_idle(gpu_ids, max_used_mib: int = 1024):
    for idx in gpu_ids:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={idx}",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        mem_mib, util = [int(x.strip()) for x in out.split(",")]
        if mem_mib > max_used_mib or util > 10:
            raise SystemExit(
                f"Refusing to run on busy GPU {idx}: memory.used={mem_mib} MiB, util={util}%"
            )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _bench_graph(fn, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000.0


def _worker_pair2(rank, world, port, tokens_list, queue):
    os.environ["NCCL_P2P_LEVEL"] = "NODE"
    os.environ["NCCL_IB_DISABLE"] = "1"
    os.environ.pop("NCCL_IB_HCA", None)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    comm = _load_comm_module()
    PinnedShmPairWorkspace = comm.PinnedShmPairWorkspace
    load_sm120_p2_comm_ext = comm.load_sm120_p2_comm_ext

    group = dist.new_group([0, 1])
    ext = load_sm120_p2_comm_ext(rank_in_group=rank, sync_group=group)
    hidden = 4096
    max_l = max(tokens_list)
    ws = PinnedShmPairWorkspace(
        ext,
        group,
        island_idx=rank,
        pair_id=0,
        numa_node=rank,  # GPU 0 -> NUMA 0, GPU 4 -> NUMA 1
        device=dev,
        max_shard_bytes=max_l * hidden * 2,
    )
    rows = []
    try:
        for L in tokens_list:
            torch.manual_seed(1214 + rank)
            inp_ag = torch.randn((L, hidden), device=dev, dtype=torch.bfloat16)
            out_nccl_ag = torch.empty((2, L, hidden), device=dev, dtype=torch.bfloat16)
            out_shm_ag = torch.empty((2, L, hidden), device=dev, dtype=torch.bfloat16)

            dist.all_gather_into_tensor(out_nccl_ag.view(-1, hidden), inp_ag, group=group)
            ws.all_gather(out_shm_ag, inp_ag, write_remote=False)
            torch.cuda.synchronize()
            ag_bit_exact = bool(torch.equal(out_nccl_ag, out_shm_ag))

            # ReduceScatter check
            inp_rs = torch.randn((2, L, hidden), device=dev, dtype=torch.bfloat16)
            out_nccl_rs = torch.empty((L, hidden), device=dev, dtype=torch.bfloat16)
            out_shm_rs = torch.empty((L, hidden), device=dev, dtype=torch.bfloat16)
            dist.reduce_scatter_tensor(out_nccl_rs, inp_rs.view(-1, hidden), group=group)
            ws.reduce_scatter(out_shm_rs, inp_rs, write_remote=False)
            torch.cuda.synchronize()
            rs_max_err = (out_nccl_rs.float() - out_shm_rs.float()).abs().max().item()

            # 50x CG bit-exact replay on PinnedShm AG
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                ws.all_gather(out_shm_ag, inp_ag, write_remote=False)
            g.replay()
            torch.cuda.synchronize()
            snap = out_shm_ag.clone()
            cg_exact = True
            for _ in range(49):
                g.replay()
                if not torch.equal(out_shm_ag, snap):
                    cg_exact = False
                    break
            torch.cuda.synchronize()

            nccl_ag_us = _bench_graph(
                lambda: dist.all_gather_into_tensor(out_nccl_ag.view(-1, hidden), inp_ag, group=group)
            )
            shm_ag_us = _bench_graph(
                lambda: ws.all_gather(out_shm_ag, inp_ag, write_remote=False)
            )
            nccl_rs_us = _bench_graph(
                lambda: dist.reduce_scatter_tensor(out_nccl_rs, inp_rs.view(-1, hidden), group=group)
            )
            shm_rs_us = _bench_graph(
                lambda: ws.reduce_scatter(out_shm_rs, inp_rs, write_remote=False)
            )
            if rank == 0:
                rows.append(
                    {
                        "L": L,
                        "bytes_per_rank": L * hidden * 2,
                        "nccl_ag_us": round(nccl_ag_us, 2),
                        "shm_ag_us": round(shm_ag_us, 2),
                        "ag_speedup": round(nccl_ag_us / max(shm_ag_us, 1e-6), 3),
                        "ag_bit_exact": ag_bit_exact,
                        "nccl_rs_us": round(nccl_rs_us, 2),
                        "shm_rs_us": round(shm_rs_us, 2),
                        "rs_speedup": round(nccl_rs_us / max(shm_rs_us, 1e-6), 3),
                        "rs_max_abs_err": round(rs_max_err, 6),
                        "cg_50x_bit_exact": cg_exact,
                    }
                )
    finally:
        ws.destroy()
        dist.destroy_process_group()
    if rank == 0:
        queue.put(rows)


def _worker_intra4(rank, world, port, tokens_list, queue):
    os.environ["NCCL_P2P_LEVEL"] = "NODE"
    os.environ["NCCL_IB_DISABLE"] = "1"
    os.environ.pop("NCCL_IB_HCA", None)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    comm = _load_comm_module()
    IntraNumaSparseIpcWorkspace = comm.IntraNumaSparseIpcWorkspace
    load_sm120_p2_comm_ext = comm.load_sm120_p2_comm_ext

    group = dist.new_group([0, 1, 2, 3])
    ext = load_sm120_p2_comm_ext(rank_in_group=rank, sync_group=group)
    hidden = 4096
    top_k = 8
    num_experts = 384
    ep_per_rank = num_experts // 8  # 48 experts/rank on DS4F-1214 EP8
    ep_start = rank * ep_per_rank
    ep_end = ep_start + ep_per_rank

    ws = IntraNumaSparseIpcWorkspace(
        ext,
        group,
        local_rank=rank,
        device=dev,
        max_chunk_rows=max(tokens_list),
        hidden_bf16=hidden,
    )
    rows = []
    try:
        for L in tokens_list:
            # Canonical [2, 4, L, D] layout representing 8*L tokens routed across 384 experts
            torch.manual_seed(1214)
            topk_ids = torch.randint(0, num_experts, (8 * L, top_k), device=dev, dtype=torch.int32)
            active = ((topk_ids >= ep_start) & (topk_ids < ep_end)).any(dim=1)  # [8*L]
            inp_canon = torch.zeros((2, 4, L, hidden), device=dev, dtype=torch.bfloat16)
            vals = torch.randn((8 * L, hidden), device=dev, dtype=torch.bfloat16) * 0.25
            inp_canon_2d = inp_canon.view(8 * L, hidden)
            inp_canon_2d[active] = vals[active]

            # Reference: NCCL reduce_scatter on [4, 2*L, D] -> [2*L, D]
            inp_nccl = inp_canon.transpose(0, 1).contiguous().view(4 * 2 * L, hidden)
            out_nccl = torch.empty((2 * L, hidden), device=dev, dtype=torch.bfloat16)
            out_ipc = torch.empty((2 * L, hidden), device=dev, dtype=torch.bfloat16)

            dist.reduce_scatter_tensor(out_nccl, inp_nccl, group=group)
            ws.reduce_scatter(
                out_ipc, inp_canon_2d, topk_ids, ep_start=ep_start, ep_end=ep_end, variant=0
            )
            torch.cuda.synchronize()
            max_err = (out_nccl.float() - out_ipc.float()).abs().max().item()

            # 50x CG bit-exact replay
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                ws.reduce_scatter(
                    out_ipc, inp_canon_2d, topk_ids, ep_start=ep_start, ep_end=ep_end, variant=0
                )
            g.replay()
            torch.cuda.synchronize()
            snap = out_ipc.clone()
            cg_exact = True
            for _ in range(49):
                g.replay()
                if not torch.equal(out_ipc, snap):
                    cg_exact = False
                    break
            torch.cuda.synchronize()

            nccl_us = _bench_graph(
                lambda: dist.reduce_scatter_tensor(out_nccl, inp_nccl, group=group)
            )
            ipc_us = _bench_graph(
                lambda: ws.reduce_scatter(
                    out_ipc, inp_canon_2d, topk_ids, ep_start=ep_start, ep_end=ep_end, variant=0
                )
            )
            if rank == 0:
                rows.append(
                    {
                        "L": L,
                        "active_ratio": round(active.float().mean().item(), 3),
                        "nccl_rs_us": round(nccl_us, 2),
                        "sparse_ipc_rs_us": round(ipc_us, 2),
                        "speedup": round(nccl_us / max(ipc_us, 1e-6), 3),
                        "max_abs_err": round(max_err, 6),
                        "cg_50x_bit_exact": cg_exact,
                    }
                )
    finally:
        ws.destroy()
        dist.destroy_process_group()
    if rank == 0:
        queue.put(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("pair2", "intra4"), required=True)
    ap.add_argument("--tokens", default="8,32,64,128,512")
    ap.add_argument("--check-idle", action="store_true")
    args = ap.parse_args()

    vis = [int(x) for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip().isdigit()]
    expected = 2 if args.mode == "pair2" else 4
    if len(vis) != expected:
        raise SystemExit(f"--mode {args.mode} requires {expected} GPUs in CUDA_VISIBLE_DEVICES (got {vis})")
    if args.check_idle:
        verify_gpus_idle(vis)

    tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    fn = _worker_pair2 if args.mode == "pair2" else _worker_intra4
    mp.spawn(fn, args=(expected, port, tokens, q), nprocs=expected, join=True)
    print(json.dumps({"ts": time.time(), "mode": args.mode, "gpus": vis, "rows": q.get()}, indent=2))


if __name__ == "__main__":
    main()
