#!/usr/bin/env python3
"""4-GPU NUMA-0 Engram HOST_NUMA 2MB VMM + AF_UNIX SCM_RIGHTS FD sharing probe.

Tests CUDA Driver VMM `CU_MEM_LOCATION_TYPE_HOST_NUMA` 2MB hugepage allocation
shared across all 4 GPUs of intact NUMA-0 (GPU 0,1,2,3) via POSIX FD exchange
(zero `mbind(2)`, zero `cudaHostRegister`), comparing GPU gather latency against
standard cross-NUMA / 4KB `cudaHostRegister` host memory.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 /opt/sglang/bin/python3 \
      scripts/sglang_opt/microbench/sm120_engram_vmm_probe.py --check-idle
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[3]
SGLANG_PY = ROOT / "sglang-opt/python"


def _load_vmm_utils():
    if str(SGLANG_PY) not in sys.path:
        sys.path.insert(0, str(SGLANG_PY))
    if "orjson" not in sys.modules:
        try:
            import orjson  # noqa: F401
        except ImportError:
            shim = types.ModuleType("orjson")
            shim.OPT_INDENT_2 = 1
            shim.dumps = lambda obj, *a, **kw: json.dumps(obj).encode("utf-8")
            shim.loads = lambda data: json.loads(data)
            sys.modules["orjson"] = shim
    from sglang.srt.utils import cuda_vmm_utils

    return cuda_vmm_utils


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


def _parse_cpulist(path: str) -> set[int]:
    cpus: set[int] = set()
    try:
        raw = Path(path).read_text().strip()
    except OSError:
        return cpus
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _numa_maps_for_addr(addr: int) -> str:
    hex_addr = f"{addr:x}"
    try:
        for line in Path("/proc/self/numa_maps").read_text().splitlines():
            if line.startswith(hex_addr + " "):
                return line
    except OSError:
        pass
    return ""


def _bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def _worker(rank, world, port, table_mib, tokens_list, queue):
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
    cpu_group = dist.new_group(list(range(world)), backend="gloo")
    vmm = _load_vmm_utils()
    drv = vmm._get_cuda_driver()

    # DS4F-1214 Engram table row: dim = 1280 BF16 (2560 B/row)
    dim = 1280
    row_bytes = dim * 2
    num_rows = (table_mib * 1024 * 1024) // row_bytes
    nbytes = num_rows * row_bytes

    # 1. Allocate per_numa_vmm (HOST_NUMA=0, 2MB hugepages, shared via POSIX FD)
    posix_fd_type = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    prop = drv.CUmemAllocationProp()
    prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    prop.location.id = 0
    prop.requestedHandleTypes = posix_fd_type
    gran_flag = drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
    gran = int(vmm.get_allocation_granularity(prop, gran_flag))
    alloc_size = vmm.align_up(nbytes, gran)

    handle = None
    export_fd = None
    peer_fds = {}
    base = 0
    try:
        if rank == 0:
            handle = vmm.check_drv(
                drv.cuMemCreate(alloc_size, prop, 0),
                f"cuMemCreate(HOST_NUMA=0, size={alloc_size})",
            )
            export_fd = int(
                vmm.check_drv(
                    drv.cuMemExportToShareableHandle(handle, posix_fd_type, 0),
                    "cuMemExportToShareableHandle",
                )
            )
        owner_counts = [1 if r == 0 else 0 for r in range(world)]
        peer_fds = vmm.exchange_posix_fds(
            cpu_group, rank, world, [export_fd] if rank == 0 else [], owner_counts
        )
        if rank != 0:
            handle = vmm.import_peer_handle(None, peer_fds[(0, 0)], use_fabric=False, peer_rank=0)
        base = int(vmm.check_drv(drv.cuMemAddressReserve(alloc_size, gran, 0, 0), "cuMemAddressReserve"))
        vmm.check_drv(drv.cuMemMap(base, alloc_size, 0, handle, 0), "cuMemMap")

        # Grant RW access to local GPU device and HOST_NUMA(0)
        d_dev = drv.CUmemAccessDesc()
        d_dev.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        d_dev.location.id = rank
        d_dev.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE

        d_host = drv.CUmemAccessDesc()
        d_host.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        d_host.location.id = 0
        d_host.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        vmm.check_drv(drv.cuMemSetAccess(base, alloc_size, [d_dev, d_host], 2), "cuMemSetAccess")

        # Create GPU-accessible tensor view directly over the HOST_NUMA VMM VA
        vmm_table = vmm.tensor_from_pointer(
            base, nbytes, shape=(num_rows, dim), dtype=torch.bfloat16, device_id=rank
        )
        if rank == 0:
            # Initialize deterministic values from GPU 0
            torch.manual_seed(1214)
            chunk = 8192
            for start in range(0, num_rows, chunk):
                end = min(start + chunk, num_rows)
                vmm_table[start:end].copy_(
                    torch.randn((end - start, dim), device=dev, dtype=torch.bfloat16) * 0.1
                )
            torch.cuda.synchronize()
        dist.barrier()

        # Verify all 4 ranks read identical bytes from the shared VMM table!
        check_idx = torch.arange(0, min(64, num_rows), device=dev, dtype=torch.long)
        sample_vmm = vmm_table.index_select(0, check_idx)
        sample_sum = sample_vmm.float().sum().item()
        sums = [None] * world
        dist.all_gather_object(sums, sample_sum, group=cpu_group)
        shared_bit_exact = all(s == sums[0] for s in sums)

        # 2. Baseline: standard pinned host tensor (pin_memory -> 4KB pages, allocated on NUMA 1
        # to emulate cross-NUMA per_node table contention, plus NUMA-0 pinned baseline!)
        orig_aff = os.sched_getaffinity(0)
        numa1_cpus = _parse_cpulist("/sys/devices/system/node/node1/cpulist")
        numa0_cpus = _parse_cpulist("/sys/devices/system/node/node0/cpulist")

        # Allocate NUMA-1 pinned host table (simulating cross-NUMA per_node misses)
        if numa1_cpus:
            os.sched_setaffinity(0, (numa1_cpus & orig_aff) or numa1_cpus)
        remote_host = torch.empty((num_rows, dim), dtype=torch.bfloat16, pin_memory=True)
        remote_host.zero_()
        # Allocate NUMA-0 pinned host table (4KB local pages)
        if numa0_cpus:
            os.sched_setaffinity(0, (numa0_cpus & orig_aff) or numa0_cpus)
        local_host = torch.empty((num_rows, dim), dtype=torch.bfloat16, pin_memory=True)
        local_host.zero_()
        os.sched_setaffinity(0, orig_aff)

        # Register zero-copy device pointers for pinned host tables via cudaHostGetDevicePointer
        libcudart = ctypes.CDLL("libcudart.so")
        libcudart.cudaHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        libcudart.cudaHostGetDevicePointer.restype = ctypes.c_int

        def host_to_dev_view(t_host):
            dp = ctypes.c_void_p()
            rc = libcudart.cudaHostGetDevicePointer(ctypes.byref(dp), ctypes.c_void_p(t_host.data_ptr()), 0)
            assert rc == 0, f"cudaHostGetDevicePointer failed rc={rc}"
            return vmm.tensor_from_pointer(
                int(dp.value), nbytes, shape=(num_rows, dim), dtype=torch.bfloat16, device_id=rank
            )

        remote_dev_view = host_to_dev_view(remote_host)
        local_dev_view = host_to_dev_view(local_host)
        local_dev_view[:64].copy_(sample_vmm)
        torch.cuda.synchronize()
        gather_exact = bool(torch.equal(local_dev_view.index_select(0, check_idx), sample_vmm))

        # Benchmark concurrent 4-GPU gather (all 4 NUMA-0 GPUs hitting shared table simultaneously!)
        rows = []
        for n_tok in tokens_list:
            # 8 N-gram lookups per token in DS4F Engram
            n_idx = n_tok * 8
            torch.manual_seed(1214 + rank)
            idx = torch.randint(0, num_rows, (n_idx,), device=dev, dtype=torch.long)

            dist.barrier()
            remote_us = _bench_us(lambda: remote_dev_view.index_select(0, idx), warmup=5, iters=30)
            dist.barrier()
            local4k_us = _bench_us(lambda: local_dev_view.index_select(0, idx), warmup=5, iters=30)
            dist.barrier()
            vmm_us = _bench_us(lambda: vmm_table.index_select(0, idx), warmup=5, iters=30)

            # Collect worst-rank latency across the 4-GPU NUMA-0 island
            r_all, l_all, v_all = [None] * world, [None] * world, [None] * world
            dist.all_gather_object(r_all, remote_us, group=cpu_group)
            dist.all_gather_object(l_all, local4k_us, group=cpu_group)
            dist.all_gather_object(v_all, vmm_us, group=cpu_group)
            if rank == 0:
                r_max, l_max, v_max = max(r_all), max(l_all), max(v_all)
                rows.append(
                    {
                        "tokens": n_tok,
                        "lookups_8x": n_idx,
                        "remote_numa_per_node_us": round(r_max, 2),
                        "local_4k_pinned_us": round(l_max, 2),
                        "per_numa_vmm_2m_us": round(v_max, 2),
                        "speedup_vs_remote_numa": round(r_max / max(v_max, 1e-6), 3),
                        "speedup_vs_local_4k": round(l_max / max(v_max, 1e-6), 3),
                    }
                )
        numa_map = _numa_maps_for_addr(base) if rank == 0 else ""
        if rank == 0:
            queue.put(
                {
                    "table_mib": table_mib,
                    "granularity_bytes": gran,
                    "alloc_bytes": alloc_size,
                    "shared_fd_bit_exact": shared_bit_exact,
                    "gather_bit_exact": gather_exact,
                    "numa_maps_entry": numa_map[:160],
                    "rows": rows,
                }
            )
    finally:
        if export_fd is not None:
            try:
                os.close(export_fd)
            except OSError:
                pass
        for fd in peer_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        if base:
            try:
                drv.cuMemUnmap(base, alloc_size)
                drv.cuMemAddressFree(base, alloc_size)
            except Exception:
                pass
        if handle is not None:
            try:
                drv.cuMemRelease(handle)
            except Exception:
                pass
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table-mib", type=int, default=512)
    ap.add_argument("--tokens", default="32,128,512,2048")
    ap.add_argument("--check-idle", action="store_true")
    args = ap.parse_args()

    vis = [int(x) for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip().isdigit()]
    if len(vis) != 4:
        raise SystemExit(f"Requires 4 NUMA-0 GPUs in CUDA_VISIBLE_DEVICES (got {vis})")
    if args.check_idle:
        verify_gpus_idle(vis)

    tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_worker, args=(4, port, args.table_mib, tokens, q), nprocs=4, join=True)
    res = q.get()
    res.update({"ts": time.time(), "gpus": vis})
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
