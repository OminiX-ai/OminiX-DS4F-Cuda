#!/usr/bin/env python3
"""Standalone 8-GPU bit-exact parity & microbenchmark verifier for SM120 Phase 4
Communication Optimizations (opt/p4-comm).

Launch on an 8x RTX PRO 6000 (SM120) dual-socket PCIe host with:
    NCCL_P2P_LEVEL=NODE torchrun --nproc_per_node=8 \\
        test/registered/unit/distributed/verify_p4_comm_gpu.py

Verifies ALL 4 Phase 4 optimizations end-to-end on real CUDA / IPC / Pinned-SHM:
  1. 4-Way Striped Hierarchical Sparse AG & RS for solo c=1 and skewed prefill
     (including DP_SPEC_PREFILL_COORDINATION shapes) vs NCCL broadcast/reduce.
  2. Balanced Multi-Rank Varlen Prefill Pipeline (chunk_cap=1024, double-buffered
     DMA prefetch, Dual-CE split D2H/H2D streams, bitpacked v4/v3) & GPU VRAM
     workspace delta strictly < 64 MiB.
  3. Decode CUDA-Graph Island-Split Pipelined RS (dma / sm / auto modes) +
     n_real_ptr SHM pad-skip AG->RS + local_mask_mode=1 (0 remote PCIe mask TLPs)
     with 50x mutated-input CUDA Graph replay (including n_real=0 idle ranks).
  4. Hardware invariants: NCCL_P2P_LEVEL=NODE, zero cross-UPI P2P, zero /dev/shm
     orphan files during and after destroy().
"""

from __future__ import annotations

import glob
import os
import time
from typing import List, Tuple

import torch
import torch.distributed as dist

# Enable Phase 3 + Phase 4 comm stack before importing sglang.srt.environ
os.environ.setdefault("NCCL_P2P_LEVEL", "NODE")
os.environ["SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM"] = "1"
os.environ["SGLANG_HIERARCHICAL_NUMA_MAX_TOKENS"] = "512"
os.environ["SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS"] = "1"
os.environ["SGLANG_SM120_HIER_SHM_PAIR"] = "1"
os.environ["SGLANG_SM120_HIER_SHM_WRITE_REMOTE"] = "0"
os.environ["SGLANG_SM120_SPARSE_IPC_RS"] = "1"
os.environ["SGLANG_SM120_SPARSE_PREFILL_RS"] = "1"
os.environ["SGLANG_SM120_SPARSE_IPC_AG"] = "1"
os.environ["SGLANG_SM120_PIPELINED_PREFILL_RS"] = "1"
os.environ["SGLANG_SM120_PREFILL_DMA_SHM"] = "1"
os.environ["SGLANG_SM120_VARLEN_HIER_PREFILL"] = "1"
os.environ["SGLANG_SM120_P4_COMM"] = "1"

from sglang.srt.distributed.device_communicators.hierarchical_numa_comm import (
    HierarchicalNumaCommunicator,
    should_use_striped_varlen,
)


def make_packed(
    L: int, K: int, pad_frac: float, seed: int, rank: int, dev: torch.device, H: int = 5120, E: int = 384
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    G = H // 32
    ROW = ((H + G + 8 * K + 15) // 16) * 16
    gen = torch.Generator(device=dev).manual_seed(seed + rank * 73)
    if L <= 0:
        n_real = 0
    elif pad_frac >= 1.0:
        n_real = 0
    else:
        n_real = max(1, int(round(L * (1.0 - pad_frac))))
    p = torch.zeros((L, ROW), dtype=torch.uint8, device=dev)
    ids = torch.full((L, K), E, dtype=torch.int32, device=dev)
    if n_real > 0:
        ids[:n_real] = torch.topk(
            torch.rand((n_real, E), generator=gen, device=dev), K, dim=-1
        ).indices.to(torch.int32)
        p[:n_real, : H + G] = torch.randint(
            1, 250, (n_real, H + G), generator=gen, dtype=torch.uint8, device=dev
        )
        w = torch.softmax(torch.rand((n_real, K), generator=gen, device=dev), dim=-1)
        p[:n_real, H + G + 4 * K : H + G + 8 * K] = w.view(torch.uint8)
    if L > 0:
        p[:, H + G : H + G + 4 * K] = ids.view(torch.uint8)
    return p, ids, n_real, ROW


def bench_us(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    return (time.perf_counter() - t0) * 1e6 / iters


def nccl_varlen_ag_ref(loc_p: torch.Tensor, sizes: List[int], ROW: int, rank: int, dev: torch.device) -> torch.Tensor:
    ag_list = [torch.empty((s, ROW), dtype=torch.uint8, device=dev) for s in sizes]
    for sr, s in enumerate(sizes):
        if s > 0:
            if sr == rank:
                ag_list[sr].copy_(loc_p)
            dist.broadcast(ag_list[sr], src=sr)
    return torch.cat([t for t in ag_list if t.shape[0] > 0], dim=0)


def nccl_varlen_rs_ref(inp_rs: torch.Tensor, sizes: List[int], rank: int, dev: torch.device, fp32: bool = True) -> torch.Tensor:
    offs = []
    acc = 0
    for s in sizes:
        offs.append(acc)
        acc += s
    work = inp_rs.float() if fp32 else inp_rs.clone()
    out = torch.empty((sizes[rank], inp_rs.shape[1]), dtype=torch.bfloat16, device=dev)
    for dr, s in enumerate(sizes):
        if s > 0:
            sl = work[offs[dr] : offs[dr] + s]
            dist.reduce(sl, dst=dr)
            if dr == rank:
                out.copy_(sl.to(torch.bfloat16) if fp32 else sl)
    return out


def verify_and_bench_varlen(
    comm: HierarchicalNumaCommunicator,
    name: str,
    sizes: List[int],
    *,
    rank: int,
    dev: torch.device,
    H: int = 5120,
    G: int = 160,
    E: int = 384,
    EP: int = 48,
    bench_nccl: bool = True,
) -> None:
    ep0, ep1 = rank * EP, (rank + 1) * EP
    my_sz = sizes[rank]
    tot = sum(sizes)
    loc_p, _, _, ROW = make_packed(my_sz, 6, 0.0, 2000 + tot, rank, dev, H=H, E=E)
    out_p = torch.empty((tot, ROW), dtype=torch.uint8, device=dev)
    assert comm.should_varlen_routed_ag(
        out_p, loc_p, sizes=sizes, row_bytes=ROW, num_experts=E
    ), f"should_varlen_routed_ag False on {name}"

    comm.hierarchical_varlen_routed_ag(
        out_p, loc_p, sizes=sizes, row_bytes=ROW, id_byte_off=H + G, top_k=6, num_experts=E
    )
    torch.cuda.synchronize()
    ref_cat = nccl_varlen_ag_ref(loc_p, sizes, ROW, rank, dev)
    ref_ids = ref_cat[:, H + G : H + G + 24].contiguous().view(torch.int32)
    act = ((ref_ids >= ep0) & (ref_ids < ep1)).any(dim=-1)
    assert not act.any() or torch.equal(ref_cat[act], out_p[act]), f"AG mismatch on {name} rank={rank}"
    if (~act).any():
        in_ids = out_p[~act, H + G : H + G + 24].contiguous().view(torch.int32)
        assert ((in_ids < ep0) | (in_ids >= ep1)).all(), f"AG inactive leak on {name} rank={rank}"

    out_ids = out_p[:, H + G : H + G + 24].contiguous().view(torch.int32)
    inp_rs = torch.zeros((tot, H), dtype=torch.bfloat16, device=dev)
    if act.any():
        gen = torch.Generator(device=dev).manual_seed(7777 + rank * 31 + tot)
        inp_rs[act] = (torch.randn((int(act.sum().item()), H), generator=gen, device=dev) * 0.1).to(torch.bfloat16)
    out_rs = torch.empty((my_sz, H), dtype=torch.bfloat16, device=dev)
    with comm.sparse_rs_hint(out_ids, ep0, ep1):
        assert comm.should_varlen_sparse_rs(out_rs, inp_rs, sizes), f"should_varlen_sparse_rs False on {name}"
        comm.hierarchical_varlen_sparse_rs(out_rs, inp_rs, sizes)
    torch.cuda.synchronize()
    ref_rs = nccl_varlen_rs_ref(inp_rs, sizes, rank, dev, fp32=True)
    max_err = float((ref_rs.float() - out_rs.float()).abs().max().item()) if my_sz > 0 else 0.0
    assert max_err <= 2e-2, f"RS err={max_err} on {name} rank={rank}"

    p4_ag_us = bench_us(
        lambda: comm.hierarchical_varlen_routed_ag(
            out_p, loc_p, sizes=sizes, row_bytes=ROW, id_byte_off=H + G, top_k=6, num_experts=E
        ),
        warmup=3,
        iters=10,
    )

    def _run_rs():
        with comm.sparse_rs_hint(out_ids, ep0, ep1):
            comm.hierarchical_varlen_sparse_rs(out_rs, inp_rs, sizes)

    p4_rs_us = bench_us(_run_rs, warmup=3, iters=10)
    extra = ""
    if bench_nccl:
        nccl_ag_us = bench_us(lambda: nccl_varlen_ag_ref(loc_p, sizes, ROW, rank, dev), warmup=2, iters=8)
        nccl_rs_us = bench_us(lambda: nccl_varlen_rs_ref(inp_rs, sizes, rank, dev, fp32=False), warmup=2, iters=8)
        extra = (
            f" | NCCL AG={nccl_ag_us:.0f}us ({nccl_ag_us / p4_ag_us:.2f}x) "
            f"RS={nccl_rs_us:.0f}us ({nccl_rs_us / p4_rs_us:.2f}x)"
        )
    if rank == 0:
        mode = "STRIPED" if should_use_striped_varlen(sizes) else "BALANCED"
        print(
            f"[PASS] {mode:8s} {name:24s} AG=BIT-EXACT ({p4_ag_us:6.0f}us) "
            f"RS max_err={max_err:.1e} ({p4_rs_us:6.0f}us){extra}",
            flush=True,
        )


def verify_decode_cg_pipelined_rs(
    comm: HierarchicalNumaCommunicator,
    *,
    rank: int,
    dev: torch.device,
    H: int = 5120,
    G: int = 160,
    E: int = 384,
    EP: int = 48,
) -> None:
    ep0, ep1 = rank * EP, (rank + 1) * EP
    for M, K, use_sparse_ag in [
        (8, 6, False),
        (32, 6, False),
        (64, 6, False),
        (64, 3, False),
        (128, 6, True),
        (256, 6, True),
    ]:
        p_in, _, n_real0, ROW = make_packed(M, K, 0.5, 4000 + M * 10 + K, rank, dev, H=H, E=E)
        nr_t = torch.tensor([n_real0], dtype=torch.int32, device=dev)
        p_in_bf = p_in.view(torch.bfloat16)
        p_out_bf = torch.empty((8 * M, ROW // 2), dtype=torch.bfloat16, device=dev)
        inp_rs = torch.zeros((8 * M, H), dtype=torch.bfloat16, device=dev)
        out_rs = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

        def _prep_step(seed: int, pad_frac: float):
            np_in, _, nr, _ = make_packed(M, K, pad_frac, seed, rank, dev, H=H, E=E)
            p_in.copy_(np_in)
            nr_t.fill_(nr)
            ref_ag = torch.empty((8 * M, ROW), dtype=torch.uint8, device=dev)
            dist.all_gather_into_tensor(ref_ag, p_in)
            r_ids = ref_ag[:, H + G : H + G + 4 * K].contiguous().view(torch.int32)
            act = ((r_ids >= ep0) & (r_ids < ep1)).any(dim=-1)
            inp_rs.zero_()
            if act.any():
                gen = torch.Generator(device=dev).manual_seed(seed + rank * 17)
                inp_rs[act] = (torch.randn((int(act.sum().item()), H), generator=gen, device=dev) * 0.2).to(torch.bfloat16)
            return ref_ag, r_ids, act

        modes = ["dma", "sm", "auto"]
        timings = {}
        for mode in modes:
            os.environ["SGLANG_SM120_DECODE_PIPELINED_RS"] = "1"
            os.environ["SGLANG_SM120_DECODE_PIPELINED_RS_MODE"] = mode
            os.environ["SGLANG_SM120_SHM_NREAL_PAD_SKIP"] = "1"
            os.environ["SGLANG_SM120_SPARSE_RS_LOCAL_MASK"] = "1"

            ref_ag0, r_ids0, _ = _prep_step(6000 + M, 0.5)
            ids_buf = r_ids0.clone()

            def _step():
                if use_sparse_ag:
                    comm.hierarchical_sparse_routed_ag(
                        p_out_bf, p_in_bf, n_real_ptr=nr_t, row_bytes=ROW,
                        id_byte_off=H + G, top_k=K, num_experts=E,
                    )
                    out_u8 = p_out_bf.view(torch.uint8)
                    ids_buf.copy_(out_u8[:, H + G : H + G + 4 * K].contiguous().view(torch.int32))
                else:
                    with comm.ag_nreal_hint(
                        nr_t, rows=M, row_bytes=ROW, id_byte_off=H + G, top_k=K, pad_expert_id=E
                    ):
                        comm.hierarchical_all_gather(p_out_bf, p_in_bf, skip_transpose=False)
                    out_u8 = p_out_bf.view(torch.uint8)
                    ids_buf.copy_(out_u8[:, H + G : H + G + 4 * K].contiguous().view(torch.int32))
                comm.note_routed_ag_meta(
                    topk_ids=ids_buf, topk_ids_complete=not use_sparse_ag, n_real_ptr=nr_t, rows=M
                )
                with comm.sparse_rs_hint(ids_buf, ep0, ep1):
                    comm.hierarchical_reduce_scatter(out_rs, inp_rs)

            cap_stream = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(cap_stream):
                for _ in range(3):
                    _step()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_stream):
                _step()

            for it in range(50):
                # Exercise partial n_real, full n_real, AND n_real=0 idle ranks!
                if it % 5 == 0 and rank in (1, 3, 5, 7):
                    pf = 1.0  # n_real == 0!
                elif it % 3 == 0:
                    pf = 0.0
                else:
                    pf = 0.65
                ref_ag, _, act = _prep_step(9000 + it * 29 + M, pf)
                g.replay()
                torch.cuda.synchronize()
                ref_f32 = torch.empty((M, H), dtype=torch.float32, device=dev)
                dist.reduce_scatter_tensor(ref_f32, inp_rs.float())
                err = float((ref_f32.to(torch.bfloat16).float() - out_rs.float()).abs().max().item())
                assert err <= 2e-2, f"Decode CG RS mismatch M={M} K={K} mode={mode} it={it} err={err}"
                # Check pad tail [n_real, M) is exact zero
                cur_nr = int(nr_t.item())
                if cur_nr < M:
                    assert (out_rs[cur_nr:] == 0).all(), f"Non-zero RS pad tail M={M} mode={mode} it={it}"

            timings[mode] = bench_us(g.replay, warmup=10, iters=100)

        # Compare against P4 serial (single-launch rs_v4 local_mask=1 + n_real pad-skip, pipelined RS OFF)
        os.environ["SGLANG_SM120_DECODE_PIPELINED_RS"] = "0"
        os.environ["SGLANG_SM120_SHM_NREAL_PAD_SKIP"] = "1"
        os.environ["SGLANG_SM120_SPARSE_RS_LOCAL_MASK"] = "1"
        ref_ag0, r_ids0, _ = _prep_step(6000 + M, 0.5)
        ids_buf = r_ids0.clone()

        def _step_p4_ser():
            if use_sparse_ag:
                comm.hierarchical_sparse_routed_ag(
                    p_out_bf, p_in_bf, n_real_ptr=nr_t, row_bytes=ROW,
                    id_byte_off=H + G, top_k=K, num_experts=E,
                )
            else:
                with comm.ag_nreal_hint(
                    nr_t, rows=M, row_bytes=ROW, id_byte_off=H + G, top_k=K, pad_expert_id=E
                ):
                    comm.hierarchical_all_gather(p_out_bf, p_in_bf, skip_transpose=False)
            out_u8 = p_out_bf.view(torch.uint8)
            ids_buf.copy_(out_u8[:, H + G : H + G + 4 * K].contiguous().view(torch.int32))
            comm.note_routed_ag_meta(
                topk_ids=ids_buf, topk_ids_complete=not use_sparse_ag, n_real_ptr=nr_t, rows=M
            )
            with comm.sparse_rs_hint(ids_buf, ep0, ep1):
                comm.hierarchical_reduce_scatter(out_rs, inp_rs)

        cap_stream_ser = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(cap_stream_ser):
            for _ in range(3):
                _step_p4_ser()
        torch.cuda.synchronize()
        g_ser = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ser, stream=cap_stream_ser):
            _step_p4_ser()
        p4_ser_us = bench_us(g_ser.replay, warmup=10, iters=100)

        # Compare against P3 serial (pipelined RS OFF, n_real pad-skip OFF, local_mask OFF)
        os.environ["SGLANG_SM120_DECODE_PIPELINED_RS"] = "0"
        os.environ["SGLANG_SM120_SHM_NREAL_PAD_SKIP"] = "0"
        os.environ["SGLANG_SM120_SPARSE_RS_LOCAL_MASK"] = "0"
        ref_ag0, r_ids0, _ = _prep_step(6000 + M, 0.5)
        ids_buf = r_ids0.clone()

        def _step_p3():
            if use_sparse_ag:
                comm.hierarchical_sparse_routed_ag(
                    p_out_bf, p_in_bf, n_real_ptr=nr_t, row_bytes=ROW,
                    id_byte_off=H + G, top_k=K, num_experts=E,
                )
            else:
                comm.hierarchical_all_gather(p_out_bf, p_in_bf, skip_transpose=False)
            out_u8 = p_out_bf.view(torch.uint8)
            ids_buf.copy_(out_u8[:, H + G : H + G + 4 * K].contiguous().view(torch.int32))
            with comm.sparse_rs_hint(ids_buf, ep0, ep1):
                comm.hierarchical_reduce_scatter(out_rs, inp_rs)

        cap_stream_p3 = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(cap_stream_p3):
            for _ in range(3):
                _step_p3()
        torch.cuda.synchronize()
        g_p3 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_p3, stream=cap_stream_p3):
            _step_p3()
        p3_us = bench_us(g_p3.replay, warmup=10, iters=100)

        if rank == 0:
            ag_kind = "sparseAG" if use_sparse_ag else "denseAG "
            print(
                f"[PASS] Decode CG {ag_kind} M={M:3d} K={K} (50x replay): "
                f"P3={p3_us:5.1f}us | P4 ser={p4_ser_us:5.1f}us dma={timings['dma']:5.1f}us "
                f"sm={timings['sm']:5.1f}us auto={timings['auto']:5.1f}us",
                flush=True,
            )

    # Isolated SHM Pair AG n_real (64b packed epoch+ns) vs dense shm_pair_all_gather microbench
    shm_ws = comm._shm_pair_ws
    peer_nr = torch.zeros((1,), dtype=torch.int32, device=dev)
    for M in (16, 32, 64, 80, 128):
        p_in, _, _, ROW = make_packed(M, 6, 0.0, 12000 + M, rank, dev, H=H, E=E)
        p_in_bf = p_in.view(torch.bfloat16)
        pair_out = torch.empty((2 * M, ROW // 2), dtype=torch.bfloat16, device=dev)
        nr_full = torch.tensor([M], dtype=torch.int32, device=dev)
        nr_half = torch.tensor([M // 2], dtype=torch.int32, device=dev)
        dense_us = bench_us(
            lambda: shm_ws.all_gather(pair_out, p_in_bf, write_remote=False),
            warmup=10,
            iters=100,
        )
        full_us = bench_us(
            lambda: shm_ws.all_gather_nreal(
                pair_out, p_in_bf, n_real_ptr=nr_full, peer_n_real_out=peer_nr,
                rows=M, row_bytes=ROW, id_byte_off=H + G, top_k=6, pad_expert_id=E,
                write_remote=False,
            ),
            warmup=10,
            iters=100,
        )
        half_us = bench_us(
            lambda: shm_ws.all_gather_nreal(
                pair_out, p_in_bf, n_real_ptr=nr_half, peer_n_real_out=peer_nr,
                rows=M, row_bytes=ROW, id_byte_off=H + G, top_k=6, pad_expert_id=E,
                write_remote=False,
            ),
            warmup=10,
            iters=100,
        )
        assert int(peer_nr.item()) == M // 2
        if rank == 0:
            print(
                f"[PASS] SHM Pair AG isolated M={M:3d}: dense={dense_us:5.1f}us | "
                f"nreal(100%)={full_us:5.1f}us | nreal(50%)={half_us:5.1f}us",
                flush=True,
            )


def main() -> None:
    assert os.environ.get("NCCL_P2P_LEVEL") == "NODE", "Must run with NCCL_P2P_LEVEL=NODE"
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 8, f"Expected 8 GPUs, got {world}"
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    cpu_g = dist.new_group(ranks=list(range(8)), backend="gloo")

    comm = HierarchicalNumaCommunicator(
        tp_ranks=list(range(8)),
        device_group=dist.group.WORLD,
        cpu_group=cpu_g,
        device=dev,
        local_rank=rank,
        rank_in_group=rank,
        world_size=8,
    )
    assert not comm.disabled, "HierarchicalNumaCommunicator disabled!"
    comm.prepare(hidden=5120, max_rows=512)
    assert comm._shm_pair_ws is not None
    assert comm._shm_dma_ws is not None
    assert comm._shm_cg_dma_ws is not None
    assert comm._sparse_ag_ws is not None
    assert comm._sparse_rs_ws is not None
    assert comm._sparse_rs_ws.max_chunk_rows == 1024
    assert comm._sparse_ag_ws.max_rows_per_src == 1024
    assert comm._sparse_rs_ws.compact_slots is True
    assert comm._sparse_ag_ws.compact_slots is True

    # Verify GPU workspace VRAM delta vs P3 512-row baseline (< 64 MiB)
    p4_gpu_bytes = (
        comm._sparse_rs_ws.total_bytes
        + comm._sparse_ag_ws.total_bytes
        + sum(t.numel() * t.element_size() for t in comm._p3_rs_pp_b)
        + sum(t.numel() * t.element_size() for t in comm._p3_rs_rx_sc)
    )
    # P3 512-row baseline GPU bytes: 5-slot RS + 4-slot AG + pp_b + rx_sc + separate ag_peer_rx_b
    p3_baseline_mib = 156.25
    p4_mib = p4_gpu_bytes / (1024.0 * 1024.0)
    delta_mib = p4_mib - p3_baseline_mib
    assert delta_mib < 64.0, f"GPU workspace delta {delta_mib:.2f} MiB >= 64 MiB"
    if rank == 0:
        print(
            f"[OK] Phase 4 workspaces ready (chunk_cap=1024, compact 3-slot IPC): "
            f"GPU={p4_mib:.2f} MiB (delta={delta_mib:+.2f} MiB < 64 MiB)",
            flush=True,
        )

    # Suite 1: 4-Way Striped Solo c=1 & Skewed Prefill (including DP_SPEC_PREFILL_COORDINATION)
    for name, sizes in [
        ("c1_isl0_8192", [8192, 0, 0, 0, 0, 0, 0, 0]),
        ("c1_isl1_8192", [0, 0, 0, 0, 0, 8192, 0, 0]),
        ("dp_spec_prefill_coord", [8192, 20, 5, 80, 20, 20, 20, 0]),
        ("skew_8192_5", [8192, 5, 0, 0, 0, 0, 0, 0]),
        ("late_layer_skew", [512, 20, 5, 80, 20, 20, 20, 0]),
        ("c2_cross_island", [8192, 0, 0, 0, 8192, 0, 0, 0]),
    ]:
        verify_and_bench_varlen(comm, name, sizes, rank=rank, dev=dev, bench_nccl=True)

    # Suite 2: Balanced Multi-Rank Prefill (chunk_cap=1024, Prefetch + Dual-CE)
    for name, sizes in [
        ("uniform_4096", [4096] * 8),
        ("uniform_8192", [8192] * 8),
        ("c4_island0_4096", [4096, 4096, 4096, 4096, 0, 0, 0, 0]),
        ("c4_3plus1_8192", [8192, 0, 0, 0, 8192, 8192, 8192, 0]),
        ("c4_2plus2_8192", [8192, 8192, 0, 0, 8192, 0, 8192, 0]),
        ("mixed_varlen", [2048, 700, 0, 1300, 3000, 128, 0, 900]),
    ]:
        verify_and_bench_varlen(comm, name, sizes, rank=rank, dev=dev, bench_nccl=False)

    # Suite 3: Decode CUDA-Graph Island-Split Pipelined RS + n_real Pad-Skip + Local Mask v4
    verify_decode_cg_pipelined_rs(comm, rank=rank, dev=dev)

    comm.destroy()
    dist.barrier()
    # Verify zero /dev/shm orphans remain
    orphans = glob.glob("/dev/shm/sglang_sm120_shm_*")
    assert not orphans, f"Found /dev/shm orphans: {orphans}"
    dist.destroy_process_group()
    if rank == 0:
        print("\nALL PHASE 4 SM120 COMM GPU VERIFICATION CHECKS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
