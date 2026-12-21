#!/usr/bin/env python3
"""8-GPU all-reduce latency on the real DeepSeek-V4.1-Flash message sizes (hidden 5120, bf16 -> 10 KiB per token).

Compares NCCL (torch.distributed, same NCCL env as the engine) with an optional custom implementation, eager and
inside CUDA graphs, and checks the custom result against NCCL. Needs the 8 GPUs (hold a grant: agentctl.py gpu-acquire).

  sglang/.venv/bin/python allreduce_bench.py [--tokens 1,6,12,24,48,96,192,384,768] [--impl my_ar.py:make]
                                             [--iters 200] [--out result.json] [--no-graph]

Decode message = tokens x 5120 x 2 B. With DSpark (6 tokens/request): c1 -> 6 tokens (60 KiB), c16 -> 96 tokens (~0.94 MiB).
Custom implementation contract (file:factory):
  factory(rank, world_size, group, device, max_bytes) -> obj with obj.all_reduce(t: Tensor) -> Tensor
  (out-of-place sum over ranks, same shape/dtype; must be CUDA-graph capturable unless --no-graph).
"""
import argparse, importlib.util, json, os, socket, sys, time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HIDDEN = 5120


def load_impl(spec):
    path, fn = spec.rsplit(':', 1)
    m = importlib.util.spec_from_file_location('custom_ar', path)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    return getattr(mod, fn)


def timed(fn, iters, graph):
    torch.cuda.synchronize()
    if graph:
        inner = 10
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(inner):
                fn()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        reps = max(1, iters // inner)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000 / (reps * inner)
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / iters


def worker(rank, world, port, a, q):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dev = torch.device('cuda', rank)
    dist.init_process_group('nccl', rank=rank, world_size=world, device_id=dev)
    group = dist.group.WORLD
    tokens = [int(x) for x in a.tokens.split(',')]
    max_bytes = max(tokens) * HIDDEN * 2
    impl = load_impl(a.impl)(rank, world, group, dev, max_bytes) if a.impl else None
    rows = []
    for n in tokens:
        x = torch.randn(n, HIDDEN, device=dev, dtype=torch.bfloat16) * (rank + 1)
        y = torch.empty_like(x)

        def nccl():
            y.copy_(x)
            dist.all_reduce(y, group=group)
        row = {'tokens': n, 'bytes': n * HIDDEN * 2}
        for graph in ([False] if a.no_graph else [False, True]):
            tag = 'graph' if graph else 'eager'
            row[f'nccl_{tag}_us'] = timed(nccl, a.iters, graph)
            if impl is not None:
                out = {}

                def cust():
                    out['r'] = impl.all_reduce(x)
                row[f'custom_{tag}_us'] = timed(cust, a.iters, graph)
        if impl is not None:
            ref = x.clone()
            dist.all_reduce(ref, group=group)
            got = impl.all_reduce(x)
            torch.cuda.synchronize()
            row['custom_max_rel_err'] = ((got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-6)).item()
        # report the slowest rank (what a TP layer waits for)
        t = torch.tensor([v for k, v in sorted(row.items()) if k.endswith('_us') or k.endswith('_err')], device=dev,
                         dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
        keys = [k for k in sorted(row) if k.endswith('_us') or k.endswith('_err')]
        row.update({k: round(v, 4) for k, v in zip(keys, t.tolist())})
        rows.append(row)
    if rank == 0:
        q.put(rows)
    dist.barrier()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tokens', default='1,6,12,24,48,96,192,384,768')
    ap.add_argument('--impl', help='path.py:factory of a custom all-reduce')
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--world', type=int, default=torch.cuda.device_count())
    ap.add_argument('--no-graph', action='store_true')
    ap.add_argument('--out')
    a = ap.parse_args()
    # same NCCL environment as the baseline engine (common.BASELINE_ENV)
    os.environ.setdefault('NCCL_P2P_LEVEL', 'NODE')
    os.environ.setdefault('NCCL_IB_DISABLE', '1')
    os.environ.pop('NCCL_IB_HCA', None)
    os.environ.setdefault('NCCL_MIN_NCHANNELS', '16')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    t0 = time.time()
    mp.spawn(worker, args=(a.world, port, a, q), nprocs=a.world, join=True)
    rows = q.get()
    cols = [k for k in rows[0] if k not in ('tokens', 'bytes')]
    print(f"{'tokens':>7} {'KiB':>8} " + ' '.join(f'{c:>20}' for c in cols))
    for r in rows:
        print(f"{r['tokens']:>7} {r['bytes'] / 1024:>8.1f} " + ' '.join(f'{r[c]:>20}' for c in cols))
    print(f'({a.world} GPUs, slowest rank, {time.time() - t0:.0f} s)')
    if a.out:
        with open(a.out, 'w') as f:
            json.dump({'world': a.world, 'env': {k: v for k, v in os.environ.items() if k.startswith('NCCL')},
                       'rows': rows}, f, indent=1)


if __name__ == '__main__':
    main()
