"""Timing + correctness helpers for single-GPU kernel micro-benchmarks (MoE GEMM, attention, fused ops).

    import sys; sys.path.insert(0, '/workspace/chenxiang/DeepSeek_Agent/scripts/sglang_opt/microbench')
    from op_bench import bench, rel_err, report
    t_ref = bench(lambda: ref_op(x, w))           # microseconds, CUDA-graph replay by default
    t_new = bench(lambda: new_op(x, w))
    report('moe_up M=96', t_ref, t_new, rel_err(new_op(x, w), ref_op(x, w)))

Run single-GPU benchmarks with CUDA_VISIBLE_DEVICES=<one id> while you hold a GPU grant (agentctl.py gpu-acquire);
several benchmarks may run in parallel on different GPUs during one grant.

Real decode shapes of DeepSeek-V4.1-Flash-1017 under the baseline (TP8 + EP8, DSpark block 5 -> 6 tokens per request
per verify step): hidden 5120, moe_intermediate 2304, 384 routed experts (top-6) + 1 shared, 48 local experts per GPU,
40 layers, q_lora 1280, o_lora 1024, 64 heads x head_dim 512, index 32 heads x 128, top-512.
Verify-step token count M = 6 x batch (c1: 6, c16: 96, c128: up to 768). Expected tokens per local expert
~= M x 6 / 384 (c16: ~1.5) -> the grouped GEMM runs many experts at tiny M; time the real distribution
(draw expert ids with torch.randint or replay router logits) instead of a uniform large M.
"""
import torch


def bench(fn, iters=200, graph=True, warmup=5):
    torch.cuda.synchronize()
    if graph:
        inner = 10
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(inner):
                fn()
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
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / iters


def rel_err(a, b):
    a, b = a.float(), b.float()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


def report(name, t_ref, t_new, err=None):
    msg = f'{name:<40} ref {t_ref:9.2f} us  new {t_new:9.2f} us  speedup {t_ref / t_new:5.2f}x'
    if err is not None:
        msg += f'  max_rel_err {err:.2e}'
    print(msg)
    return msg
