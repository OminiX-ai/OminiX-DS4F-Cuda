#!/usr/bin/env python3
"""Single-GPU causal KV experiments. No server changes or model downloads.

Tested API: torch 2.8.0, transformers 4.56.1, Qwen3 dense GQA.
Not a CacheBlend implementation or a DeepSeek hybrid-cache implementation.
"""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='Existing local HF model directory')
    p.add_argument('--output', required=True)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--prefix', type=int, default=128)
    p.add_argument('--block', type=int, default=384)
    p.add_argument('--query', type=int, default=24)
    p.add_argument('--seed', type=int, default=17)
    args = p.parse_args()
    if min(args.prefix, args.block, args.query, args.repeats) < 1:
        p.error('lengths and repeats must be positive')
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU results must not be reported as 3090 results')
    free, total = torch.cuda.mem_get_info()
    if free < 8.4 * 1024**3:
        raise RuntimeError(f'Insufficient free memory for this 4B BF16 probe: {free / 1024**3:.2f} GiB')
    torch.cuda.set_per_process_memory_fraction(0.35)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().to('cuda:0')

    def tokens(text, n):
        ids = tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor((ids * (n // len(ids) + 1))[:n], device='cuda')[None]

    a = tokens('The project code is ORANGE. Revenue increased by twenty percent. ', args.prefix)
    c = tokens('The project code is PURPLE. Revenue decreased by forty percent. ', args.prefix)
    b = tokens('The report describes the project. Use the preceding instructions and facts to interpret this document. Costs and revenue are recorded for every quarter. ', args.block)
    q = tokens('Summarize the project code and the revenue change in the preceding report. The project code is', args.query)
    ab = torch.cat((a, b), 1)
    cb = torch.cat((c, b), 1)

    def pairs(cache):
        return cache.to_legacy_cache()

    def rebuild(xs):
        # Clone because DynamicCache appends in-place; each trial must start clean.
        return DynamicCache.from_legacy_cache(tuple((k.clone(), v.clone()) for k, v in xs))

    def forward(ids, cache=None, logits=1):
        return model(input_ids=ids, past_key_values=cache, use_cache=True,
                     logits_to_keep=logits)

    def cache_bytes(xs):
        return sum(t.numel() * t.element_size() for layer in xs for t in layer)

    def errors(reference, actual):
        ref, got = reference.float(), actual.float()
        lp, lq = ref.log_softmax(-1), got.log_softmax(-1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        return {'logit_max_abs': (ref-got).abs().max().item(),
                'logit_mean_abs': (ref-got).abs().mean().item(),
                'kl_ref_to_test_mean': kl.mean().item(),
                'top1_agreement': (ref.argmax(-1)==got.argmax(-1)).float().mean().item()}

    def layer_errors(ref, actual, start, end):
        out = []
        for i, ((rk, rv), (k, v)) in enumerate(zip(ref, actual)):
            item = {'layer': i}
            for name, x, y in [('k', rk, k), ('v', rv, v)]:
                x, y = x[..., start:end, :].float(), y[..., start:end, :].float()
                item[name+'_relative_l2'] = ((x-y).norm() / x.norm().clamp_min(1e-12)).item()
            out.append(item)
        return out

    def fake_quant(xs):
        # Symmetric INT8 per layer, K/V, batch and KV head; scales span S,D.
        result = []
        for layer in xs:
            result.append(tuple((t.float() / (scale := t.float().abs().amax(
                dim=(-2, -1), keepdim=True).clamp_min(1e-12) / 127)).round().clamp(
                    -127, 127).mul(scale).to(t.dtype) for t in layer))
        return tuple(result)

    @torch.inference_mode()
    def run():
        forward(q)  # warm up kernels
        old = pairs(forward(ab).past_key_values)
        new = pairs(forward(cb).past_key_values)
        prefix_a = pairs(forward(a).past_key_values)
        prefix_c = pairs(forward(c).past_key_values)
        reference = forward(torch.cat((cb, q), 1), logits=args.query).logits.detach()
        same_reference = forward(torch.cat((ab, q), 1), logits=args.query).logits.detach()
        quantized = fake_quant(new)
        rows = []

        def execute(kind, replay=0):
            if kind == 'full_recompute':
                return forward(torch.cat((cb, q), 1), logits=args.query)
            if kind == 'exact_prefix':
                return forward(torch.cat((b, q), 1), rebuild(prefix_c), args.query)
            if kind == 'same_context_reuse':
                return forward(q, rebuild(old), args.query)
            if kind == 'exact_full_context_reuse':
                return forward(q, rebuild(new), args.query)
            if kind == 'kv_int8_roundtrip':
                return forward(q, rebuild(quantized), args.query)
            # C is an exact prefix cached before this request, same as exact_prefix.
            repaired = rebuild(prefix_c)
            if replay:
                repaired = forward(b[:, :replay], repaired).past_key_values
            if replay < args.block:
                repaired = DynamicCache.from_legacy_cache(tuple(
                    (torch.cat((k, ok[..., args.prefix+replay:, :]), -2),
                     torch.cat((v, ov[..., args.prefix+replay:, :]), -2))
                    for (k, v), (ok, ov) in zip(pairs(repaired), old)))
            return forward(q, repaired, args.query)

        experiments = [('full_recompute', 0), ('exact_prefix', 0), ('exact_full_context_reuse', 0),
                       ('same_context_reuse', 0), ('kv_int8_roundtrip', 0)]
        experiments += [('boundary_replay', r) for r in sorted(
            {0, *[r for r in [32,64,128,256] if r < args.block], args.block})]
        # Warm each path once; randomize measured order to reduce time drift.
        import random
        for kind, replay in experiments:
            execute(kind, replay)
        timings = {f'{k}:{r}': [] for k, r in experiments}
        rng = random.Random(args.seed)
        for _ in range(args.repeats):
            order = experiments.copy()
            rng.shuffle(order)
            for kind, replay in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = execute(kind, replay)
                torch.cuda.synchronize()
                timings[f'{kind}:{replay}'].append((time.perf_counter()-start)*1000)
                del result
        for kind, replay in experiments:
            result = execute(kind, replay)
            target = same_reference if kind == 'same_context_reuse' else reference
            row = {'experiment':kind, 'replay_tokens':replay,
                   'ms_samples':timings[f'{kind}:{replay}'],
                   **errors(target, result.logits),
                   'block_kv_error':layer_errors(old if kind=='same_context_reuse' else new,
                       pairs(result.past_key_values), args.prefix, args.prefix+args.block)}
            row['median_ms'] = statistics.median(row['ms_samples'])
            if kind == 'boundary_replay':
                control_cache = rebuild(prefix_c)
                if replay:
                    control_cache = forward(b[:, :replay], control_cache).past_key_values
                if replay < args.block:
                    control_cache = forward(b[:, replay:], control_cache).past_key_values
                control = forward(q, control_cache, args.query)
                row['matched_control_error'] = errors(control.logits, result.logits)
                del control, control_cache
            elif kind == 'kv_int8_roundtrip':
                control = forward(q, rebuild(new), args.query)
                row['matched_control_error'] = errors(control.logits, result.logits)
                del control
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='block_kv_error'}), flush=True)
            del result
        # KV growth: actual tensors, not allocator reservations.
        growth=[]
        for n in [128,256,512,1024]:
            result=forward(tokens('A cache stores the keys and values of previous tokens. ',n))
            growth.append({'tokens':n, 'kv_tensor_bytes':cache_bytes(pairs(result.past_key_values))})
            del result
        # Fixed continuation isolates reuse from generation divergence.
        decode = {}
        decode_logits = {}
        for cached in [False, True]:
            samples=[]
            for rep in range(4):
                cache=rebuild(new) if cached else None
                outputs=[]
                torch.cuda.synchronize()
                start=time.perf_counter()
                for step in range(min(16,args.query)):
                    if cached:
                        result=forward(q[:,step:step+1],cache)
                        cache=result.past_key_values
                    else:
                        result=model(input_ids=torch.cat((cb,q[:,:step+1]),1),
                            use_cache=False,logits_to_keep=1)
                    outputs.append(result.logits.detach())
                torch.cuda.synchronize()
                elapsed=(time.perf_counter()-start)*1000
                if rep: samples.append(elapsed)
                decode_logits[cached]=torch.cat(outputs,1)
                del result,outputs,cache
            decode['cached' if cached else 'uncached']={'ms_samples':samples,
                'median_ms':statistics.median(samples),'tokens':min(16,args.query)}
        decode['error']=errors(decode_logits[False],decode_logits[True])
        report={'schema':1, 'kind':'real_gpu_mechanism_probe',
                'timestamp_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
                'gpu':torch.cuda.get_device_name(), 'compute_capability':torch.cuda.get_device_capability(),
                'torch':torch.__version__, 'transformers':transformers.__version__,
                'python':platform.python_version(), 'cuda_runtime':torch.version.cuda,
                'model_name':Path(args.model).name,
                'config_sha256':hashlib.sha256((Path(args.model)/'config.json').read_bytes()).hexdigest(),
                'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'token_ids':{'A':a.tolist(),'C':c.tolist(),'B':b.tolist(),'Q':q.tolist()},
                'settings':{k:v for k,v in vars(args).items() if k not in ['model','output']},
                'free_bytes_before_load':free, 'total_bytes':total,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'cache_growth':growth, 'experiments':rows, 'decode':decode,
                'limitations':['shared GPU; timings exploratory',
                    'fixed teacher-forced synthetic text; no agent quality evaluation',
                    'INT8 roundtrip remains BF16 storage; not native quantized cache performance',
                    'reuse excludes offline cache construction; includes cloning/splicing',
                    'Qwen3 dense GQA does not establish DeepSeek hybrid/MoE correctness']}
        path=Path(args.output)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    run()


if __name__ == '__main__':
    main()
