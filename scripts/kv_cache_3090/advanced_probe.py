#!/usr/bin/env python3
"""Diagnostic selective KV replacement and quantization; NOT CacheBlend.

Oracle strategies require full correct KV and cannot establish speedups.
No downloads, server mutations or custom attention kernels.
"""
import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.repeats<1: p.error('repeats must be positive')
    import torch
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
    torch.set_num_threads(4)
    torch.manual_seed(17)
    free,total=torch.cuda.mem_get_info()
    if free<8.4*1024**3: raise RuntimeError('Need at least 8.4 GiB free GPU memory')
    torch.cuda.set_per_process_memory_fraction(.35)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    report={'kind':'advanced_diagnostic_probe','gpu':torch.cuda.get_device_name(),
        'torch':torch.__version__,'transformers':transformers.__version__,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'config_sha256':hashlib.sha256((Path(args.model)/'config.json').read_bytes()).hexdigest(),
        'settings':{'prefix':128,'block':384,'query':24,'block_size':32,'repeats':args.repeats},
        'cases':[], 'limitations':['six synthetic teacher-forced cases; no task accuracy',
        'oracle replacement needs full correct cache and is NOT a deployable speedup',
        'quantized storage is restored to BF16 before attention; no native quantized kernel',
        'shared RTX3090; no DeepSeek hybrid or multi-GPU claims']}

    def ids(text,n):
        x=tok.encode(text,add_special_tokens=False)
        return torch.tensor((x*(n//len(x)+1))[:n],device='cuda')[None]
    def legacy(c): return c.to_legacy_cache()
    def cache(xs): return DynamicCache.from_legacy_cache(tuple((k.clone(),v.clone()) for k,v in xs))
    def f(x,c=None,n=1): return model(input_ids=x,past_key_values=c,use_cache=True,logits_to_keep=n)
    def size(xs): return sum(t.numel()*t.element_size() for pair in xs for t in pair)
    def metric(ref,got):
        x,y=ref.float(),got.float()
        lp,lq=x.log_softmax(-1),y.log_softmax(-1)
        return {'kl':(lp.exp()*(lp-lq)).sum(-1).mean().item(),
            'top1_agreement':(x.argmax(-1)==y.argmax(-1)).float().mean().item(),
            'max_abs':(x-y).abs().max().item()}

    def roundtrip(xs,bits,granularity):
        limit=2**(bits-1)-1
        packed=[]
        for pair in xs:
            pair_out=[]
            for t in pair:
                dims=(-1,) if granularity=='token' else (-2,-1)
                scale=t.float().abs().amax(dims,keepdim=True).clamp_min(1e-12)/limit
                values=(t.float()/scale).round().clamp(-limit,limit).to(torch.int8)
                pair_out.append((values,scale))
            packed.append(pair_out)
        actual_bytes=sum(v.numel()*v.element_size()+s.numel()*s.element_size()
            for pair in packed for v,s in pair)
        restored=tuple(tuple((v.float()*s).to(torch.bfloat16) for v,s in pair) for pair in packed)
        return restored,actual_bytes

    themes=[('layout','Use a compact blue theme. Put the title on the left.',
        'Use a spacious orange theme. Put the title on the right.',
        'The presentation includes a title, evidence, conclusions, and references.',
        'Describe the required theme and the title position. The layout should'),
        ('research','Study Alpha. The treatment improved recovery. Use the latest evidence.',
        'Study Beta. The treatment reduced recovery. Distinguish evidence from speculation.',
        'The study contains methods, outcomes, limitations, and a discussion of the prior evidence.',
        'State the study name and the direction of the reported treatment effect. The evidence'),
        ('finance','Company Alpha. Revenue is 120 million dollars. Costs are 80 million dollars.',
        'Company Beta. Revenue is 70 million dollars. Costs are 95 million dollars.',
        'The financial report lists revenue, operating costs, cash flows and quarterly comparisons.',
        'Identify the company and compare revenue with costs. The financial report shows')]
    strategies=['exact_cache','stale','replay128','oracle_blocks64','oracle_blocks128',
        'oracle_blocks256','oracle_random128','oracle_first128','oracle_last128','oracle_layers12',
        'int8_head','int8_token','int4_token_roundtrip','replay128_int8_token',
        'oracle128_int8_token']

    @torch.inference_mode()
    def run():
        for theme,old_text,new_text,doc,question in themes:
            for variant in range(2):
                # Reversing roles gives a second semantic context change, not a new timing seed.
                a=ids(old_text if variant==0 else new_text,128)
                c=ids(new_text if variant==0 else old_text,128)
                b=ids(doc+(' Report section: verified observations.' if variant else ''),384)
                q=ids(question,24)
                pa=legacy(f(a).past_key_values)
                pc=legacy(f(c).past_key_values)
                old=legacy(f(b,cache(pa)).past_key_values)
                new=legacy(f(b,cache(pc)).past_key_values)
                ref=f(q,cache(new),24).logits.detach()
                del pa
                case={'id':f'{theme}_{variant}', 'token_ids':{'A':a.tolist(),'C':c.tolist(),
                    'B':b.tolist(),'Q':q.tolist()},'bf16_cache_bytes':size(new),'rows':[]}
                # Equal weight to normalized K and V error in each layer.
                scores=torch.zeros(384,device='cuda')
                layers=[]
                for pair_o,pair_n in zip(old,new):
                    layer_score=0
                    for o,n in zip(pair_o,pair_n):
                        o,n=o[...,128:,:].float(),n[...,128:,:].float()
                        e=(o-n).square().mean((0,1,3))/n.square().mean().clamp_min(1e-12)
                        scores+=e
                        layer_score+=e.mean().item()
                    layers.append(layer_score)
                ranked_blocks=scores.reshape(12,32).mean(1).argsort(descending=True).tolist()
                ranked_layers=sorted(range(len(layers)),key=lambda i:layers[i],reverse=True)
                rng=random.Random(17+variant)
                random_blocks=rng.sample(range(12),4)
                case['oracle_ranked_blocks']=ranked_blocks
                case['oracle_ranked_layers']=ranked_layers

                def build(name):
                    packed_bytes=None
                    if name=='exact_cache' or name.startswith('int'):
                        xs=new
                    elif name.startswith('replay128'):
                        prefix=legacy(f(b[:,:128],cache(pc)).past_key_values)
                        xs=tuple((torch.cat((k,ok[...,256:,:]),-2),
                            torch.cat((v,ov[...,256:,:]),-2))
                            for (k,v),(ok,ov) in zip(prefix,old))
                    else:
                        xs=tuple((torch.cat((pk,ok[...,128:,:]),-2),
                            torch.cat((pv,ov[...,128:,:]),-2))
                            for (pk,pv),(ok,ov) in zip(pc,old))
                        if name.startswith('oracle'):
                            if name=='oracle_layers12':
                                xs=tuple(new[i] if i in ranked_layers[:12] else pair
                                    for i,pair in enumerate(xs))
                            else:
                                blocks=(random_blocks if name=='oracle_random128' else
                                    list(range(4)) if name=='oracle_first128' else
                                    list(range(8,12)) if name=='oracle_last128' else
                                    ranked_blocks[:2] if name=='oracle_blocks64' else
                                    ranked_blocks[:8] if name=='oracle_blocks256' else ranked_blocks[:4])
                                positions=torch.tensor([128+32*j+t for j in blocks for t in range(32)],device='cuda')
                                for pair,n_pair in zip(xs,new):
                                    for t,nt in zip(pair,n_pair): t.index_copy_(-2,positions,nt.index_select(-2,positions))
                    if 'int8' in name or 'int4' in name:
                        xs,packed_bytes=roundtrip(xs,4 if 'int4' in name else 8,
                            'head' if name=='int8_head' else 'token')
                    return xs,packed_bytes

                def execute(name):
                    xs,packed_bytes=build(name)
                    result=f(q,cache(xs),24)
                    return result.logits,packed_bytes

                for name in strategies: execute(name)
                times={name:[] for name in strategies}
                for _ in range(args.repeats):
                    order=strategies.copy(); rng.shuffle(order)
                    for name in order:
                        torch.cuda.synchronize(); start=time.perf_counter()
                        logits,_=execute(name)
                        torch.cuda.synchronize()
                        times[name].append((time.perf_counter()-start)*1000)
                        del logits
                for name in strategies:
                    logits,packed_bytes=execute(name)
                    row={'strategy':name,**metric(ref,logits),'median_ms':statistics.median(times[name]),
                        'ms_samples':times[name],'diagnostic_oracle':name.startswith('oracle'),
                        'packed_storage_bytes':packed_bytes,
                        'timing_scope':'build/restore/clone + Q forward; excludes old/new precompute and oracle ranking'}
                    case['rows'].append(row)
                    del logits
                assert next(r for r in case['rows'] if r['strategy']=='exact_cache')['max_abs']==0
                report['cases'].append(case)
                report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
                output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
                print(json.dumps({'case':case['id'],'results':[{k:r[k] for k in
                    ['strategy','kl','top1_agreement','median_ms']} for r in case['rows']]}),flush=True)
                del old,new,pc,ref
    run()


if __name__=='__main__': main()
