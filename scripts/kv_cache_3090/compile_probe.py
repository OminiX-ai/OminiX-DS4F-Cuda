#!/usr/bin/env python3
"""Isolated StaticCache torch.compile experiment; bounded by runner timeout."""
import argparse,json,time,hashlib,traceback,gc
from pathlib import Path
import torch,transformers
from transformers import AutoModelForCausalLM,AutoTokenizer,StaticCache,DynamicCache
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True);a=p.parse_args()
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.36)
model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
ids=tok.encode('Review the schedule and record the source. '*100,add_special_tokens=False)[:512]
x=torch.tensor(ids,device='cuda')[None];one=torch.tensor([[tok.encode('The',add_special_tokens=False)[0]]],device='cuda')
report={'torch':torch.__version__,'transformers':transformers.__version__,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rows':[]}
def save():Path(a.output).write_text(json.dumps(report,indent=2)+'\n')
@torch.inference_mode()
def main():
    compiled=torch.compile(model.forward,fullgraph=False,mode='default')
    for mode in ['dynamic','static','compiled']:
        cache=DynamicCache(config=model.config) if mode=='dynamic' else StaticCache(config=model.config,max_cache_len=768)
        r=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1);del r
        fn=compiled if mode=='compiled' else model.forward
        samples=[];compile_first=None;last=None
        torch.cuda.reset_peak_memory_stats()
        for step in range(132):
            pos=torch.tensor([len(ids)+step],device='cuda');torch.cuda.synchronize();t=time.perf_counter()
            r=fn(input_ids=one,past_key_values=cache,cache_position=pos,position_ids=pos[None],use_cache=True,logits_to_keep=1)
            torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
            if step==0:compile_first=ms
            if step>=4:samples.append(ms)
            last=r.logits[0,-1].float().cpu();del r
        if mode=='dynamic':reference=last.log_softmax(-1)
        lp=last.log_softmax(-1)
        report['rows'].append({'mode':mode,'input_tokens':len(ids),'warmup_steps':4,'measured_steps':128,'first_step_ms':compile_first,'step_ms':samples,'last_kl':float((reference.exp()*(reference-lp)).sum()),'peak_allocated':torch.cuda.max_memory_allocated()});save();print(mode+' done',flush=True)
        del cache,last;gc.collect();torch.cuda.empty_cache()
    # Attribute cache allocation/copy operations separately from timing.
    for mode in ['dynamic','static']:
        c=DynamicCache(config=model.config) if mode=='dynamic' else StaticCache(config=model.config,max_cache_len=768)
        model(input_ids=x,past_key_values=c,use_cache=True,logits_to_keep=1)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            for step in range(8):
                pos=torch.tensor([len(ids)+step],device='cuda');model(input_ids=one,past_key_values=c,cache_position=pos,position_ids=pos[None],use_cache=True,logits_to_keep=1)
        report['profile_'+mode]=prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=18)
        del c;gc.collect();torch.cuda.empty_cache();save()
try:main()
except Exception:report['error']=traceback.format_exc();save();raise
