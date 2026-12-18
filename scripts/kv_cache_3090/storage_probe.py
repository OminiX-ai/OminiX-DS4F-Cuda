#!/usr/bin/env python3
"""Single GPU cache storage/eviction research prototypes; no external packages."""
import argparse,json,time,statistics,hashlib,gc,random,os,traceback
from pathlib import Path
import torch,transformers
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache,StaticCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=5);p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(47)
assert torch.cuda.mem_get_info()[0]>8.4*2**30,'insufficient free GPU memory'
torch.cuda.set_per_process_memory_fraction(.36)
tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
queries={}
for i,l in enumerate(model.model.layers):
    l.self_attn.q_norm.register_forward_hook(lambda m,ins,out,i=i: queries.__setitem__(i,out[:,-16:].transpose(1,2).clone()))

def pack(x,bits):
    scale=x.float().abs().amax(-1,keepdim=True).clamp_min(1e-8)/(127 if bits==8 else 7)
    q=(x.float()/scale).round().clamp(-127 if bits==8 else -7,127 if bits==8 else 7).to(torch.int8)
    if bits==4:
        u=(q+8).to(torch.uint8);q=u[...,::2]|(u[...,1::2]<<4)
    return q,scale

def unpack(q,s,bits):
    if bits==4:q=torch.stack(((q&15).to(torch.int16)-8,(q>>4).to(torch.int16)-8),-1).flatten(-2)
    return (q.float()*s).to(torch.bfloat16)

class ResearchCache(DynamicCache):
    def __init__(self,mode,budget=256):
        super().__init__();self.mode=mode;self.budget=budget;self.state={};self.positions={};self.scores={};self.ops_ms=0
    def get_seq_length(self,layer_idx=0):
        if layer_idx not in self.positions:return 0
        return int(self.positions[layer_idx][-1])+1
    def get_mask_sizes(self,cache_position,layer_idx):
        return (len(self.positions.get(layer_idx,[]))+len(cache_position),0)
    def storage_bytes(self):
        def size(x):
            if torch.is_tensor(x):return x.numel()*x.element_size()
            return sum(size(t) for t in x)
        return sum(size(x) for x in self.state.values())+sum(size(x) for x in self.positions.values())+sum(size(x) for x in self.scores.values())
    def update(self,k,v,idx,kw=None):
        pos=kw['cache_position'];old=self.state.get(idx);oldpos=self.positions.get(idx)
        if old is not None:
            if self.mode.startswith('int'):
                bits=int(self.mode[3:]);ok,ov=(unpack(*z,bits) for z in old)
            else:ok,ov=old
            k=torch.cat((ok,k),-2);v=torch.cat((ov,v),-2);pos=torch.cat((oldpos,pos))
        n=k.shape[-2]
        if self.mode.startswith('int'):
            bits=int(self.mode[3:]);self.state[idx]=(pack(k,bits),pack(v,bits));self.positions[idx]=pos
        else:
            score=None
            if self.mode=='h2o' or (self.mode=='snap' and old is None):
                q=queries[idx];cos=kw['cos'][:,-q.shape[-2]:].unsqueeze(1);sin=kw['sin'][:,-q.shape[-2]:].unsqueeze(1)
                q=q*cos+rotate_half(q)*sin
                kk=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
                weights=torch.matmul(q.float(),kk.float().transpose(-1,-2))/(k.shape[-1]**.5)
                qp=kw['cache_position'][-q.shape[-2]:]
                weights.masked_fill_(pos[None,:]>qp[:,None],float('-inf'))
                score=weights.softmax(-1).mean((0,1,2))
                if self.mode=='h2o' and idx in self.scores:
                    score[:len(self.scores[idx])]+=self.scores[idx]
            b=min(self.budget,n)
            if self.mode=='snap' and old is not None:sel=torch.arange(n,device=k.device)
            elif self.mode=='full' or n<=b:sel=torch.arange(n,device=k.device)
            elif self.mode=='recent':sel=torch.arange(n-b,n,device=k.device)
            elif self.mode=='sink':sel=torch.cat((torch.arange(4,device=k.device),torch.arange(n-(b-4),n,device=k.device)))
            elif self.mode=='random':
                gen=torch.Generator(device=k.device).manual_seed(47+idx+n)
                sel=torch.randperm(n,device=k.device,generator=gen)[:b].sort().values
            else:
                recent=min(32,b//4);sel=torch.cat((score[:n-recent].topk(b-recent).indices,torch.arange(n-recent,n,device=k.device))).sort().values
            self.state[idx]=(k.index_select(-2,sel).contiguous(),v.index_select(-2,sel).contiguous());self.positions[idx]=pos[sel]
            if self.mode=='h2o':self.scores[idx]=score[sel]
        return k,v  # eviction applies to subsequent forwards, current forward remains causal

def tensor(x):return torch.tensor(x,device='cuda')[None]
def forward(ids,c,start):
    pos=torch.arange(start,start+ids.shape[1],device='cuda');kw={}
    if isinstance(c,ResearchCache) or getattr(c,'force_explicit',False):
        old=c.positions.get(0,torch.empty(0,device='cuda',dtype=torch.long)) if isinstance(c,ResearchCache) else torch.arange(start,device='cuda')
        keys=torch.cat((old,pos))
        mask=torch.zeros((1,1,len(pos),len(keys)),device='cuda',dtype=torch.bfloat16)
        mask.masked_fill_(keys[None,:]>pos[:,None],torch.finfo(torch.bfloat16).min)
        kw['attention_mask']={'full_attention':mask}
    return model(input_ids=ids,past_key_values=c,cache_position=pos,position_ids=pos[None],use_cache=True,logits_to_keep=1,**kw)
def fresh(mode,cap,budget):
    if mode=='explicit':
        c=DynamicCache(config=model.config);c.force_explicit=True;return c
    if mode=='dynamic':return DynamicCache(config=model.config)
    if mode.startswith('static'):return StaticCache(config=model.config,max_cache_len=cap*(2 if mode=='static2x' else 1))
    return ResearchCache(mode,budget)
def bytes_cache(c):
    if isinstance(c,ResearchCache):return c.storage_bytes()
    return sum(t.numel()*t.element_size() for l in c.layers for t in (l.keys,l.values) if t is not None)
def sync():torch.cuda.synchronize()
def release():queries.clear();gc.collect();torch.cuda.empty_cache()
report={'date':'2026-12-07','pid':os.getpid(),'torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'config_sha256':hashlib.sha256((Path(a.model)/'config.json').read_bytes()).hexdigest(),'tokenizer_sha256':hashlib.sha256((Path(a.model)/'tokenizer.json').read_bytes()).hexdigest(),'rows':[],'errors':[],'controls':{},'notes':['Research prototypes; shared GPU; no production SLA or DeepSeek extrapolation','INT caches repack full history per layer per step; no fused quantized attention','snap uses last 16 queries, shared per-layer token selection, no pooling; not full SnapKV reproduction','h2o uses per-layer aggregated cumulative attention; not original per-head H2O','sink retains original RoPE positions; not full StreamingLLM reproduction','selection scores and masks explicitly computed and included in runtime','QA: compress before final 48 prompt tokens, so query must read compressed history; streaming uses 128-token ingestion chunks','All methods include identical last-16-query capture hooks; full baseline remains SDPA']}
if a.resume:
    prior=json.loads(Path(a.output).read_text());prior.setdefault('attempts',[]).append({'fatal':prior.pop('fatal',None),'errors':prior['errors'],'script_sha256':prior['script_sha256']});prior['errors']=[];prior['script_sha256']=report['script_sha256'];report=prior
def save():Path(a.output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
def prompt(n,where=0,code='7319'):
    filler=('Project note: review the schedule, check the source and keep unrelated records separate. ')
    block=tok.encode(filler,add_special_tokens=False)
    body=(block*(n//len(block)+1))[:max(0,n-100)]
    fact=tok.encode(' The secret access code for Project Cedar is '+code+'. ',add_special_tokens=False)
    at=int(len(body)*where);body=body[:at]+fact+body[at:]
    prefix=tok.encode('<|im_start|>system\nUse only supplied records. Answer with the code only.<|im_end|>\n<|im_start|>user\n',add_special_tokens=False)
    suffix=tok.encode('\nWhat is the secret access code for Project Cedar?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)
    return prefix+body+suffix

@torch.inference_mode()
def trial(ids,mode,budget,steps,stream=False,qa=False):
    c=fresh(mode,len(ids)+steps+1,budget);x=tensor(ids);sync();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated();t=time.perf_counter()
    if stream:
        for start in range(0,len(ids),128):r=forward(x[:,start:start+128],c,start)
    elif qa:
        split=len(ids)-48
        r=forward(x[:,:split],c,0);del r
        r=forward(x[:,split:],c,split)
    else:r=forward(x,c,0)
    sync();prefill=(time.perf_counter()-t)*1000
    first=r.logits[0,-1].float().log_softmax(-1).cpu();cachebytes=bytes_cache(c);resident=torch.cuda.memory_allocated()-base
    nxt=r.logits[:,-1].argmax(-1);del r
    generated=[];lat=[];end={tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')};stopped=False
    fixed=tok.encode(' Keep checking the source records.',add_special_tokens=False)
    for step in range(steps):
        value=nxt.item()
        if qa and value in end:stopped=True;break
        generated.append(value)
        inp=nxt[:,None] if qa else tensor([fixed[step%len(fixed)]])
        sync();t=time.perf_counter();r=forward(inp,c,len(ids)+step);sync();lat.append((time.perf_counter()-t)*1000)
        nxt=r.logits[:,-1].argmax(-1);del r
    result={'mode':mode,'budget':budget,'input_tokens':len(ids),'steps':len(lat),'stream':stream,'prefill_ms':prefill,'decode_ms':sum(lat),'tpot_ms':statistics.mean(lat) if lat else 0,'cache_bytes_after_prefill':cachebytes,'cache_bytes_final':bytes_cache(c),'resident_delta_bytes':resident,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'answer':tok.decode(generated,skip_special_tokens=True).strip() if qa else None,'eos':stopped,'log_probs':first}
    del c,x,nxt;release();return result

@torch.inference_mode()
def main():
    # Packing and exact-cache/mask controls independent of performance scores.
    x=torch.randn(1,8,17,128,device='cuda',dtype=torch.bfloat16)
    for b in [8,4]:
        q,s=pack(x,b);y=unpack(q,s,b);assert y.shape==x.shape
        report['controls']['int'+str(b)]={'packed_bytes':q.numel()*q.element_size()+s.numel()*s.element_size(),'bf16_bytes':x.numel()*2,'max_error':(x-y).abs().max().item()}
    del x,q,s,y
    ids=prompt(256);ref=trial(ids,'dynamic',256,4);control=trial(ids,'full',256,4)
    report['controls']['explicit_mask_full_max_logprob_diff']=(ref.pop('log_probs')-control.pop('log_probs')).abs().max().item()
    save()
    # Performance: fixed teacher-forced continuation; no quality claims from these tokens.
    for n in ([512] if a.smoke else [512,1024]):
        if sum(r['kind']=='performance' and r['nominal_length']==n for r in report['rows'])==10*a.repeats:continue
        ids=prompt(n);budget=max(64,len(ids)//2);modes=['dynamic','static','static2x','int8','int4','recent','random','snap','h2o','sink']
        for mode in modes:trial(ids,mode,budget,2)
        for rep in range(a.repeats):
            order=modes.copy();random.Random(47+rep+n).shuffle(order)
            reference=trial(ids,'dynamic',budget,1).pop('log_probs')
            for mode in order:
                try:
                    r=trial(ids,mode,budget,8 if a.smoke else 32);lp=r.pop('log_probs');r.update(kind='performance',nominal_length=n,repeat=rep,first_kl=float((reference.exp()*(reference-lp)).sum()));report['rows'].append(r);save();print(json.dumps({k:r[k] for k in ['kind','mode','nominal_length','repeat','tpot_ms','cache_bytes_after_prefill']}),flush=True)
                except Exception as e:report['errors'].append({'mode':mode,'n':n,'error':str(e)});save();raise
    # QA: varying positions and secret values; no answer-informed selection.
    for n in ([512] if a.smoke else [512,1024]):
        for ci,where in enumerate([0,.5,1]):
            code=['7319','4826','9053'][ci];ids=prompt(n,where,code)
            for fraction in ([.5] if a.smoke else [.75,.5,.25]):
                for mode in ['dynamic','static','int8','int4','recent','random','snap','h2o','sink']:
                    if fraction!=.5 and mode in ['dynamic','static','int8','int4']:continue
                    r=trial(ids,mode,max(32,int(len(ids)*fraction)),24,qa=True);r.pop('log_probs');r.update(kind='qa',nominal_length=n,position=where,expected=code,fraction=fraction,passed=r['answer']==code and r['eos']);report['rows'].append(r);save()
            # Streamed tool-history proxy, ingest 128 tokens per step; retention checked after each block.
            for mode in ['dynamic','recent','sink']:
                r=trial(ids,mode,256,24,stream=True,qa=True);r.pop('log_probs');r.update(kind='stream_qa',nominal_length=n,position=where,expected=code,passed=r['answer']==code and r['eos']);report['rows'].append(r);save()
            print('QA completed '+str((n,where)),flush=True)
    # Profile separately; does not contaminate timing samples.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        trial(prompt(512),'dynamic',256,8)
    report['profile_dynamic']=prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=15)
    save()
if __name__=='__main__':
    try:main()
    except Exception:report['fatal']=traceback.format_exc();save();raise
    finally:queries.clear()
