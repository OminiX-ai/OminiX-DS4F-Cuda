#!/usr/bin/env python3
"""Actual selected-token forward with scatter KV updates, plus scored QA.

Fixed Qwen3 dense/full-attention experiment, not a general CacheBlend port.
Selection uses text/positions only, never the correct recomputed cache.
"""
import argparse
import hashlib
import json
import random
import re
import statistics
import time
from pathlib import Path


DOCUMENTS = [
    {'name':'Apollo 11','date':'1969-07-16','vehicle':'Saturn V',
     'source':'https://www.nasa.gov/missions/apollo/apollo-11/apollo-11-mission-overview/',
     'text': 'Apollo 11 was the mission that first landed people on the Moon. Its launch date was July 16, 1969, and its launch vehicle was Saturn V. The crew consisted of Neil Armstrong, Buzz Aldrin and Michael Collins. Armstrong and Aldrin traveled to the lunar surface while Collins remained in lunar orbit. The mission returned to Earth on July 24, 1969. The launch, lunar landing and return are separate events, so a request for the launch date should not be answered with the landing or return date.'},
    {'name':'Hubble','date':'1990-04-24','vehicle':'Discovery',
     'source':'https://www.nasa.gov/mission/sts-31/',
     'text': 'Hubble was carried into space by the Space Shuttle Discovery on mission STS-31. Discovery launched on April 24, 1990. The purpose of the flight was to deploy the Hubble Space Telescope. The telescope was a payload aboard the shuttle, rather than a separate rocket. Discovery is therefore the carrier name for this record, and STS-31 is the flight designation. When comparing observatory launch histories, distinguish the name of the telescope from the name of the spacecraft that carried it into orbit.'},
    {'name':'Webb','date':'2021-12-25','vehicle':'Ariane 5',
     'source':'https://science.nasa.gov/mission/webb/launch/',
     'text': 'The James Webb Space Telescope launched on December 25, 2021. Its launch vehicle was an Ariane 5 rocket operated by Arianespace. The launch took place at the European spaceport in Kourou, French Guiana. The recorded launch time was 12:20 UTC. Webb was launched as a space telescope, and its name should not be confused with the rocket name. This record describes the launch event; subsequent deployment and commissioning are different milestones. Use the launch date when a question explicitly asks when the telescope launched.'}
]


def normalize(text):
    text=text.strip().strip('`').strip().strip('"').strip().rstrip('.')
    return re.sub(r'\s+',' ',text).lower()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--limit',type=int,default=18)
    args=p.parse_args()
    if args.repeats<1 or not 1<=args.limit<=18: p.error('invalid repeats/limit')
    import torch
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
    torch.set_num_threads(4); torch.manual_seed(19)
    free,_=torch.cuda.mem_get_info()
    if free<8.4*1024**3: raise RuntimeError('Insufficient free memory')
    torch.cuda.set_per_process_memory_fraction(.35)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
    if getattr(model.config,'use_sliding_window',False): raise RuntimeError('Only full-attention GQA tested')
    end_ids={tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')}
    report={'kind':'actual_sparse_forward_scored_qa','gpu':torch.cuda.get_device_name(),
        'torch':torch.__version__,'transformers':transformers.__version__,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'config_sha256':hashlib.sha256((Path(args.model)/'config.json').read_bytes()).hexdigest(),
        'sources':DOCUMENTS,'cases':[],'controls':{},'repeats':args.repeats,
        'limits':['source-grounded paraphrases, not raw full documents',
        '18 small QA cases, not three production agents or a quality certification',
        'sparse selected rows attend to stale omitted rows; approximate',
        'equal-length prefix changes only; no cross-position RoPE repair',
        'shared GPU, Python scatter, no custom CUDA or serving integration']}
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)

    def enc(s): return tok.encode(s,add_special_tokens=False)
    def tensor(x): return torch.tensor(x,device='cuda')[None]
    def pairs(c): return c.to_legacy_cache()
    def cache(xs): return DynamicCache.from_legacy_cache(tuple((k.clone(),v.clone()) for k,v in xs))
    def f(ids,c=None,**kw): return model(input_ids=ids,past_key_values=c,use_cache=True,logits_to_keep=1,**kw)

    class ScatterCache(DynamicCache):
        def update(self,k,v,layer_idx,cache_kwargs=None):
            positions=getattr(self,'write_positions',None)
            if positions is None: return super().update(k,v,layer_idx,cache_kwargs)
            if k.shape[-2]!=positions.numel(): raise RuntimeError('Selected row count mismatch')
            self.layers[layer_idx].keys.index_copy_(-2,positions,k)
            self.layers[layer_idx].values.index_copy_(-2,positions,v)
            self.rows_updated+=positions.numel()
            return self.layers[layer_idx].keys,self.layers[layer_idx].values

    def sparse(xs,b,selected,prefix_len):
        sc=ScatterCache.from_legacy_cache(tuple((k.clone(),v.clone()) for k,v in xs))
        pos=torch.tensor(selected,device='cuda',dtype=torch.long)+prefix_len
        sc.write_positions=pos; sc.rows_updated=0
        length=prefix_len+b.shape[1]
        mask=torch.zeros((1,1,len(selected),length),device='cuda',dtype=torch.bfloat16)
        mask.masked_fill_(torch.arange(length,device='cuda')[None,:]>pos[:,None],torch.finfo(torch.bfloat16).min)
        model.model(input_ids=b[:,selected],past_key_values=sc,use_cache=True,
            position_ids=pos[None],cache_position=pos,attention_mask={'full_attention':mask})
        if sc.rows_updated!=len(selected)*model.config.num_hidden_layers:
            raise RuntimeError('Unexpected number of actual recomputed rows')
        return pairs(sc),sc.rows_updated

    def prefix(name,override=None):
        instructions=('Answer the user question using the documents and the selected mission. '
            'Return only the requested short value. Follow any explicit fictional-date override. ')
        content=f'Selected mission: {name}. '
        if override: content+=f'Fictional planning override: use {override} as the selected mission launch date instead of the historical date. '
        s='<|im_start|>system\n'+instructions+'<|im_end|>\n<|im_start|>user\n'+content+'\nDocuments:\n'
        ids=enc(s)
        if len(ids)>128: raise RuntimeError('Prefix exceeds fixed length')
        return tensor(ids+enc('\n')*(128-len(ids)))

    def selected_for(name,b,question,case_id):
        n=b.shape[1]; budget=min(256 if name=='sparse_lexical256' else 128,n)
        if name in ['sparse_first128','replay128']: return list(range(budget))
        if name=='sparse_all': return list(range(n))
        if name=='sparse_random128': return sorted(random.Random(case_id+19).sample(range(n),budget))
        # Lexical blocks from current request only; no correct KV, answers or oracle errors.
        if name.startswith('sparse_lexical'):
            stop={'the','a','an','in','of','on','for','to','and','what','is','only','date','return','selected','mission'}
            terms=set(re.findall(r'[a-z0-9]+',question.lower()))-stop
            blocks=[]
            for start in range(0,n,32):
                words=set(re.findall(r'[a-z0-9]+',tok.decode(b[0,start:start+32].tolist()).lower()))
                blocks.append((len(terms&words),start))
            chosen=set(range(min(64,n)))
            for _,start in sorted(blocks,key=lambda x:(-x[0],x[1])):
                for pos in range(start,min(start+32,n)):
                    if len(chosen)<budget: chosen.add(pos)
            return sorted(chosen)
        return []

    @torch.inference_mode()
    def run():
        scenarios=[]
        for order in range(2):
            for i,doc in enumerate(DOCUMENTS):
                for field in ['date','vehicle']:
                    scenarios.append((order,i,field,None,'source_qa'))
        for i in range(3):
            for order in range(2):
                scenarios.append((order,i,'date',f'203{order+1}-0{i+1}-17','fictional_override'))
        methods=['exact','exact_split','stale','replay128','sparse_first128','sparse_random128',
            'sparse_lexical128','sparse_lexical256','sparse_all']
        for ci,(order,i,field,override,family) in enumerate(scenarios[:args.limit]):
            docs=DOCUMENTS[order:]+DOCUMENTS[:order]
            body='\n\n'.join('Document '+d['name']+'\n'+d['text'] for d in docs)
            b=tensor(enc(body)); n=b.shape[1]
            target=DOCUMENTS[i]
            oldname=DOCUMENTS[(i+1)%3]['name']
            a=prefix(oldname,'2040-09-09' if override else None)
            c=prefix(target['name'],override)
            question=('What is the launch date of the selected mission? Return only YYYY-MM-DD.' if field=='date'
                else 'What launch vehicle carried the selected mission? Return only the carrier name without a mission number.')
            q=tensor(enc('\nQuestion: '+question+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'))
            expected=override or target[field]
            pa=pairs(f(a).past_key_values); pc=pairs(f(c).past_key_values)
            old=pairs(f(b,cache(pa)).past_key_values); del pa
            mixed=tuple((torch.cat((pk,ok[...,128:,:]),-2),torch.cat((pv,ov[...,128:,:]),-2))
                for (pk,pv),(ok,ov) in zip(pc,old))
            case={'id':ci,'family':family,'target':target['name'],'field':field,'override':override,
                'document_order':[d['name'] for d in docs],'expected':expected,'block_tokens':n,
                'token_ids':{'A':a.tolist(),'C':c.tolist(),'B':b.tolist(),'Q':q.tolist()},'rows':[]}

            def prepare(name):
                selected=selected_for(name,b,target['name']+' '+question,ci)
                if name=='exact':
                    result=f(torch.cat((b,q),1),cache(pc)); updates=n*36
                elif name=='exact_split':
                    body_cache=f(b,cache(pc)).past_key_values
                    result=f(q,body_cache); updates=n*36
                elif name=='stale': result=f(q,cache(mixed)); updates=0
                elif name=='replay128':
                    head=pairs(f(b[:,:128],cache(pc)).past_key_values)
                    xs=tuple((torch.cat((k,ok[...,256:,:]),-2),torch.cat((v,ov[...,256:,:]),-2))
                        for (k,v),(ok,ov) in zip(head,old))
                    result=f(q,cache(xs)); updates=128*36
                else:
                    xs,updates=sparse(mixed,b,selected,128)
                    result=f(q,cache(xs))
                return result,selected,updates

            if ci==0:
                # Full-selection sparse path must match the same explicit-mask dense computation.
                full,rows=sparse(mixed,b,list(range(n)),128)
                pos=torch.arange(128,128+n,device='cuda')
                mask=torch.zeros((1,1,n,128+n),device='cuda',dtype=torch.bfloat16)
                mask.masked_fill_(torch.arange(128+n,device='cuda')[None,:]>pos[:,None],torch.finfo(torch.bfloat16).min)
                dense=pairs(model.model(input_ids=b,past_key_values=cache(pc),use_cache=True,
                    position_ids=pos[None],cache_position=pos,attention_mask={'full_attention':mask}).past_key_values)
                maximum=max((x-y).abs().max().item() for px,py in zip(full,dense) for x,y in zip(px,py))
                report['controls']['full_selection_kv_max_abs']=maximum
                if maximum!=0: raise RuntimeError(f'Full-selection control differs: {maximum}')
                del full,dense
                # Future poisoning must not affect selected early rows.
                normal,_=sparse(mixed,b,list(range(32)),128)
                poisoned=tuple((k.clone(),v.clone()) for k,v in mixed)
                for pair in poisoned:
                    for t in pair: t[...,160:,:]=100
                changed,_=sparse(poisoned,b,list(range(32)),128)
                delta=max((x[...,128:160,:]-y[...,128:160,:]).abs().max().item()
                    for px,py in zip(normal,changed) for x,y in zip(px,py))
                report['controls']['future_mask_poison_max_abs']=delta
                if delta!=0: raise RuntimeError('Causal mask control failed')
                del normal,poisoned,changed

            # A fixed short answer-prefix distribution, independent of free generation.
            baseline,_,_=prepare('exact_split')
            reference=baseline.logits[:,-1,:].float().log_softmax(-1).detach()
            del baseline
            timings={name:[] for name in methods}
            for name in methods: prepare(name)
            rng=random.Random(ci+31)
            for rep in range(args.repeats):
                order_methods=methods.copy(); rng.shuffle(order_methods)
                for name in order_methods:
                    torch.cuda.synchronize(); start=time.perf_counter()
                    r,_,_=prepare(name)
                    torch.cuda.synchronize(); timings[name].append((time.perf_counter()-start)*1000)
                    del r
            for name in methods:
                torch.cuda.synchronize(); start=time.perf_counter()
                r,selected,updates=prepare(name)
                lp=r.logits[:,-1,:].float().log_softmax(-1)
                kl=(reference.exp()*(reference-lp)).sum().item()
                generated=[]; live=r.past_key_values
                nxt=r.logits[:,-1,:].argmax(-1); del r
                stopped=False
                for step in range(32):
                    token=nxt.item()
                    if token in end_ids: stopped=True; break
                    generated.append(token)
                    if step<31:
                        r=f(nxt[:,None],live); live=r.past_key_values
                        nxt=r.logits[:,-1,:].argmax(-1); del r
                torch.cuda.synchronize(); elapsed=(time.perf_counter()-start)*1000
                text=tok.decode(generated,skip_special_tokens=True).strip()
                accepted=[expected]
                if field=='vehicle' and target['name']=='Hubble': accepted+=['Space Shuttle Discovery','Shuttle Discovery']
                answer_ok=normalize(text) in [normalize(s) for s in accepted]
                row={'method':name,'selected_positions':selected,'actual_body_rows_all_layers':updates,
                    'first_answer_token_kl':kl,'prefill_ms_samples':timings[name],
                    'prefill_median_ms':statistics.median(timings[name]),'e2e_single_ms':elapsed,
                    'generated_tokens':len(generated),'stopped_eos':stopped,'answer':text,
                    'exact_match':answer_ok,'pass':answer_ok and stopped}
                case['rows'].append(row)
                del live,lp
            report['cases'].append(case)
            report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            print(json.dumps({'id':ci,'expected':expected,'rows':[{k:r[k] for k in
                ['method','answer','pass','prefill_median_ms']} for r in case['rows']]}),flush=True)
            del old,pc,mixed,reference
    run()


if __name__=='__main__': main()
