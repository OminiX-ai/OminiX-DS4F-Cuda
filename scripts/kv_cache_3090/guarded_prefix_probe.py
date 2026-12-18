#!/usr/bin/env python3
"""Late-bound task instructions + exact-prefix policy; real GPU QA experiment.

Uses the prior source-grounded corpus with new document-edit/invalidation tests.
No semantic classifier, approximate KV blending, or performance oracle.
"""
import argparse
import copy
import hashlib
import json
import random
import statistics
import time
from pathlib import Path
from cache_policy import plan_reuse
from sparse_qa_probe import DOCUMENTS, normalize


def scenarios():
    cases=[]
    for order in range(2):
        for i in range(3):
            for field in ['date','vehicle']:
                cases.append(dict(order=order,i=i,field=field,family='source_qa'))
    for i in range(3):
        for order in range(2):
            cases.append(dict(order=order,i=i,field='date',family='fictional_override',
                override=f'203{order+1}-0{i+1}-17'))
    for i in range(3):
        for order in range(2):
            cases.append(dict(order=order,i=i,field='date',family='document_edit'))
    cases += [dict(order=0,i=0,field='date',family='identity_guard',identity_change='model_revision'),
              dict(order=1,i=1,field='vehicle',family='identity_guard',identity_change='scope'),
              dict(order=0,i=2,field='date',family='identical_request',same_request=True)]
    return cases


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--limit',type=int,default=27)
    args=p.parse_args()
    if args.repeats<1 or not 1<=args.limit<=27: p.error('invalid limit/repeats')
    import torch
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
    torch.set_num_threads(4); torch.manual_seed(23)
    free,_=torch.cuda.mem_get_info()
    if free<8.4*1024**3: raise RuntimeError('Need at least 8.4 GiB free memory')
    torch.cuda.set_per_process_memory_fraction(.35)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
    if getattr(model.config,'use_sliding_window',False): raise RuntimeError('Full attention only')
    identity={'model_config_sha256':hashlib.sha256((Path(args.model)/'config.json').read_bytes()).hexdigest(),
        'tokenizer_sha256':hashlib.sha256((Path(args.model)/'tokenizer.json').read_bytes()).hexdigest(),
        'model_revision':'fixed-local-Qwen3-4B-unmodified-during-run',
        'adapter':'none','dtype':'bfloat16','backend':'sdpa','positions':'zero-based-causal',
        'scope':'qa-probe'}
    report={'kind':'guarded_exact_prefix_and_prompt_order','timestamp_utc':
        __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'transformers':transformers.__version__,
        'identity':identity,'source_hashes':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ['guarded_prefix_probe.py','cache_policy.py','sparse_qa_probe.py']},
        'repeats':args.repeats,'block_size':32,'min_reuse_tokens':128,'cases':[],
        'limitations':['27 source-derived/synthetic questions, not production agents',
        'exact prefix reuse, not non-prefix blending or a new attention algorithm',
        'shared 3090; no service p99 or multi-GPU claim',
        'warm paths assume an earlier request; old cache build measured separately',
        'model revision and scope mismatch cases inject metadata only, no real model/scope change']}
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    end_ids={tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')}
    system=('Answer using the supplied documents and the selected mission. Return only the requested short value. '
        'For this test, supplied records override memorized facts, including marked fictional revisions. '
        'Follow any explicit fictional-date override.')

    def render(layout,docs,name,field,override):
        body='\n\n'.join('Document '+d['name']+'\n'+d['text'] for d in docs)
        task='Selected mission: '+name+'.'
        if override: task+=' Fictional planning override: use '+override+' as the selected mission launch date instead of the historical date.'
        question=('What is the launch date of the selected mission? Return only YYYY-MM-DD.' if field=='date'
            else 'What launch vehicle carried the selected mission? Return only the carrier name without a mission number.')
        content=(task+'\nDocuments:\n'+body if layout=='task_first' else 'Documents:\n'+body+'\n'+task)
        return tok.apply_chat_template([{'role':'system','content':system},
            {'role':'user','content':content+'\nQuestion: '+question}],
            tokenize=True,add_generation_prompt=True,enable_thinking=False)

    def tensor(ids): return torch.tensor(ids,device='cuda')[None]
    def forward(ids,cache=None):
        return model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
    def reuse_cache(xs,n):
        return DynamicCache.from_legacy_cache(tuple((k[...,:n,:].clone(),v[...,:n,:].clone()) for k,v in xs))

    @torch.inference_mode()
    def run():
        forward(tensor(tok.encode('warm up',add_special_tokens=False)))
        for ci,settings in enumerate(scenarios()[:args.limit]):
            i,order,field=settings['i'],settings['order'],settings['field']
            docs=copy.deepcopy(DOCUMENTS[order:]+DOCUMENTS[:order]); new_docs=copy.deepcopy(docs)
            target=DOCUMENTS[i]
            expected=settings.get('override') or target[field]
            if settings['family']=='document_edit':
                edited=next(d for d in new_docs if d['name']==target['name'])
                original=['July 16, 1969','April 24, 1990','December 25, 2021'][i]
                edited['text']=edited['text'].replace(original,'May 17, 2035')
                edited['name']+=' (fictional revision)'
                expected='2035-05-17'
            oldname=target['name'] if settings.get('same_request') else DOCUMENTS[(i+1)%3]['name']
            oldidentity=copy.deepcopy(identity)
            if settings.get('identity_change'): oldidentity[settings['identity_change']]='injected-incompatible-old-value'
            case={'id':ci,**settings,'target':target['name'],'expected':expected,
                'old_identity':oldidentity,'new_identity':identity,'layouts':{},'rows':[]}
            saved={}
            for layout in ['task_first','documents_first']:
                old_ids=render(layout,docs,oldname,field,'2040-09-09' if settings.get('override') else None)
                new_ids=render(layout,new_docs,target['name'],field,settings.get('override'))
                torch.cuda.synchronize(); start=time.perf_counter()
                old=forward(tensor(old_ids)); torch.cuda.synchronize()
                build_ms=(time.perf_counter()-start)*1000
                saved[layout]=(old.past_key_values.to_legacy_cache(),old_ids,new_ids,tensor(new_ids))
                case['layouts'][layout]={'old_token_ids':old_ids,'new_token_ids':new_ids,
                    'old_cache_build_ms':build_ms,'input_tokens':len(new_ids),
                    'plan':plan_reuse(old_ids,new_ids,oldidentity,identity,min_reuse_tokens=128)}
                del old
            names=['task_first_full','task_first_guarded','documents_first_full','documents_first_guarded']

            def execute(name):
                layout,mode=name.rsplit('_',1)
                xs,old_ids,new_ids,ids=saved[layout]
                plan=plan_reuse(old_ids,new_ids,oldidentity,identity,min_reuse_tokens=128) if mode=='guarded' else {'reuse_tokens':0,'reason':'full_baseline'}
                n=plan['reuse_tokens']
                if n and old_ids[:n]!=new_ids[:n]: raise RuntimeError('Invalid prefix reuse')
                return forward(ids[:,n:],reuse_cache(xs,n) if n else None),plan

            refs={}
            for layout in saved:
                r,_=execute(layout+'_full'); refs[layout]=r.logits[:,-1,:].float().log_softmax(-1).detach(); del r
            for name in names: execute(name)
            times={name:[] for name in names}; rng=random.Random(31+ci)
            for _ in range(args.repeats):
                order_names=names.copy(); rng.shuffle(order_names)
                for name in order_names:
                    torch.cuda.synchronize(); start=time.perf_counter()
                    r,_=execute(name); torch.cuda.synchronize()
                    times[name].append((time.perf_counter()-start)*1000); del r
            for name in names:
                torch.cuda.synchronize(); start=time.perf_counter()
                r,plan=execute(name)
                layout=name.rsplit('_',1)[0]
                lp=r.logits[:,-1,:].float().log_softmax(-1)
                kl=(refs[layout].exp()*(refs[layout]-lp)).sum().item()
                cache=r.past_key_values; nxt=r.logits[:,-1,:].argmax(-1); del r
                generated=[]; stopped=False
                for step in range(32):
                    token=nxt.item()
                    if token in end_ids: stopped=True; break
                    generated.append(token)
                    if step<31:
                        r=forward(nxt[:,None],cache); cache=r.past_key_values
                        nxt=r.logits[:,-1,:].argmax(-1); del r
                torch.cuda.synchronize(); elapsed=(time.perf_counter()-start)*1000
                answer=tok.decode(generated,skip_special_tokens=True).strip()
                accepted=[expected]
                if field=='vehicle' and target['name']=='Hubble': accepted+=['Space Shuttle Discovery','Shuttle Discovery']
                passed=stopped and normalize(answer) in [normalize(v) for v in accepted]
                row={'method':name,'answer':answer,'pass':passed,'stopped_eos':stopped,
                    'generated_tokens':len(generated),'first_token_kl_vs_same_layout_full':kl,
                    'prefill_ms_samples':times[name],'prefill_median_ms':statistics.median(times[name]),
                    'e2e_single_ms':elapsed,'reuse_tokens':plan['reuse_tokens'],
                    'input_tokens':len(saved[layout][2]),'reason':plan['reason']}
                case['rows'].append(row); del cache,lp
            report['cases'].append(case)
            report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            print(json.dumps({'id':ci,'family':settings['family'],'expected':expected,
                'rows':[{k:r[k] for k in ['method','pass','answer','reuse_tokens','prefill_median_ms']} for r in case['rows']]}),flush=True)
            del saved,refs
    run()


if __name__=='__main__': main()
