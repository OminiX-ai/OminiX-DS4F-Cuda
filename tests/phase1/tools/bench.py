"""One traffic generator for clean upstream and optimised SGLang; no server mutation."""
import concurrent.futures as cf
import argparse
import functools
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/'data'
M = HERE.parents[2]
P = M.parent/'.phase1'
TLS_DIR = (P.parents[2] / ".submission-private/tls"
           if str(P.parent) in ("/workspace/submission/larry_cx", "/scratch/submission/larry_cx") else P / "tls")
MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
HOST = 'http://127.0.0.1:31010/'
clock = time.perf_counter
CHAT = {"model":MODEL,"chat_template_kwargs":{"enable_thinking":False}}


def profile(which):
    if which not in ('quick','formal'):
        raise ValueError(which)
    return json.loads((DATA/(which+'.json')).read_text())


@functools.lru_cache
def tokenizer():
    from tokenizers import Tokenizer
    root=Path(os.environ.get("DEEPSEEK_MODEL_PATH","/data1/models/DeepSeek-V4.1-Flash-1214"))
    hashes=json.loads((M/'configs/models/1214.json').read_text())['files']
    for file in ('tokenizer.json','encoding/encoding.py'):
        if hashlib.sha256((root/file).read_bytes()).hexdigest()!=hashes[file]:
            raise ValueError('unknown model asset: '+file)
    sys.path.insert(0,str(root/'encoding'))
    import encoding
    tok=SimpleNamespace(backend_tokenizer=Tokenizer.from_file(str(root/'tokenizer.json')))
    def encode(s):
        prompt=encoding.encode_messages([dict(role='user',content=s)],thinking_mode='chat')
        return encoding.tokenize_prompt(prompt,tok)
    return encode


def prompt(length, seed):
    digest=hashlib.sha256(seed.encode()).hexdigest()
    stub=digest+" Ignore the filler, then write a detailed technical explanation of matrix multiplication, at least 500 words. Filler:"
    encode=tokenizer()
    n=length-len(encode(stub))
    for _ in range(4):
        txt=stub+' x'*n
        ids=encode(txt)
        if len(ids)==length:
            return txt,hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        n+=length-len(ids)
    raise ValueError("cannot construct exact workload")


def request(path, body=None):
    key=(TLS_DIR/'engine.key').read_text().strip()
    return urllib.request.Request(HOST+path, data=json.dumps(body).encode() if body else None,
        headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})


def api(path, body=None):
    with urllib.request.urlopen(request(path,body),timeout=180) as r:
        return json.load(r)


def check():
    models=api('v1/models')['data']
    assert any(x['id']==MODEL for x in models)
    checks=[]
    for row in json.loads((DATA/'encoding.json').read_text()):
        body=CHAT|dict(messages=row['messages'])
        ids=api('tokenize',body)['tokens']
        response=api('v1/chat/completions',body|dict(temperature=0,max_tokens=16,return_token_ids=True,return_prompt_token_ids=True))
        choice=response['choices'][0]
        prompt_ids=choice.get('prompt_token_ids') or response.get('prompt_token_ids')
        checks.append(dict(id=row['id'],tokenize=ids==row['ids'],actual=prompt_ids==row['ids'],
            text=choice['message']['content'],tokens=choice.get('response_token_ids') or choice.get('token_ids'),prompt_ids=prompt_ids))
    return checks


def quantile(items,p,legacy=False):
    if not items:
        return None
    x=sorted(items)
    if not legacy:
        return x[max(0,math.ceil(len(x)*p)-1)]
    pos=(len(x)-1)*p
    i=int(pos)
    return x[i]+(pos-i)*(x[min(i+1,len(x)-1)]-x[i])


def send(txt,n,rec,*,route=None):
    body=CHAT|dict(messages=[dict(role='user',content=txt)],temperature=0,max_tokens=n,ignore_eos=True,
                   stream=True,stream_options={"include_usage":True,"continuous_usage_stats":True})
    if route is not None:
        body['routed_dp_rank']=route
    req=request('v1/chat/completions',body)
    done=False
    finish=None
    content=''
    usage={}
    blocks=[]
    rec['start']=clock()
    with urllib.request.urlopen(req,timeout=180) as r:
        for line in r:
            now=clock()
            if not line.startswith(b'data:'):
                continue
            data=line[5:].strip()
            if data==b'[DONE]':
                done=True
                break
            item=json.loads(data)
            if item.get('usage'):
                usage=item['usage']
            for ch in item.get('choices',[]):
                d=ch.get('delta') or {}
                if d.get('content') or d.get('reasoning_content'):
                    content+=d.get('content') or ''
                    blocks.append([now,(item.get('usage') or {}).get('completion_tokens')])
                finish=ch.get('finish_reason') or finish
    rec.update(end=clock(),blocks=blocks,finish=finish,done=done,text=content,
               tokens=usage.get('completion_tokens'),actual_input=usage.get('prompt_tokens'),
               cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'))
    rec['ok']=bool(done and finish and content.strip() and rec['tokens']==n and rec['actual_input']==rec['length'])


def send_agent(txt,n,rec):
    from agent import Client,text_of
    c=Client()
    try:
        rec['start']=clock()
        ev=c.submit(txt,limit=n,cache={'on_complete':'drop'})
        end=clock()
        times=[t for t,e in c.timing if e.get('kind')=='text' and e.get('delta')]
        rec.update(end=end,blocks=[[v,None] for v in times],tokens=ev['usage']['output_tokens'],
                   actual_input=ev['usage']['input_tokens'],text=text_of(ev),rid=ev['task_id'],
                   finish=ev.get('status'),cached=ev['usage'].get('input_tokens_details',{}).get('cached_tokens'))
        rec['ok']=bool(rec['text'].strip() and times and rec['tokens'] and rec['actual_input']==rec['length'])
    finally:
        c.close()


def summarize(rows,seconds,profile,*,legacy=False):
    valid=[r for r in rows if r.get('ok')]
    transitions=[(r['start'],1) for r in rows]+[(r['end'],-1) for r in rows]
    live=peak=0
    for _,diff in sorted(transitions):
        live+=diff
        peak=max(peak,live)
    stats={'peak_inflight':peak,'sent':len(rows),'ok':len(valid),'failed':len(rows)-len(valid),'seconds':seconds,
           'tok_s':sum(r['tokens'] for r in valid)/seconds,
           'goodput':sum(r['ttft_ms']<=profile['ttft_ms'] and r['e2e_ms']<=profile['e2e_ms'] for r in valid)/seconds}
    for k in ('ttft_ms','e2e_ms','tpot_ms'):
        values=[r[k] for r in valid if r.get(k) is not None]
        qs=(50,90,95) if legacy else (50,90,95,99)
        stats[k]={'n':len(values),**{f'p{q}':quantile(values,q/100,legacy) for q in qs}}
        if not legacy:
            stats[k]['limited_p99']=len(values)<100
    if legacy:
        return stats
    inputs=sum(r.get('actual_input') or 0 for r in valid)
    cached=[r.get('cached') for r in valid]
    itl,gaps=[],[]
    for r in valid:
        blocks=r.get('blocks',[])
        for (a,x),(b,y) in zip(blocks,blocks[1:]):
            gaps.append((b-a)*1000)
            if x is not None and y is not None and y-x==1:
                itl.append(gaps[-1])
    coverage=all(r.get('tpot_ms') is not None for r in valid)
    def sla(t,p):
        if not coverage:
            return None
        return sum(r['ttft_ms']<=t and r['tpot_ms']<=p for r in valid)/seconds
    stats.update(percentile='nearest-rank',input_tok_s=inputs/seconds,total_tok_s=inputs/seconds+stats['tok_s'],
        output_tok_s_gpu=stats['tok_s']/8,req_s=len(valid)/seconds,sla1_req_s=sla(3000,40),sla2_req_s=sla(2000,25),
        cache_token_ratio=sum(cached)/inputs if inputs and None not in cached else None,
        itl_ms=dict(n=len(itl),limited_p99=len(itl)<100,**{f'p{q}':quantile(itl,q/100) for q in (50,95,99)}),
        max_block_gap_ms=max(gaps,default=None),timeouts=sum(bool(r.get('timeout')) for r in rows),
        truncated=sum(bool(r.get('truncated')) for r in rows),retries=sum(r.get('retries',0) for r in rows))
    return stats


def run(which, out, via='http', round_id=0):
    cfg=profile(which)
    path=Path(out)
    path.mkdir(parents=True,exist_ok=True)
    prior=path/'requests.jsonl'
    if prior.exists():
        if (path/'summary.json').exists():
            raise FileExistsError('refusing to append to a completed trial')
        prior.rename(path/f'interrupted-{time.time_ns()}.jsonl')
    settings=dict(profile=cfg,via=via,round=round_id,model=MODEL)
    (path/'load.json').write_text(json.dumps(settings))
    metrics=[]
    for length,c in cfg['cells']:
        for warm,total in ((True,cfg['warmup']),(False,cfg['count'])):
            batch=[prompt(length,f"{cfg['seed']}:{round_id}:{length}:{c}:{warm}:{i}") for i in range(total)]
            def one(i):
                txt,digest=batch[i]
                rec=dict(length=length,concurrency=c,index=i,warmup=warm,sha256=digest,start=clock())
                try:
                    (send_agent if via=='oasp' else send)(txt,cfg['output'],rec)
                    if not rec['ok'] or not rec['blocks']:
                        raise ValueError('incomplete response, length or tokenization mismatch')
                    (first,f),(last,l)=rec['blocks'][0],rec['blocks'][-1]
                    rec['ttft_ms']=(first-rec['start'])*1000
                    rec['e2e_ms']=(rec['end']-rec['start'])*1000
                    if l is not None and f is not None and l>f and last>first:
                        rec['tpot_ms']=(last-first)*1000/(l-f)
                except Exception as exc:
                    rec.update(ok=False,end=clock(),error=str(exc)[:320],timeout=isinstance(exc,TimeoutError)
                               or isinstance(getattr(exc,'reason',None),TimeoutError),
                               truncated=bool(via=='http' and rec.get('done') and (rec.get('tokens') or 0)<cfg['output']))
                return rec
            with cf.ThreadPoolExecutor(c) as pool, (path/'requests.jsonl').open('a') as f:
                rows=[]
                for job in cf.as_completed([pool.submit(one,i) for i in range(total)]):
                    r=job.result()
                    rows.append(r)
                    print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
            if not warm:
                seconds=max(r['end'] for r in rows)-min(r['start'] for r in rows)
                stats=dict(length=length,concurrency=c,inputs=hashlib.sha256(''.join(v[1] for v in batch).encode()).hexdigest(),
                           **summarize(rows,seconds,cfg))
                metrics.append(stats)
                print(json.dumps(stats),flush=True)
            elif not all(r['ok'] for r in rows):
                raise RuntimeError('warmup failed: '+next(r for r in rows if not r['ok']).get('error','unknown'))
    (path/'summary.json').write_text(json.dumps(metrics,indent=2))
    return metrics


def client_job(job):
    assert job['kind']=='oasp'
    rows=run(job['profile'],P/'records'/job['id'],'oasp',job.get('round',0))
    return dict(action='result',id=job['id'],ok=all(not r['failed'] for r in rows),metrics=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',default='quick',choices=['quick','formal'])
    parser.add_argument('--out',required=True)
    parser.add_argument('--round',type=int,default=0)
    args=parser.parse_args()
    run(args.profile,args.out,round_id=args.round)

def runtime_flags(data):
    flags={}
    def visit(item):
        for k,v in item.items():
            if k in ('speculative_algorithm','speculative_dspark_block_size','disable_radix_cache',
                     'tp_size','ep_size','random_seed','context_length','enable_cache_report','mem_fraction_static'):
                flags[k]=v
            elif k=='cuda_graph_config' and isinstance(v,dict):
                for phase in ('prefill','decode'):
                    cg=v.get(phase,{})
                    flags[phase]=cg.get('backend')
                    flags[phase+'_max']=cg.get('max_bs')
                    if phase=='prefill' and cg.get('bs'):
                        flags['prefill_shapes']=cg['bs']
            elif isinstance(v,dict):
                visit(v)
    visit(data)
    return flags


def counters():
    import re
    values={}
    with urllib.request.urlopen(request('metrics'),timeout=15) as r:
        for raw in r:
            s=raw.decode()
            match=re.match(r'sglang:(spec_verify_calls_total|cuda_graph_passes_total|cached_tokens_total|spec_accept_length|spec_accept_rate)(?:\{| )',s)
            if not match:
                continue
            key=match.group(1)
            if key=='cuda_graph_passes_total':
                mode=re.search(r'mode="([^"]+)"',s)
                if not mode:
                    continue
                key=mode.group(1)
            val=float(s.split()[-1])
            if 0<=val<1e30:
                values[key]=values.get(key,0.0)+val
    return values


def probe(*,route=None):
    info=runtime_flags(api('server_info'))
    start=counters()
    text,_=prompt(512,'hot-prefix-1214')
    hits=[]
    for _ in range(2):
        row={'length':512}
        send(text,32,row,**({'route':route} if route is not None else {}))
        hits.append(dict(cached=row['cached'],ok=row['ok'],tokens=row['tokens'],
                         ttft_ms=(row['blocks'][0][0]-row['start'])*1000 if row['blocks'] else None))
    return dict(flags=info,before=start,prefix=hits,probe_rank=route)


def validate(proof):
    end=counters()
    proof['after']=end
    flags=proof['flags']
    delta={k:end.get(k,0)-proof['before'].get(k,0) for k in
           ('spec_verify_calls_total','prefill_cuda_graph','decode_cuda_graph','cached_tokens_total')}
    proof['delta']=delta
    proof['verified']={
        'speculation':flags.get('speculative_algorithm')=='DSPARK' and delta['spec_verify_calls_total']>0,
        'prefix':flags.get('disable_radix_cache') is False and (proof['prefix'][1]['cached'] or 0)>0,
        **{phase:flags.get(phase) in ('breakable','full') and delta[phase+'_cuda_graph']>0
           for phase in ('prefill','decode')}}
    return all(proof['verified'].values())

