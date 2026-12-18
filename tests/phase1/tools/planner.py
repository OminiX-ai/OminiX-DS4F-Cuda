"""C0 offline proposer and raw trace scorer. Only named, bounded config patches."""
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

P=Path(__file__).resolve().parents[4]/'.phase1'
PATCHES={
    'ipc':['--ipc'], 'read':['--p2p-read'],
    'packed':['--packed-gate'], 'prefill':['--chunk','4096'],
    'dspark':['--dspark','3']
}


def local_model(question):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(12)
    model_dir=str(P/'planner')
    t=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_dir,dtype=torch.bfloat16,local_files_only=True)
    text=t.apply_chat_template([{'role':'user','content':question}],tokenize=False,add_generation_prompt=True)
    batch=t(text,return_tensors="pt")
    with torch.inference_mode():
        ids=model.generate(**batch,max_new_tokens=100,do_sample=False)
    print(t.decode(ids[0,batch.input_ids.shape[1]:],skip_special_tokens=True))


def propose(job):
    options=[x for x in PATCHES if x not in job['tried']]
    if not options:
        raise ValueError("No new option")
    prompt=("Tune a CUDA inference server for maximum tokens/s at input 8192 concurrency 16. "
        "DSpark, CUDA graph replay and prefix caching are enabled. ipc=PCIe IPC allreduce, read=NCCL P2P read, "
        "packed=prepacked residual gate, prefill=halve prefill chunk, dspark=speculative decode. "
        "Measurements: "+json.dumps(job['observations'])[:1600]+". "
        "Pick one untested option from "+', '.join(options)+
        ". Answer with the option name on the first line, followed by one testable hypothesis.")
    try:
        reply=subprocess.run([str(P/'plannerenv/bin/python'),'-B',__file__],input=prompt,text=True,
            capture_output=True,check=True,timeout=180).stdout.strip()
    except (OSError,subprocess.SubprocessError) as e:
        reply=type(e).__name__
    match=re.search(r'\b('+'|'.join(options)+r')\b',reply.lower())
    choice=match.group() if match else options[0]
    return dict(action='result',ok=True,id=job['id'],choice=choice,patch=PATCHES[choice],
                local_model=bool(match),prompt=prompt,response=reply[:1000])


def load_raw(key):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',key):
        raise ValueError('invalid id')
    path=P/'records'/(key+'-oasp')/'requests.jsonl'
    data=[json.loads(line) for line in path.read_text().splitlines()]
    if not all(row['ok'] for row in data):
        raise ValueError('bad responses')
    return [r for r in data if not r['warmup']]


def rate(rows):
    return sum(r['tokens'] for r in rows)/(max(r['end'] for r in rows)-min(r['start'] for r in rows))


def evaluate(pairs,noise):
    from bench import profile
    cfg=profile('formal')
    if len(pairs)!=3:
        raise ValueError('need 3 complete pairs')
    tail=[]
    gains=[]
    for n,c in cfg['cells']:
        sides=[[],[]]
        for pair in pairs:
            traces=[]
            for side,rows in enumerate(pair):
                subset=sorted([x for x in rows if (x['length'],x['concurrency'])==(n,c)],key=lambda r:r['index'])
                if len(subset)!=cfg['count'] or len({x['index'] for x in subset})!=cfg['count']:
                    raise ValueError('wrong sample count')
                traces.append(subset)
                sides[side].extend(subset)
            if [r['sha256'] for r in traces[0]]!=[r['sha256'] for r in traces[1]]:
                raise ValueError('different inputs')
            if (n,c)==(8192,16):
                gains.append(rate(traces[1])/rate(traces[0])-1)
        for name in ('ttft_ms','e2e_ms'):
            a,b=[sorted(r[name] for r in side)[math.ceil(.95*len(side))-1] for side in sides]
            tail.append(dict(length=n,c=c,metric=name,b1=a,candidate=b,passed=b<=1.05*a))
    med=statistics.median(gains)
    return dict(gains=gains,median=med,noise=max(map(abs,gains)),tails=tail,
        pass_gate=min(gains)>0 and med>=.03 and med>noise and all(t['passed'] for t in tail))


def score(job):
    pairs=[tuple(load_raw(k) for k in pair) for pair in job['pairs']]
    return dict(id=job['id'],action='result',ok=True,**evaluate(pairs,job['noise']))


if __name__=='__main__':
    local_model(sys.stdin.read())

