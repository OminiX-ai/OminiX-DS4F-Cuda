"""Deterministic, opt-in diagnostics. No queue, remote hosts or automatic sweep."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import urllib.request
import bench


def cells():
    for source in ('random','random-ids'):
        for c in (1,16,32,64,128):
            yield dict(id=f'A-{source}-{c}',source=source,lengths=[1024],output=1024,c=c,count=3*c)
    for suite,n,out,concurrency in (
        ('B',4096,16,[1,8]),('B',16384,16,[1,4]),('B',32768,16,[1,4]),('B',65536,16,[1]),
        ('C',4096,512,[1,16,64,128,256]),('C',32768,512,[1,16,64]),('C',49152,256,[16,64])):
        for c in concurrency:
            yield dict(id=f'{suite}-{n}-{c}',lengths=[n],output=out,c=c,count=3*c)
    for rate in (0,4,6,8):
        yield dict(id=f'D-mix-{rate}',lengths=[4096,8192,16384,32768],output=512,c=16,count=64,rate=rate)
    yield dict(id='D-cache',lengths=[20480],output=512,c=16,count=64,rounds=4)
    for c in (256,384,512):
        yield dict(id=f'D-capacity-{c}',lengths=[4096],output=512,c=c,count=c)


def boundaries(page,chunk,buckets):
    if not page or not chunk:
        raise ValueError('runtime dimensions required')
    return sorted({x+d for x in {page,2*page,chunk,*buckets} for d in (-1,0,1) if x+d>0}
                  | {513,4095,16384,32768,49152,65536})


def budget(cell,context):
    n=max(cell['lengths'])+cell['output']+(cell.get('rounds',1)-1)*(cell['output']+128)
    if n>context:
        raise ValueError(f'need at least {n} tokens with output')
    return n*cell['c']


def schedule(cell):
    rng=random.Random(1214)
    offset=0.
    for i in range(cell['count']):
        if i and cell.get('rate'):
            offset+=rng.expovariate(cell['rate'])
        yield (i,cell['lengths'][i%len(cell['lengths'])],offset)


def token_ids(seed,n):
    # Reproducible base text-token range. Never read business or private data.
    rng=random.Random(seed)
    return [rng.randrange(1000,100000) for _ in range(n)]


def native(ids,target,rec):
    req=bench.request('generate',dict(input_ids=ids,stream=True,
            sampling_params=dict(temperature=0,max_new_tokens=target,ignore_eos=True)))
    blocks=[]
    rec.update(start=bench.clock(),length=len(ids),sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
               ok=False,blocks=blocks)
    meta={}
    output=[]
    done=False
    try:
        with urllib.request.urlopen(req,timeout=240) as response:
            for raw in response:
                t=bench.clock()
                if not raw.startswith(b'data:'):
                    continue
                data=raw[5:].strip()
                if data==b'[DONE]':
                    done=True
                    break
                event=json.loads(data)
                if 'error' in event:
                    raise RuntimeError('error in stream')
                meta=event['meta_info']
                count=meta.get('completion_tokens')
                if count and (not blocks or count>blocks[-1][1]):
                    blocks.append([t,count])
                if event.get('output_ids'):
                    output.extend(event['output_ids'])
        rec.update(actual_input=meta.get('prompt_tokens'),tokens=meta.get('completion_tokens'),
                   cached=meta.get('cached_tokens'),accept=meta.get('spec_accept_length'),
                   finish=meta.get('finish_reason'),done=done)
        rec['truncated']=rec['tokens']!=target
        rec['ok']=bool(done and blocks and rec['actual_input']==len(ids) and rec['finish']
                       and blocks[-1][1]==target and not rec['truncated'])
        if blocks:
            (a,u),(b,v)=blocks[0],blocks[-1]
            rec['ttft_ms']=(a-rec['start'])*1000
            if v>u:
                rec['tpot_ms']=(b-a)*1000/(v-u)
        return output[-target:]
    except Exception as exc:
        rec.update(error=type(exc).__name__,timeout=isinstance(exc,TimeoutError)
                   or isinstance(getattr(exc,'reason',None),TimeoutError))
        return []
    finally:
        rec['end']=bench.clock()
        rec['e2e_ms']=(rec['end']-rec['start'])*1000


def run_cell(cell,folder,context,token_capacity):
    """Caller owns an attached engine, pre-checked per-rank token pool and warmups."""
    if 'source' in cell:
        raise ValueError('A uses calibration.measure')
    if budget(cell,context)>token_capacity:
        raise ValueError('conservative token budget exceeded')
    folder=Path(folder)
    folder.mkdir(exist_ok=False)
    (folder/'cell.json').write_text(json.dumps(cell))
    histories={}
    rows=[]
    schedule_rows=list(schedule(cell))
    origin=bench.clock()
    def submit(item):
        i,n,delay=item
        lane=i%cell['c']
        ids=token_ids(1214+i,n)
        if cell.get('rounds') and i>=cell['c']:
            ids=histories[lane]+token_ids(1214+i,128)
        row=dict(index=i,target_offset=delay,client_ready=bench.clock()-origin)
        output=native(ids,cell['output'],row)
        row['actual_offset']=row['start']-origin
        if cell.get('rounds'):
            row['expected_reuse']=len(histories.get(lane,[]))
            row['reused']=row['cached'] if 'cached' in row else None
            row['ok']=row['ok'] and len(output)==cell['output'] and (
                row['expected_reuse']==0 or (row['reused'] or 0)>0)
            histories[lane]=ids+output
        return row
    with (folder/'requests.jsonl').open('x') as log, ThreadPoolExecutor(cell['c']) as pool:
        width=cell['count']//cell.get('rounds',1)
        for r in range(cell.get('rounds',1)):
            futures=[]
            for item in schedule_rows[r*width:(r+1)*width]:
                time.sleep(max(0,origin+item[2]-bench.clock()))
                futures.append(pool.submit(submit,item))
            for job in as_completed(futures):
                row=job.result()
                print(json.dumps(row),file=log,flush=True)
                rows.append(row)
            if not all(r['ok'] for r in rows):
                break
    elapsed=max(r['end'] for r in rows)-min(r['start'] for r in rows)
    summary=bench.summarize(rows,elapsed,bench.profile('quick'))
    summary.update(complete=summary['ok']==cell['count'],planned=cell['count'],target_concurrency=cell['c'])
    (folder/'summary.json').write_text(json.dumps(summary))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context',type=int,default=32768)
    args=parser.parse_args()
    for cell in cells():
        try:
            print(cell['id'],budget(cell,args.context),'tokens (upper bound)')
        except ValueError as exc:
            print(cell['id'],'skip',exc)
