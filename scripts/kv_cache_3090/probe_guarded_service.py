#!/usr/bin/env python3
"""Verify prompt-order findings on an existing vLLM-compatible local service.
Does not flush shared caches or apply the custom HF minimum-reuse policy.
"""
import argparse
import json
import time
import urllib.request
import uuid
from pathlib import Path
from sparse_qa_probe import normalize


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--url',default='http://127.0.0.1:18080')
    p.add_argument('--model',default='gaac-qwen3-4b')
    p.add_argument('--tokenizer',help='Local tokenizer path; enables per-pair unique system prefix')
    args=p.parse_args()
    source=json.loads(Path(args.input).read_text())
    tokenizer=None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    result={'kind':'native_service_prompt_order_check','records':[],
        'limitations':['six selected cases; old/current are NOT guaranteed cold/warm',
        'APC enabled throughout; no cache reset or off comparison',
        'custom 128-token minimum reuse and injected identity guards are NOT applied to service'],
        'pair_isolation':bool(tokenizer)}
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    for ci in [0,2,4,18,20,22]:
        case=next(c for c in source['cases'] if c['id']==ci)
        for layout in ['task_first','documents_first']:
            pair_id=uuid.uuid4().hex
            salt=tokenizer.encode('Experiment identifier: '+pair_id+'\n',add_special_tokens=False) if tokenizer else []
            header=tokenizer.encode('<|im_start|>system\n',add_special_tokens=False) if tokenizer else []
            for phase,key in [('old','old_token_ids'),('current','new_token_ids')]:
                ids=case['layouts'][layout][key]
                if tokenizer:
                    if ids[:len(header)]!=header: raise RuntimeError('Unexpected chat header')
                    ids=ids[:len(header)]+salt+ids[len(header):]
                data={'model':args.model,'prompt':ids,
                    'temperature':0,'max_tokens':32,'stream':True,'stream_options':{'include_usage':True}}
                request=urllib.request.Request(args.url.rstrip('/')+'/v1/completions',
                    data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
                start=time.perf_counter(); first=None; usage=None; answer=''; finish=None
                with urllib.request.urlopen(request,timeout=120) as response:
                    for raw in response:
                        if not raw.startswith(b'data: '): continue
                        payload=raw[6:].strip()
                        if payload==b'[DONE]': break
                        item=json.loads(payload)
                        if item.get('usage'): usage=item['usage']
                        for choice in item.get('choices',[]):
                            text=choice.get('text','')
                            if text and first is None: first=time.perf_counter()-start
                            answer+=text
                            if choice.get('finish_reason'): finish=choice['finish_reason']
                elapsed=time.perf_counter()-start
                if first is None or usage is None: raise RuntimeError('Missing content/usage')
                row={'case_id':ci,'family':case['family'],'layout':layout,'phase':phase,
                    'pair_id':pair_id,'isolation_tokens':len(salt),
                    'answer':answer.strip(),'ttft_ms':first*1000,'e2e_ms':elapsed*1000,'usage':usage,
                    'finish_reason':finish,'expected':case['expected'] if phase=='current' else None,
                    'pass':normalize(answer)==normalize(case['expected']) and finish=='stop' if phase=='current' else None}
                result['records'].append(row)
                output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
                print(json.dumps(row),flush=True)


if __name__=='__main__': main()
