"""Regenerate a standalone, offline report from allowlisted evidence only."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/phase1'
CST=timezone(timedelta(hours=8))


def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def activity(path):
    if not path.exists():
        return None
    n=busy=foreign=incomplete=0
    for line in path.read_text().splitlines():
        try:
            row=json.loads(line)
        except json.JSONDecodeError:
            incomplete+=1
            continue
        if row['stage'] not in ('http','oasp'):
            continue
        n+=1
        if row['own_compute']!=list(range(8)) or row['other_compute']:
            foreign+=1
        elif all(v and v>0 for v in row['utilization.gpu']):
            busy+=1
    return dict(samples=n,busy=busy,foreign=foreign,incomplete=incomplete)


def compare_checks(a,b):
    """Report input and output agreement separately. Missing outputs never count."""
    pairs=list(zip(a['checks'],b['checks']))
    inputs=sum(x['id']==y['id'] and bool(x['prompt_ids']) and x['prompt_ids']==y['prompt_ids']
               for x,y in pairs)
    outputs=sum(x['id']==y['id'] and bool(x.get('tokens')) and x['tokens']==y.get('tokens')
                for x,y in pairs)
    return dict(left=a['id'],right=b['id'],inputs=inputs,outputs=outputs,
                complete=len(a['checks'])==len(b['checks'])==5)


def collect(data):
    metrics=[]
    for line in (ROOT/'docs/metrics.md').read_text().splitlines():
        if line.startswith('| '):
            cols=[c.strip() for c in line.strip('|').split('|')]
            if len(cols)==6 and re.fullmatch(r'(AG-\d|A0\d|INF-\d|RES-\d|KV-\d|E3\.4)',cols[1]):
                metrics.append(cols)
    assert len(set(r[1] for r in metrics))==15
    plan=data/'plan.json'
    plan_bytes=plan.read_bytes() if plan.is_file() else b''
    state=json.loads(plan_bytes) if plan_bytes else {}
    review=read(OUT/'review.json',{})
    parent=state.get("diagnosis",{}).get("parent_sha256")
    old_version=review.get("version_check") if parent and review.get("plan_sha256")==parent else None
    # A dated host observation must never describe a later scheduling state.
    if review.get('plan_sha256')!=hashlib.sha256(plan_bytes).hexdigest():
        review={}
    invalid={a['id']:a['resource_conflict'] for entry in state.get('runs',{}).values()
             for a in entry.get('attempts',[]) if 'resource_conflict' in a}
    devices=state.get('current',{}).get('used_MiB',[])
    measured=state.get('updated')
    if not devices:
        initial=read(data/'evidence/acquisition.json',{})
        measured=initial.get('observed_at')
        devices=initial.get('gpus',{}).get('used_MiB',[])
    latest=read(data/'evidence/gpu-latest.json',{})
    if latest.get('ts',0)>(measured or 0):
        devices=latest['used_MiB']
        measured=latest['ts']
    else:
        latest={}
    observed=datetime.fromtimestamp(measured,CST).strftime('%m-%d %H:%M:%S') if measured else '待验'
    kernel=[]
    if (data/'kernel.jsonl').exists():
        kernel=[json.loads(r) for r in (data/'kernel.jsonl').read_text().splitlines()]
    runs=[]
    records={}
    for file in sorted(data.glob('*/result.json'),key=lambda f:f.stat().st_mtime):
        row=read(file)
        key=row.get('id','')
        if not re.fullmatch(r'[a-z0-9-]+',key) or not row.get('unit'):
            continue
        if key.startswith(('smoke4','on4')):
            continue
        if key in invalid:
            row=dict(row,ok=False,error='外部进程占用 GPU '+str(invalid[key]['gpus'])+'，该轮作废，等待独占后重测。')
        records[key]=row
        checks=row.get('checks',[])
        agent=row.get('agent',{})
        cases=agent.get('records',[])
        problems=[str(row[k]) for k in ('error','probe_error','http_error') if row.get(k)]
        problems.extend(str(x['error']) for x in (agent,row.get('oasp',{})) if x.get('error'))
        problems.extend(x['id']+' '+x.get('error','')[:96] for x in cases if not x['ok'])
        runs.append(dict(key=key,activity=activity(file.parent/'gpu.jsonl'),unit=row['unit'],profile=row['profile'],ok=row['ok'],ended='end' in row,
            tp=8 if key.startswith('p1-') else 4,interrupted=key=='base4cg' and 'end' not in row,
            ids=sum(x['tokenize'] and x['actual'] for x in checks) if checks else None,
            cases=len(cases),passed=sum(x['ok'] for x in cases),
            err=' · '.join(problems)[:600],proof=row.get('optimizations',{}),
            http=row.get('http',[]),oasp=row.get('oasp',{}).get('metrics',[])))
    runs.sort(key=lambda r:r['tp'],reverse=True)
    activity_by_id={r["key"]:r["activity"] or {} for r in runs}
    matched=[]
    comparisons=[]
    for prefix,left,right in [('TP8 初测','p1-b0-','p1-b1-'),('TP8 种子 1214','p1-b0-seed-','p1-b1-seed-')]:
        pair=[next((r for k,r in records.items() if k.startswith(x) and r['ok'] and ('-seed-' in k)==('-seed-' in x)),None) for x in [left,right]]
        if not all(pair):
            continue
        a,b=pair
        comparison=compare_checks(a,b)
        comparisons.append(comparison)
        equal=comparison['complete'] and comparison['inputs']==comparison['outputs']==5
        flags=[dict(x['optimizations']['flags']) for x in pair]
        seeds=read(data/'evidence/seeds.json',{})
        for item,f in zip(pair,flags):
            if 'random_seed' not in f and item['id'] in seeds:
                f['random_seed']=seeds[item['id']]
        same_config=flags[0]==flags[1] and 'random_seed' in flags[0]
        for route in ('http','oasp'):
            arms=[x['http'] if route=='http' else x['oasp']['metrics'] for x in pair]
            for x,y in zip(*arms):
                inputs=x['inputs']==y['inputs']
                valid=(inputs and equal and same_config and x['sent']==y['sent']
                       and x['length']==y['length'] and x['concurrency']==y['concurrency']
                       and not any(activity_by_id[r['id']].get('foreign') for r in pair)
                       and x['peak_inflight']==y['peak_inflight']==y['concurrency'])
                matched.append(dict(tp=prefix,via=route,cell=[x['length'],x['concurrency']],
                                    inputs=inputs,greedy=bool(equal),config=same_config,
                                    b0=x['tok_s'],b1=y['tok_s'],
                                    pct=(y['tok_s']/x['tok_s']-1)*100 if valid and x['tok_s']>0 else None))
    mismatches=[]
    for group in ('','seed-'):
        refs=[]
        for name in ('t1','b0','b1'):
            pattern=r'p1-'+name+'-'+group+r'\d+'
            refs.append(next((r for k,r in records.items() if re.fullmatch(pattern,k) and r['ok']),None))
        for i,j in [(0,1),(0,2),(1,2)]:
            a,b=refs[i],refs[j]
            if not a or not b:
                continue
            for x,y in zip(a['checks'],b['checks']):
                if x['tokens']==y['tokens']:
                    continue
                left,right=x['tokens'],y['tokens']
                n=next((k for k,(l,r) in enumerate(zip(left,right)) if l!=r),min(len(left),len(right)))
                mismatches.append([a['id'],b['id'],x['id'],n+1,left[n] if n<len(left) else 'EOS',
                    right[n] if n<len(right) else 'EOS'])
    build=data/'evidence/tools8.log'
    text=build.read_text() if build.exists() else ''
    launch=data/'evidence/launch28.txt'
    launch_ok=launch.exists() and 'Ran 28 tests' in launch.read_text() and launch.read_text().rstrip().endswith('OK')
    gate=data/'evidence/kernel1.log'
    gate_log=gate.read_text() if gate.exists() else ''
    gate_ok='Ran 2 tests' in gate_log and '\nOK\n' in gate_log and gate_log.rstrip().endswith('exit=0')
    test_data=ROOT/'tests/phase1/data'
    suite=read(test_data/'suite127.json',{})
    datasets=(all((test_data.parent/f).is_file() for f in ('tools/agent.py','tools/bench.py','tools/audit.py',
               'harbor/bench-agent-suite.sh','harbor/bench_oasp_kv_pressure.py','harbor/bench_octos.py')) and
              len(read(test_data/'encoding.json',[]))==5 and len(read(test_data/'agent.json',[]))==12 and
              len(set(sum(suite.values(),[])))==127 and
              all((cfg.get('count'),len(cfg.get('cells',[])),cfg.get('pairs'))==(n,cells,pairs)
                  for key,n,cells,pairs in [('quick',16,2,1),('formal',128,4,3)]
                  for cfg in [read(test_data/f'{key}.json',{})]))
    prefill=read(OUT/'prefill.json',{}).get('rows',[])
    if not any(c['left']=='p1-b0-seed-7' and c['right']=='p1-b1-seed-8' for c in comparisons):
        prefill=[]
    return dict(review=review,prior_version=old_version,prefill=prefill,comparisons=comparisons,mismatches=mismatches,time=datetime.now(CST).strftime('%Y-%m-%d %H:%M:%S'),state=state,latest=latest,devices=devices,observed=observed,metrics=metrics,matched=matched,
        history=read(OUT/'history.json',[]),kernel=kernel,runs=runs,
        source=read(data/'evidence/source.json',{}),audited=(OUT/"audit.jsonl").is_file() and data==OUT/"g1",raw=os.path.relpath(data,OUT)+'/',datasets=datasets,build=launch_ok and gate_ok and '7 passed' in text and 'Ran 13 tests' in text and 'Ran 23 tests' in text and text.rstrip().endswith('exit=0') and bool(kernel))


def render(live=False):
    root=ROOT.parent/'.phase1/records' if live else OUT/'g1'
    if live and read(root/'plan.json', {}).get('campaign') == 'arena-gpu1-20261218':
        from arena_report import write
        write(root, OUT/'index.html')
        return
    payload=json.dumps(collect(root),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    template=(Path(__file__).parent/'report.html').read_text()
    temp=OUT/f'.index.{os.getpid()}.tmp'
    temp.write_text(template.replace('/*DATA*/',payload))
    temp.replace(OUT/'index.html')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--live',action='store_true')
    render(p.parse_args().live)
