"""Observe G1 for this campaign only. Never touch the inference service."""
import json
from pathlib import Path
import re
import subprocess
import time
from link import P,save
from resources import query,snapshot

FIELDS='index,utilization.gpu,memory.used,power.draw,power.limit,clocks.current.sm,temperature.gpu'
DB=P/'records/plan.json'
REPORT=Path(__file__).with_name('report.py')


def capture(key,trial):
    state=snapshot('phase1-engine')
    data=sorted(query('gpu',FIELDS),key=lambda x:int(x[0]))
    if [int(r[0]) for r in data]!=list(range(8)):
        raise ValueError('unexpected GPU indices')
    info={}
    for k,name in enumerate(FIELDS.split(',')[1:],1):
        info[name]=[float(r[k]) if r[k].replace('.','',1).isdigit() else None for r in data]
    phase=next((v for k,v in [('end','cleanup'),('oasp','final'),('http','oasp'),('agent','http'),
        ('checks','agent'),('allocation_start','probe')] if k in trial),'load')
    return dict(id=key,ts=time.time(),stage=phase,**state,**info)


def observe(plan):
    key=plan.get('current',{}).get('id','')
    if plan.get('phase')!='RUNNING' or not re.fullmatch(r'p1-[a-z0-9-]+',key):
        return
    folder=DB.parent/key
    source=folder/'result.json'
    if not source.exists():
        return
    row=capture(key,json.loads(source.read_text()))
    with (folder/'gpu.jsonl').open('a') as out:
        print(json.dumps(row,allow_nan=False),file=out)
    save(DB.parent/'evidence/gpu-latest.json',row)


def main():
    rendered=0
    while True:
        try:
            plan=json.loads(DB.read_text()) if DB.exists() else {}
            terminal=plan.get('phase') in ('REVIEW','BLOCKED','DONE','NO_GAIN')
            observe(plan)
            if terminal or time.monotonic()-rendered>=30:
                subprocess.run(['/usr/bin/python3','-B',str(REPORT),'--live'],timeout=25,check=True)
                rendered=time.monotonic()
            if terminal:
                return
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            print(time.time(),type(exc).__name__,str(exc)[:125],flush=True)
        time.sleep(5)


if __name__=='__main__':
    main()

