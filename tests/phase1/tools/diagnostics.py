"""Offline rank and telemetry diagnostics. Never export prompts, operator inputs or credentials."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys


def telemetry(rows,start,end,output):
    rows=sorted(rows,key=lambda r:r['ts'])
    if not rows or not output or start>=end:
        return None
    energy=0
    covered=0
    util=[0.]*8
    clocks=[0.]*8
    peak=[0.]*8
    for a,b in zip(rows,rows[1:]):
        x,y=a['ts'],b['ts']
        lo,hi=max(x,start),min(y,end)
        if hi<=lo:
            continue
        if y-x>12 or any(r.get('other_compute') or r.get('own_compute')!=list(range(8)) for r in [a,b]):
            return None
        for i in range(8):
            def area(field):
                u,v=a[field][i],b[field][i]
                return (hi-lo)*(u+(v-u)*((hi+lo)/2-x)/(y-x))
            if any(r[field][i] is None for r in (a,b) for field in
                   ('power.draw','clocks.current.sm','utilization.gpu','memory.used')):
                return None
            energy+=area('power.draw')
            util[i]+=area('utilization.gpu')
            clocks[i]+=area('clocks.current.sm')
            peak[i]=max(peak[i],a['memory.used'][i],b['memory.used'][i])
        covered+=hi-lo
    if abs(covered-(end-start))>1e-4:
        return None
    return dict(seconds=covered,joules=energy,j_per_output=energy/output,output=output,
                avg_power_w=energy/covered,sm_mhz=[c/covered for c in clocks],
                adjacent_peak_mib=peak,util_spread_pp=(max(util)-min(util))/covered)


def trace(path):
    durations=Counter()
    counts=Counter()
    ranges=[]
    with gzip.open(path,'rt') as data:
        content=json.load(data)
        for item in content['traceEvents']:
            if item.get('cat') not in ('kernel','gpu_memcpy','gpu_memset') or 'dur' not in item:
                continue
            name=item['name']
            durations[name]+=item['dur']
            counts[name]+=1
            ranges.append((item['ts'],item['ts']+item['dur']))
    if not ranges:
        return dict(file=path.name,kernels=0)
    busy=0
    limit=0
    for a,b in sorted(ranges):
        busy+=max(0,b-max(a,limit))
        limit=max(b,limit)
    return dict(file=path.name,kernels=len(ranges),sum_us=sum(durations.values()),busy_us=busy,
                span_us=limit-min(r[0] for r in ranges),top=[dict(name=k[:195],total_us=v,n=counts[k])
                for k,v in durations.most_common(20)])


def report(folder):
    folder=Path(folder)
    meta=json.loads((folder/'result.json').read_text())
    rows=[json.loads(x) for x in (folder/'gpu.jsonl').read_text().splitlines()]
    diag={'id':meta['id'],'peak_mib':[max(r['used_MiB'][i] for r in rows) for i in range(8)],
          'other_compute':any(r.get('other_compute') for r in rows)}
    if 'http_end' in meta:
        raw=[json.loads(x) for x in (folder/'http/requests.jsonl').read_text().splitlines()]
        diag['quick_including_warmups']=telemetry(rows,meta['http_start'],meta['http_end'],
                sum(r['tokens'] for r in raw if r['ok']))
    diag['profiles']=[trace(p) for p in sorted((folder/'traces').glob('*.trace.json.gz'))]
    return diag


if __name__=='__main__':
    print(json.dumps(report(sys.argv[1]),allow_nan=False))
