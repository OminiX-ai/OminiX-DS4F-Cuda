#!/usr/bin/env python3
"""Generate an offline HTML from saved real measurements; no network or simulator."""
import json,pathlib,statistics,hashlib
R=pathlib.Path(__file__).resolve().parents[1]
def read(p):return json.loads((R/p).read_text())
i=read('reports/integration.json');e=read('reports/edge-cases.json');n=read('reports/numeric-check.json');s=read('reports/sdk-interop.json');g=read('reports/gpu-resources.json')
tests=[dict(t,evidence='reports/integration.json') for t in i['tests']]+[dict(t,evidence='reports/edge-cases.json') for t in e['tests']]
for t in s['tests']:tests.append(dict(id='SDK-'+t['transport'].upper(),status=t['status'],detail=t,evidence='reports/sdk-interop.json'))
for r in n['results']:
 for v in r['variants']:tests.append(dict(id=f"NUM-{r['sample']}-chunk{v['chunk']}",status=v['status'],detail={**v,'input_tokens':r['input_tokens']},evidence='reports/numeric-check.json'))
bench=[]
for cached in [False,True]:
 rows=[v for v in i['benchmark_samples'] if v['cache_read']==cached]
 bench.append(dict(cache_read=cached,n=len(rows),ttft=statistics.median(v['timing']['ttft_ms'] for v in rows),low=min(v['timing']['ttft_ms'] for v in rows),high=max(v['timing']['ttft_ms'] for v in rows),total=statistics.median(v['timing']['total_ms'] for v in rows),input_tokens=rows[0]['usage']['input_tokens'],cached_tokens=rows[0]['usage']['input_tokens_details']['cached_tokens']))
traces=[]
for label,cid in [('分块抢占与恢复','SCHED-02-chunk-preempt-resume'),('断线后的序列重放','CORE-04-reconnect-exact-replay'),('取消停止设备工作','SCHED-01-cancel-stops-cuda-work')]:
 d=next(t for t in tests if t['id']==cid)['detail']; tids={v for v in d.values() if isinstance(v,str) and v.startswith('tsk_')}
 if cid.endswith('replay'):tids={d['attach']['task_id']}
 if cid.endswith('work'):tids={d['terminal']['task_id']}
 events=[]
 for line in (R/'reports/protocol-trace.ndjson').read_text().splitlines():
  row=json.loads(line);v=row['message'];p=v.get('params',{})
  if row['direction']=='in' and v.get('method')=='task/event' and p.get('task_id') in tids:events.append(p)
 traces.append(dict(label=label,id=cid,events=events))
data=dict(version='0.1.0',report_revision='r1.1',maturity='L0',date='2026-12-13',tests=tests,behavior_count=len(i['tests'])+len(e['tests']),bench=bench,numeric=n,gpu=g,traces=traces)
(R/'reports/report-data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
values=dict(DATA=json.dumps(data,ensure_ascii=False).replace('</','<\\/'),BEHAVIOR=str(data['behavior_count']),CHECKS=str(len(tests)),PASSED=str(sum(t['status']=='pass' for t in tests)),FAILED=str(sum(t['status']!='pass' for t in tests)),COLD=str(bench[0]['ttft']),WARM=str(bench[1]['ttft']),PEAK=str(g['sampled_peak_mib']),ERROR=f"{max(v['relative_l2'] for r in n['results'] for v in r['variants']):.3g}")
out=(R/'docs/report-template.html').read_text()
for k,v in values.items():out=out.replace('@@'+k+'@@',v)
assert '@@' not in out
(R/'index.html').write_text(out)
print(json.dumps(dict(output='index.html',checks=len(tests),data_sha256=hashlib.sha256((R/'reports/report-data.json').read_bytes()).hexdigest())))
