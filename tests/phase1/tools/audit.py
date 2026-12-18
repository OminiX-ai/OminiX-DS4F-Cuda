"""Offline recheck of real reports. The caller supplies exported G1 and C0 roots."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import bench


def check_equal(a,b):
    if isinstance(a,float):
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9), (a,b)
    elif isinstance(a,dict):
        for k,v in a.items():
            check_equal(v,b[k])
    else:
        assert a==b,(a,b)


def audit(root,key):
    g1=root/'g1'/key
    c0=root/'c0'
    summary=json.loads((g1/'result.json').read_text())
    assert summary['id']==key and summary['ids_ok'] and summary['features_ok'] and summary['ok']
    if key.startswith('p1-'):
        assert summary['model']==bench.MODEL
        flags=summary['optimizations']['flags']
        assert flags['tp_size']==flags['ep_size']==8
        assert flags['disable_radix_cache'] is False and flags['speculative_algorithm']=='DSPARK'
        for when in ('allocation_start','allocation_end'):
            snap=summary[when]
            assert snap['own_compute']==list(range(8)) and not snap['other_compute']
        proof=summary['optimizations']
        assert all(x['ok'] for x in proof['prefix']) and proof['prefix'][1]['cached']>0
        for name in ('spec_verify_calls_total','prefill_cuda_graph','decode_cuda_graph'):
            assert proof['after'][name]-proof['before'].get(name,0)==proof['delta'][name]>0
        log=g1/'gpu.jsonl'
        if log.exists():
            for line in log.read_text().splitlines():
                record=json.loads(line)
                if record['stage'] in ('agent','http','oasp','probe'):
                    assert record['id']==key and record['own_compute']==list(range(8)) and not record['other_compute']
    expected=json.loads((bench.DATA/'encoding.json').read_text())
    assert len(summary['checks'])==len(expected)==5
    for check,source in zip(summary['checks'],expected):
        assert check['tokenize'] and check['actual'] and check['id']==source['id'] and check['prompt_ids']==source['ids'] and check['tokens']
    agent=c0/(key+'-agent')
    cases=summary['agent']['records']
    assert len(cases)==12 and all(r['ok'] for r in cases)
    assert [(x['id'],x['kind']) for x in cases]==[(x['id'],x['kind']) for x in json.loads((bench.DATA/'agent.json').read_text())]
    for row in cases:
        trace=agent/(row['id']+'.json')
        assert hashlib.sha256(trace.read_bytes()).hexdigest()==row['trace_sha256']
        item=json.loads(trace.read_text())
        assert item['ok'] and item['events']
        if 'receipts' in item:
            path=agent/row['id']/'tools.sqlite'
            with sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
                entries=db.execute('select file,value from receipts').fetchall()
                assert len(entries)==len(item['receipts'])
                for name,value in entries:
                    assert value in item['answer'] and (path.parent/name).read_text()==value
    if key.startswith(('p1-t1-','p1-diag-base-','p1-diag-opt-','p1-diag-repeat-')):
        assert 'http' not in summary and 'oasp' not in summary
        return dict(key=key,checks=5,agent=len(cases),smoke=True)
    hashes={}
    observations=[]
    for via,folder,metrics in [('http',g1/'http',summary['http']),('oasp',c0/(key+'-oasp'),summary['oasp']['metrics'])]:
        rows=[json.loads(r) for r in (folder/'requests.jsonl').read_text().splitlines()]
        load=json.loads((folder/'load.json').read_text())
        cfg=load['profile']
        assert cfg==bench.profile(summary['profile']) and load['via']==via
        assert len(rows)==len(cfg['cells'])*(cfg['warmup']+cfg['count'])
        assert len(metrics)==len(cfg['cells'])
        for cell,m in zip(cfg['cells'],metrics):
            chosen=[x for x in rows if [x['length'],x['concurrency']]==cell]
            assert all(x['ok'] and x['length']==x['actual_input'] and x['tokens']>0 for x in chosen)
            assert sum(x['warmup'] for x in chosen)==cfg['warmup']
            batch=sorted([x for x in chosen if not x['warmup']],key=lambda r:r['index'])
            assert [x['index'] for x in batch]==list(range(cfg['count']))
            for r in batch:
                t1=r['blocks'][0][0]
                check_equal((t1-r['start'])*1000,r['ttft_ms'])
                check_equal((r['end']-r['start'])*1000,r['e2e_ms'])
                last,l=r['blocks'][-1]
                first,f=r['blocks'][0]
                if l is not None and f is not None and l>f and last>first:
                    check_equal((last-first)*1000/(l-f),r['tpot_ms'])
                else:
                    assert r.get('tpot_ms') is None
                if via=='http':
                    assert r['done'] and r['finish'] and r['tokens']==cfg['output']
            digest=hashlib.sha256(''.join(r['sha256'] for r in batch).encode()).hexdigest()
            assert digest==m['inputs']==hashes.setdefault(str(cell),digest)
            sec=max(x['end'] for x in batch)-min(x['start'] for x in batch)
            assert m.get('percentile') in (None,'nearest-rank')
            stats=bench.summarize(batch,sec,cfg,legacy='percentile' not in m)
            check_equal(stats,m)
            assert stats['peak_inflight']==cell[1]
            observations.append(dict(via=via,cell=cell,count=len(batch),inputs=digest,peak=stats['peak_inflight']))
    return dict(key=key,checks=5,agent=len(cases),observations=observations)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run',nargs='+')
    ap.add_argument('--root',type=Path,default=bench.M/'reports/phase1')
    args=ap.parse_args()
    for key in args.run:
        print(json.dumps(audit(args.root,key),ensure_ascii=False))

