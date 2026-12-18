"""One attached pure-upstream diagnostic, isolated from the frozen queue."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

OPS=Path(__file__).resolve().parent
M=OPS.parents[1]
W=M.parent
P=W/'.phase1'
sys.path[:0]=[str(OPS),str(M/'tests/phase1/tools')]
import arena_runtime as ar
import bench, link, resources, supervisor as ctl, trial

LOCK=json.loads((W/'OminiX-ds4f-SGLang-base/main-99420f1a.json').read_text())
FIELDS=set("""attn_dp_size dp_size tp_size ep_size enable_dp_lm_head context_length max_running_requests
chunked_prefill_size max_prefill_tokens mem_fraction_static enable_deepseek_v4_fp4_indexer fp8_gemm_runner_backend
moe_runner_backend attention_backend kv_cache_dtype page_size max_total_num_tokens max_req_input_len
max_req_len prefill_decode_interval prefill_decode_interval_min_bs engram_config random_seed
cuda_graph_config""".split())


def effective(info):
    result={}
    def walk(obj):
        for k,v in obj.items():
            if k in FIELDS:
                result[k]=v
            elif isinstance(v,dict):
                walk(v)
    walk(info)
    result['schedulers']=len(info.get('internal_states',[]))
    return result


def probe_profile(folder):
    target=folder/'traces'
    target.mkdir()
    data={'output_dir':str(target),'activities':['GPU'],'num_steps':3,
          'profile_by_stage':True,'with_stack':False,'record_shapes':False}
    req=urllib.request.Request(bench.HOST+'start_profile',data=json.dumps(data).encode(),
            headers={'Authorization':'Bearer '+os.environ['SGLANG_ADMIN_API_KEY'],'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as res:
        assert res.status==200
    def one(i):
        text,digest=bench.prompt(8192,'trace-1214-'+str(i))
        rec=dict(length=8192,sha256=digest)
        bench.send(text,64,rec)
        return {k:v for k,v in rec.items() if k!='text'}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(one,range(4)))
    link.save(folder/'profile-requests.json',rows)
    traces=sorted(f.name for f in target.glob('*.trace.json.gz') if f.stat().st_size>0)
    return dict(files=traces,success=sum(r['ok'] for r in rows),total=len(rows))


def readiness():
    if not __debug__ or os.getenv('OMX_ARENA')!='1' or socket.gethostname()!='arena-gpu1':
        raise RuntimeError('contestant G1 only, normal Python assertions required')
    assert W==Path('/scratch/submission/larry_cx')==Path.cwd()
    checkout=W/LOCK['checkout']
    assert Path(os.environ['SGLANG_BASE_ROOT']).resolve()==checkout
    assert Path(os.environ['PYTHONPATH']).resolve()==checkout/'python'
    def git(*args):
        return subprocess.check_output(['git','-C',checkout,*args],text=True).strip()
    assert git('rev-parse','HEAD')==LOCK['commit'] and git('rev-parse','HEAD^{tree}')==LOCK['tree']
    assert not git('status','--porcelain','--untracked-files=all')
    model=Path(os.environ['DEEPSEEK_MODEL_PATH'])
    assert (model/'.verified').read_text().strip()==LOCK['revision']
    assert (P/'run/baseenv.ready').is_file() and (bench.TLS_DIR/'engine.key').is_file()
    assert (model/'config.json').is_file() and bench.MODEL==LOCK['model']
    assert hashlib.sha256((P/'jobs/foreground_v2.py').read_bytes()).hexdigest()=='cab445632c752b43fca06225421e7d91254a010dd4152f4b918db430b10fe623'
    sys.path.insert(0,str(P/'jobs'))
    import foreground_v2 as fg
    state=json.loads(ctl.DB.read_text())
    assert state['phase']=='PAUSED' and not state['current'] and state['campaign']==fg.campaign
    assert state['first_acquired']+ctl.LIMIT-time.time()>1800
    assert not ar.members('gateway') and not ar.members(ctl.UNIT) and resources.idle(resources.snapshot())
    return fg


def main(key):
    match=re.fullmatch(r'p1-main-99420f1a-(tp8|dp8)-([0-9]+)',key)
    if not match or not sys.stdin.isatty() or os.tcgetpgrp(0)!=os.getpgrp():
        raise RuntimeError('one unique trial in an attached terminal required')
    lock=(P/'run/plan.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fg=readiness()
    dp=8 if match[1]=='dp8' else 1
    args=['--seed','1214']+(['--attention-dp','8','--dp-lm-head'] if dp==8 else [])
    os.environ['OMX_CONTEXT']='32768'
    os.environ['SGLANG_ADMIN_API_KEY']=secrets.token_hex(32)
    ref=json.loads((P/'records/p1-b0-seed-12/result.json').read_text())
    folder=P/'records'/key
    assert not (P/'logs'/(key+'.log')).exists()
    folder.mkdir()
    out=dict(id=key,start=time.time(),model=bench.MODEL,seed=1214,profile='diagnostic',ok=False,
             code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),lock=LOCK,args=args,
             requested=dict(global_chunk=8192,rank_chunk=8192//dp,attention_dp=dp,replicas=1))
    def record():
        link.save(folder/'result.json',out)
    record()
    ar.spawn=fg.spawn
    def interrupt(*_):
        raise SystemExit('attached control interrupted')
    signals=(signal.SIGHUP,signal.SIGTERM,signal.SIGINT,signal.SIGUSR1,signal.SIGALRM)
    done=threading.Event()
    watch=threading.Thread(target=fg.live,args=(done,key))
    for sig in signals:
        signal.signal(sig,interrupt)
    signal.alarm(1750)
    try:
        watch.start()
        ar.launch(key,'base',args)
        trial.wait_ready(ctl.UNIT,key)
        out['ready_s']=time.time()-out['start']
        info=bench.api('server_info')
        active=out['effective']=effective(info)
        flags=bench.runtime_flags(info)
        out['allocation_start']=resources.verify(ctl.UNIT,flags)
        record()
        print('READY',out['ready_s'],{k:v for k,v in active.items() if k!='cuda_graph_config'})
        expected=dict(dp_size=1,attn_dp_size=dp,context_length=32768,chunked_prefill_size=8192//dp,
                      random_seed=1214,enable_deepseek_v4_fp4_indexer=True,
                      fp8_gemm_runner_backend='flashinfer_cutlass')
        assert all(active.get(k)==v for k,v in expected.items())
        assert dp==1 or (active['enable_dp_lm_head'] and active['schedulers']==dp)
        assert flags['prefill_max']==8192//dp and flags['decode_max']==128
        assert flags['speculative_dspark_block_size']==5 and flags['enable_cache_report']
        assert 'cpu' in str(active['engram_config']) and 'per_node' in str(active['engram_config'])
        proof=out['optimizations']=bench.probe(route=0 if dp>1 else None)
        out['checks']=bench.check()
        out['same_greedy']=ctl.compare(ref,out)
        out['features_ok']=bench.validate(proof)
        record()
        print('PROBE',out['same_greedy'],proof['verified'],proof['delta'])
        assert out['same_greedy'] and all(x['actual'] and x['tokenize'] for x in out['checks'])
        assert out['features_ok']
        out['http_start']=time.time()
        out['http']=bench.run('quick',folder/'http','http',0)
        out['http_end']=time.time()
        out['post_quick']=bench.counters()
        record()
        assert len(out['http'])==len(ref['http'])==2
        assert all(a['ok']==a['sent']==16 and a['inputs']==b['inputs'] and a['peak_inflight']==a['concurrency']
                   for a,b in zip(out['http'],ref['http']))
        out['allocation_end']=resources.verify(ctl.UNIT,flags)
        assert not resources.conflict(folder)
        out['ok']=True
        record()
        if dp==1:
            try:
                out['profiling']=probe_profile(folder)
            except Exception as exc:
                out['profile_error']=type(exc).__name__
            print('PROFILE',out.get('profile_error'),len(out.get('profiling',{}).get('files',[])))
        if resources.conflict(folder):
            raise RuntimeError('ownership changed')
    except BaseException as exc:
        out.update(error=type(exc).__name__,ok=False)
        raise
    finally:
        for sig in signals:
            signal.signal(sig,signal.SIG_IGN)
        signal.alarm(0)
        done.set()
        if watch.ident:
            watch.join()
        out['end']=time.time()
        try:
            record()
        finally:
            if ctl.UNIT in ar.CHILDREN:
                ar.stop(ctl.UNIT)
        out['after_stop']=resources.snapshot()
        record()
        print('END',key,out['ok'],out['after_stop'])


if __name__=='__main__':
    if sys.argv[1]=='check':
        readiness()
        print('preflight OK',LOCK['commit'])
    else:
        main(sys.argv[1])
