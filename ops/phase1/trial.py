"""Run the same model, OASP and optional benchmark checks on an already owned service."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from link import P,save
from resources import verify,conflict
ROOT=P.parent/'OminiX-ds4f-Cuda'
sys.path.insert(0,str(ROOT/'tests/phase1/tools'))
import bench


def switch(action, unit):
    if os.getenv("OMX_ARENA") == "1":
        import arena_runtime
        return arena_runtime.switch(action, unit)
    subprocess.run(['systemctl','--user',action,'omx-'+unit+'.service'],check=True,timeout=90)


def active(unit):
    if os.getenv("OMX_ARENA") == "1":
        from arena_runtime import mainpid
        return bool(mainpid(unit))
    return subprocess.run(['systemctl','--user','is-active','--quiet','omx-'+unit+'.service']).returncode==0


def wait_ready(unit,key):
    limit=time.monotonic()+2100
    while time.monotonic()<limit:
        if conflict(P/'records'/key):
            raise RuntimeError('GPU ownership changed during loading')
        if not active(unit):
            raise RuntimeError(f'{unit} stopped, inspect .phase1/logs/{key}.log')
        try:
            models=bench.api("v1/models")["data"]
            assert any(m['id']==bench.MODEL for m in models)
            return
        except OSError:
            time.sleep(4)
    raise TimeoutError('engine readiness')


def submit(key,kind,profile="quick",rnd=0,**extra):
    dst=P/'outbox'/(key+'.json')
    if not dst.exists():
        save(P/'inbox/current.json',dict(id=key,kind=kind,profile=profile,round=rnd,**extra))
    limit=time.monotonic()+(7200 if profile=='formal' else 1800)
    while not dst.exists():
        if time.monotonic()>limit:
            raise TimeoutError(key)
        time.sleep(2)
    return json.loads(dst.read_text())


def trial(key,unit,profile='quick',rnd=0,perf=True):
    path=P/'records'/key
    path.mkdir(exist_ok=True,parents=True)
    output={'id':key,'unit':unit,'start':time.time(),'profile':profile,'ok':False}
    def record():
        save(path/'result.json',output)
    record()
    try:
        wait_ready(unit,key)
        output['devices']=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,driver_version','--format=csv'],text=True)
        if os.getenv("OMX_ARENA") == "1":
            from arena_runtime import mainpid
            output['engine_pid']=str(mainpid(unit))
        else:
            output['engine_pid']=subprocess.check_output(['systemctl','--user','show','-p','MainPID','--value','omx-'+unit],text=True).strip()
        output['model']=bench.MODEL
        flags=bench.runtime_flags(bench.api('server_info'))
        if '-seed-' in key and flags.get('random_seed')!=1214:
            raise RuntimeError('fixed seed not reflected by the running engine')
        output['allocation_start']=verify(unit,flags)
        record()
        try:
            output['optimizations']=bench.probe()
        except Exception as exc:
            output['probe_error']=str(exc)[:300]
        record()
        output['checks']=bench.check()
        output['ids_ok']=all(i['tokenize'] and i['actual'] and i.get('tokens') for i in output['checks'])
        record()
        print(key,'encoding',output['ids_ok'],flush=True)
        switch("restart","gateway")
        for _ in range(60):
            try:
                socket.create_connection(('127.0.0.1',18193),timeout=1).close()
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("gateway failed to start")
        output['agent']=submit(key+'-agent','agent')
        print(key,'agent',output['agent']['ok'],flush=True)
        record()
        if perf:
            try:
                output['http']=bench.run(profile,path/'http','http',rnd)
            except Exception as exc:
                output['http_error']=str(exc)[:300]
            record()
            output['oasp']=submit(key+'-oasp','oasp',profile,rnd)
            record()
        if key.startswith('p1-diag-'):
            # Separate probes after the normal requests. Do not credit the
            # diagnostic requests for graph replay or speculative verification.
            from greedy_trace import capture
            output['features_ok']='optimizations' in output and bench.validate(output['optimizations'])
            record()
            output['trace']=capture(output['checks'])
            record()
        output['allocation_end']=verify(unit,bench.runtime_flags(bench.api('server_info')))
        if conflict(path):
            raise RuntimeError('discarding shared GPU trial')
        if 'features_ok' not in output:
            output['features_ok']='optimizations' in output and bench.validate(output['optimizations'])
        output['ok']=output['features_ok'] and output['ids_ok'] and output['agent']['ok'] and (
            not perf or (bool(output.get('http')) and all(not r['failed'] for r in output['http']) and output['oasp']['ok']))
    except Exception as e:
        output['error']=f'{type(e).__name__}: {e}'[:400]
        raise
    finally:
        output['end']=time.time()
        record()
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('unit')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    sys.exit(0 if trial(args.key,args.unit,perf=not args.smoke)['ok'] else 1)
