"""Project-local foreground submission rehearsal. Check only unless --serve is explicit."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

OPS=Path(__file__).resolve().parent
MODEL_REPO=OPS.parents[1]
ROOT=MODEL_REPO.parent
LOCK=json.loads((ROOT/'OminiX-ds4f-SGLang-base/main-99420f1a.json').read_text())
SPEC=json.loads((MODEL_REPO/'configs/models/1214.json').read_text())


def locate():
    base=Path(os.environ.get('MODELS_DIR','/models'))
    name=SPEC['checkpoint'].split('/')[-1]
    for path in (base/name,base):
        if (path/'config.json').is_file():
            return path
    raise FileNotFoundError(name)


def check(model,checkout,full):
    if SPEC['revision']!=LOCK['revision'] or SPEC['checkpoint']!=LOCK['model']:
        raise ValueError('model lock mismatch')
    if subprocess.check_output(['git','-C',checkout,'rev-parse','HEAD'],text=True).strip()!=LOCK['commit']:
        raise ValueError('wrong SGLang revision')
    if subprocess.check_output(['git','-C',checkout,'status','--porcelain','--untracked-files=all']):
        raise ValueError('unclean upstream')
    for name in ('config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json','chat_template.jinja'):
        if hashlib.sha256((model/name).read_bytes()).hexdigest()!=SPEC['files'][name]:
            raise ValueError(name)
    for name,spec in SPEC['shards'].items():
        if (model/name).stat().st_size!=spec['bytes']:
            raise ValueError(name)
        if full:
            with (model/name).open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=spec['sha256_from_hub']:
                    raise ValueError(name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve',action='store_true')
    parser.add_argument('--timeout',type=int,default=1800)
    args=parser.parse_args()
    if socket.gethostname()!='arena-gpu1':
        raise RuntimeError('G1 only')
    checkout=ROOT/LOCK['checkout']
    model=locate()
    port=int(os.environ.get('SERVE_PORT','8000'))
    if not (1<=port<=65535 and args.timeout>0):
        raise ValueError('invalid port or timeout')
    start=time.monotonic()
    env=dict(os.environ,DEEPSEEK_MODEL_PATH=str(model),SGLANG_BASE_ROOT=str(checkout),
             SGLANG_PYTHON=sys.executable,PYTHONPATH=str(checkout/'python'),HF_HUB_OFFLINE='1',
             CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',PYTHONDONTWRITEBYTECODE='1',
             XDG_CACHE_HOME=str(ROOT/'.phase1/cache/rehearsal'))
    for k in ('SGLANG_API_KEY','SGLANG_ADMIN_API_KEY','DEEPSEEK_PROJECT_ROOT','OMX_CONTEXT'):
        env.pop(k,None)
    cmd=[sys.executable,'-B',str(MODEL_REPO/'scripts/start_ds4f.py'),'--engine','base',
         '--port',str(port),'--phase1-graphs','--seed','1214']
    if not args.serve:
        check(model,checkout,False)
        subprocess.run(cmd+['--dry-run'],env=env,check=True)
        print('metadata and sizes verified, worker launch and full shard digests pending')
        return
    if not sys.stdin.isatty() or os.tcgetpgrp(0)!=os.getpgrp():
        raise RuntimeError('attached launch only')
    import resources
    run=ROOT/'.phase1/run'
    run.mkdir(exist_ok=True,parents=True)
    locks=[(run/n).open('a') for n in ('plan.lock','gpu.lock')]
    for lock in locks:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',port))
    if not resources.idle(resources.snapshot()):
        raise RuntimeError('GPUs occupied')
    check(model,checkout,True)
    subprocess.run([sys.executable,'-B','-c',
        'import sglang,torch,triton,flashinfer,os,pathlib; assert torch.cuda.device_count()==8; '
        'assert pathlib.Path(sglang.__file__).resolve().is_relative_to(os.environ["PYTHONPATH"])'],
        env=env,check=True,timeout=90)
    if not resources.idle(resources.snapshot()):
        raise RuntimeError('GPUs occupied after validation')
    def stop(*_):
        raise SystemExit('interrupted')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,stop)
    child=subprocess.Popen(cmd,env=env,process_group=0)
    try:
        http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while time.monotonic()-start<args.timeout:
            if child.poll() is not None:
                raise RuntimeError(f'worker exited {child.returncode}')
            try:
                url=f'http://127.0.0.1:{port}'
                with http.open(url+'/health',timeout=4) as health:
                    assert health.status==200
                with http.open(url+'/v1/models',timeout=4) as reply:
                    if SPEC['checkpoint'] not in [d['id'] for d in json.load(reply)['data']]:
                        raise ValueError('model identity')
                print('ready_seconds',time.monotonic()-start,flush=True)
                raise SystemExit(child.wait())
            except OSError:
                time.sleep(2)
        raise TimeoutError('startup')
    finally:
        for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
            signal.signal(sig,signal.SIG_IGN)
        try:
            os.killpg(child.pid,signal.SIGTERM)
            child.wait(timeout=40)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL)
            child.wait()
        except ProcessLookupError:
            pass


if __name__=='__main__':
    main()
