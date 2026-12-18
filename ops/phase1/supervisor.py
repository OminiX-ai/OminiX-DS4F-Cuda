"""Restartable G1 supervisor. C0 proposes bounded config patches and scores raw OASP."""
import json
from pathlib import Path
import os
import signal
import subprocess
import time
from trial import ROOT,P,active,switch,save,submit,trial
from planner import PATCHES
from resources import snapshot, idle, conflict

DB=P/'records/plan.json'
UNIT='phase1-engine'
LIMIT=48*3600
DEFAULT=[]
GATE_REASON='T1/T2, B0 or B1 incomplete, or greedy ID mismatch'
SEED=1214


def stop():
    if os.getenv("OMX_ARENA") == "1":
        for unit in ("gateway",UNIT):
            switch("stop",unit)
        return
    if not active(UNIT):
        return
    for name in ('gateway',UNIT):
        if active(name):
            switch('stop',name)


def terminate(*_):
    raise SystemExit(0)


def persist(state,phase,**details):
    state.update(phase=phase,current=details,updated=time.time())
    save(DB,state)
    script=ROOT/'ops/phase1/report.py'
    if script.exists():
        subprocess.run(['/usr/bin/python3','-B',str(script),'--live'],timeout=30,check=False)


def log(state,kind,**details):
    event=dict(recorded=time.time(),event=kind,**details)
    print(json.dumps(event,ensure_ascii=False),flush=True)
    state['history'].append(event)
    save(DB,state)


def launch(key,engine,args):
    if engine=='base':
        subprocess.run(['bash',str(ROOT.parent/'OminiX-ds4f-SGLang-base/scripts/sglang_repro/pin_1214.sh')],check=True)
    if os.getenv("OMX_ARENA") == "1":
        from arena_runtime import launch as arena_launch
        return arena_launch(key,engine,args)
    subprocess.run(['systemd-run','--user','--unit=omx-'+UNIT,'--collect',
        '-p','UMask=0077','-p','WorkingDirectory='+str(P.parent),'-p','RuntimeMaxSec=21600',
        '-p','StandardOutput=append:'+str(P/'logs'/(key+'.log')),'-p','StandardError=inherit',
        '/bin/bash',str(ROOT/'ops/phase1/engine.sh'),engine,*args],check=True,timeout=30)


def run(state,name,engine='opt',args=DEFAULT,profile='quick',rnd=0,smoke=False):
    if state.get('calibration'):
        name+='-seed'
        args=[*args,'--seed',str(SEED)]
    row=state['runs'].setdefault(name,dict(attempts=[],engine=engine,args=args,profile=profile,round=rnd))
    if (row['args'],row['engine'],row['profile'],row['round'])!=(args,engine,profile,rnd):
        raise ValueError('run configuration changed')
    while True:
        if row['attempts']:
            last=row['attempts'][-1]
            result=P/'records'/last['id']/'result.json'
            external=conflict(result.parent)
            if external and 'resource_conflict' not in last:
                last.update(ok=False,resource_conflict=external,error='external GPU compute during attempt')
                log(state,'conflict',**last)
            if result.exists() and not external:
                item=json.loads(result.read_text())
                if item.get('ok'):
                    last['ok']=True
                    return item
            if 'ok' not in last:
                log(state,'interrupted',name=last['id'])
                last.update(ok=False,error='interrupted')
        if sum('resource_conflict' not in a for a in row['attempts'])>=2:
            log(state,'blocked',name=name)
            return None
        stop()
        while True:
            if 'first_acquired' in state and time.time()-state['first_acquired']>LIMIT:
                raise TimeoutError('wall time budget')
            status=snapshot()
            if idle(status):
                if 'first_acquired' not in state:
                    state['first_acquired']=time.time()
                    signal.alarm(LIMIT)
                break
            persist(state,'WAIT_GPU',next=name,**status)
            time.sleep(15)
        state['epoch']+=1
        key=f"p1-{name}-{state['epoch']}"
        attempt=dict(id=key,at=time.time())
        row['attempts'].append(attempt)
        persist(state,'RUNNING',id=key)
        try:
            launch(key,engine,args)
            out=trial(key,UNIT,profile,rnd,not smoke)
            attempt['ok']=out['ok']
            if not out['ok']:
                attempt['error']='check failed, inspect result.json'
        except Exception as exc:
            attempt.update(ok=False,error=str(exc)[:320])
        finally:
            stop()
            log(state,'attempt',**attempt)
            persist(state,'RECORDED',id=key)
        if not attempt['ok']:
            time.sleep(30)


def compare(left,right):
    if not left or not right:
        return False
    return (len(left['checks'])==len(right['checks'])==5 and
        all(x['id']==y['id'] and x['tokens'] and x['tokens']==y['tokens'] and
            x['prompt_ids']==y['prompt_ids'] for x,y in zip(left['checks'],right['checks'])))


def calibration_sources(state,root):
    """Only a completed, failed greedy gate can initiate one new fixed-seed series."""
    if (state.get('phase')!='BLOCKED' or state.get('current',{}).get('reason')!=GATE_REASON
            or state.get('calibration') or state.get('proposals') or state.get('scores')):
        return None
    items=[]
    for name in ('t1','b0','b1'):
        tries=state.get('runs',{}).get(name,{}).get('attempts',[])
        if not tries or tries[-1].get('ok') is not True or tries[-1].get('resource_conflict'):
            return None
        key=tries[-1]['id']
        path=root/key/'result.json'
        if not path.is_file():
            return None
        item=json.loads(path.read_text())
        if (item.get('id')!=key or not item.get('ok') or not item.get('ids_ok')
                or not item.get('features_ok') or not item.get('agent',{}).get('ok')
                or len(item.get('checks',[]))!=5):
            return None
        items.append(item)
    if compare(items[0],items[2]) and compare(items[1],items[2]):
        return None
    return [item['id'] for item in items]


def verified_seed(item):
    if not item:
        return False
    flags=item.get('optimizations',{}).get('flags',{})
    return flags.get('random_seed')==SEED and bool(flags.get('prefill_shapes'))


def paired(s,group,opts,ref,noise=0,offset=0):
    ids=[]
    for rnd in range(3):
        pair=[None,None]
        for side in ([0,1] if rnd%2==0 else [1,0]):
            item=run(s,f'{group}-{rnd}-{side}',args=opts if side else DEFAULT,profile='formal',rnd=rnd+offset)
            if not compare(ref,item):
                log(s,'unpaired',group=group,round=rnd)
                return None
            pair[side]=item['id']
        ids.append(pair)
    res=submit('p1-score-'+group,'score',pairs=ids,noise=noise)
    s.setdefault('scores',{})[group]=res
    save(DB,s)
    return res if res.get('ok') else None


def workflow(s):
    if 'diagnosis' in s:
        from diagnose import diagnose
        diagnose(s,run,persist)
        return
    check=run(s,'t1',smoke=True)
    b0=run(s,'b0','base')
    b1=run(s,'b1')
    if s.get('calibration') and (not all(map(verified_seed,[check,b0,b1])) or
            check['optimizations']['flags']!=b1['optimizations']['flags'] or
            b0['optimizations']['flags']!=b1['optimizations']['flags']):
        persist(s,'BLOCKED',reason='Fixed-seed rerun missing evidence or runtime configuration mismatch')
        return
    if not compare(b0,b1) or not compare(check,b1):
        persist(s,'BLOCKED',reason=GATE_REASON)
        return
    def metric(x):
        return next(t for t in x['oasp']['metrics'] if (t['length'],t['concurrency'])==(8192,16))
    def stats(x):
        return {'tok_s':metric(x)['tok_s'],'TTFT':metric(x)['ttft_ms']['p95'],'E2E':metric(x)['e2e_ms']['p95']}
    obs={'b1':stats(b1)}
    candidates=[]
    tried=[]
    for i in range(len(PATCHES)):
        proposal=submit('p1-proposal-'+str(i),'plan',tried=tried,observations=obs)
        name=proposal['choice']
        if name in tried or PATCHES[name]!=proposal['patch']:
            raise ValueError('invalid patch')
        tried.append(name)
        s.setdefault('proposals',{})[name]=proposal
        item=run(s,'probe-'+name,args=PATCHES[name])
        if not compare(b1,item) or metric(item)['inputs']!=metric(b1)['inputs']:
            obs[name]='incorrect or incomplete'
            continue
        obs[name]=stats(item)
        if metric(item)['tok_s']>metric(b1)['tok_s']:
            candidates.append((metric(item)['tok_s'],name))
    s['quick']=obs
    if not candidates:
        persist(s,'BLOCKED',reason='No eligible quick candidate. Formal gain unverified.')
        return
    noise=paired(s,'noise',DEFAULT,b1)
    if not noise:
        persist(s,'BLOCKED',reason='Incomplete B1 self-pairs')
        return
    for _,name in sorted(candidates,reverse=True):
        score=paired(s,'match-'+name,PATCHES[name],b1,noise['noise'])
        if score and score['pass_gate']:
            held=paired(s,'hold-'+name,PATCHES[name],b1,noise['noise'],1000)
            if held and held['pass_gate']:
                rollback=run(s,'rollback-'+name)
                restore=run(s,'restore-'+name,args=PATCHES[name])
                if compare(b1,rollback) and compare(b1,restore):
                    persist(s,'REVIEW',candidate=name,reason='T5, independent rebuild and extended quality tests required')
                    return
    persist(s,'BLOCKED',reason='No verified gain on the tested pairs')


def main():
    signal.signal(signal.SIGTERM,terminate)
    state=json.loads(DB.read_text()) if DB.exists() else dict(start=time.time(),runs={},history=[],epoch=0)
    if state.get('phase') in ('BLOCKED','REVIEW','DONE','NO_GAIN'):
        originals=calibration_sources(state,P/'records')
        if not originals or time.time()-state.get('first_acquired',0)>=LIMIT:
            return
        state['calibration']=dict(seed=SEED,originals=originals,reason=GATE_REASON)
        persist(state,'RECALIBRATING',seed=SEED)
        log(state,'fixed_seed',originals=originals,seed=SEED)
    def timeout(*_):
        raise SystemExit('wall time limit')
    signal.signal(signal.SIGALRM,timeout)
    if 'first_acquired' in state:
        signal.alarm(max(1,int(LIMIT-(time.time()-state['first_acquired']))))
    try:
        stop()
        workflow(state)
    except (TimeoutError,ValueError,KeyError) as e:
        persist(state,'BLOCKED',reason=str(e)[:300])
    except SystemExit as e:
        if e.code:
            persist(state,'BLOCKED',reason=str(e))
        else:
            persist(state,'PAUSED')
    finally:
        stop()


if __name__=='__main__':
    main()
