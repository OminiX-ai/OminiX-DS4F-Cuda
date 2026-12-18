"""Require the entire G1 node. Never terminate or displace other services."""
from pathlib import Path
import os
import subprocess
import sys


def query(category,fields):
    result=subprocess.check_output(['nvidia-smi','--query-'+category+'='+fields,
        '--format=csv,noheader,nounits'],text=True,timeout=30)
    return [[v.strip() for v in row.split(',')] for row in result.splitlines() if row.strip()]


def snapshot(unit=None):
    cards=sorted((int(i),uuid,int(mem)) for i,uuid,mem in query('gpu','index,uuid,memory.used'))
    if [i for i,_,_ in cards]!=list(range(8)):
        raise ValueError('G1 must have exactly eight indexed GPUs')
    index={u:i for i,u,_ in cards}
    busy=set()
    managed=set()
    for uuid,pid in query('compute-apps','gpu_uuid,pid'):
        if uuid not in index:
            raise ValueError('unmatched compute device')
        owner=False
        if unit and os.getenv("OMX_ARENA") == "1":
            from arena_runtime import owns
            owner = owns(unit, pid)
        elif unit:
            try:
                cgroup=Path('/proc',str(int(pid)),'cgroup').read_text()
                owner=any(('omx-'+unit+'.service') in line.split(':')[-1].split('/') for line in cgroup.splitlines())
            except (OSError,ValueError,IndexError):
                pass
        (managed if owner else busy).add(index[uuid])
    return dict(used_MiB=[mem for _,_,mem in cards],other_compute=sorted(busy),own_compute=sorted(managed))


def idle(status):
    return (len(status['used_MiB'])==8 and max(status['used_MiB'])<1024 and
            not status['other_compute'] and not status['own_compute'])


def verify(unit,flags):
    state=snapshot(unit)
    if flags.get('tp_size')!=8 or flags.get('ep_size')!=8:
        raise RuntimeError('runtime must report TP8 and EP8')
    if state['own_compute']!=list(range(8)) or state['other_compute']:
        raise RuntimeError('not exclusive on GPUs 0-7: '+str(state))
    return state


if __name__=='__main__':
    status=snapshot()
    print(status,flush=True)
    sys.exit(0 if idle(status) else 1)


def conflict(folder):
    """Evidence of external compute during this attempt. Ignore unrelated teardown."""
    import json
    path=folder/'gpu.jsonl'
    if not path.is_file():
        return None
    with path.open() as stream:
        for line in stream:
            if not line.endswith('\n'):
                continue
            row=json.loads(line)
            if row.get('stage') in ('cleanup','final') or row.get('id')!=folder.name:
                continue
            if row.get('other_compute') and row.get('own_compute'):
                return dict(ts=row['ts'],stage=row['stage'],gpus=row['other_compute'])
    return None

