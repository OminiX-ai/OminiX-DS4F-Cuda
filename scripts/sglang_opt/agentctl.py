#!/usr/bin/env python3
"""Agent-side control of the optimization campaign during a round (runs as the agent user).

GPU lending (the controller lends the 8 GPUs between scored trials; never use GPUs without a grant):
  agentctl.py gpu-acquire [--minutes 45] [--why TEXT] [--wait 3600]   block until granted (prints expiry)
  agentctl.py gpu-release                                             give the GPUs back (stop your GPU work first)
  agentctl.py gpu-status

Scored trials (submit as soon as a change is ready; results arrive while you keep working):
  agentctl.py submit SPEC.json | '{"id": ..., ...}'                   validated within ~20 s, then queued
  agentctl.py result ID                                               status / score / per-metric ratios / gates
  agentctl.py wait ID [--timeout 3600]                                block until the trial finished
  agentctl.py queue                                                   controller status, queue, running trial
"""
import argparse, json, os, pathlib, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import GPU_DIR, GRANT_MAX_MIN, INBOX, OUT, grant_info, read_json  # noqa: E402


def _round():
    st = read_json(OUT / 'state.json') or {}
    return (st.get('round_active') or {}).get('rid')


def _w(path, obj):
    path = pathlib.Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    os.chmod(tmp, 0o666)
    os.replace(tmp, path)


def gpu_acquire(a):
    g = grant_info()
    if g:
        print(f"already granted (id {g['id']}), expires in {int(g['expires_at'] - time.time())} s")
        return
    rid = f'{int(time.time())}'
    _w(GPU_DIR / 'request.json', {'id': rid, 'minutes': min(a.minutes, GRANT_MAX_MIN), 'why': a.why,
                                   'round': _round(), 'ts': time.time()})
    print(f'requested GPUs (request {rid}); the controller grants between trials (a running trial takes up to ~25 min)')
    t0 = time.time()
    while time.time() - t0 < a.wait:
        g = grant_info()
        if g and g.get('request_id') == rid:
            print(f"GRANTED: GPUs are yours until {time.strftime('%H:%M:%S UTC', time.gmtime(g['expires_at']))} "
                  f"({int(g['expires_at'] - time.time())} s). Run `agentctl.py gpu-release` when done.")
            return
        time.sleep(10)
    sys.exit('timeout waiting for a GPU grant (request stays pending; call gpu-acquire again to keep waiting)')


def gpu_release(_a):
    g = read_json(GPU_DIR / 'grant.json') or {}
    _w(GPU_DIR / 'release.json', {'grant_id': g.get('id'), 'ts': time.time()})
    try:
        (GPU_DIR / 'request.json').unlink()
    except FileNotFoundError:
        pass
    print('release requested; the controller stops the dev engine and resumes scored trials')


def gpu_status(_a):
    g = grant_info()
    req = read_json(GPU_DIR / 'request.json')
    st = read_json(OUT / 'status.json') or {}
    print(json.dumps({'grant': g, 'pending_request': req, 'controller': st.get('message'),
                      'queue': st.get('queue')}, indent=1))


def submit(a):
    raw = a.spec
    spec = json.loads(pathlib.Path(raw).read_text()) if os.path.exists(raw) else json.loads(raw)
    name = f"{int(time.time() * 1000)}_{spec.get('id', 'trial')}.json"
    _w(INBOX / name, {'spec': spec, 'round': _round(), 'submitted': time.time()})
    print('submitted', name, '- waiting for validation ...')
    verdict = INBOX / 'verdicts' / name
    t0 = time.time()
    while time.time() - t0 < 120:
        v = read_json(verdict)
        if v:
            print(json.dumps(v, indent=1))
            if not v.get('accepted'):
                sys.exit(1)
            return
        time.sleep(3)
    print('no verdict yet (controller busy?); check later with: ls', INBOX / 'verdicts')


def _resolve(tid):
    d = OUT / 'trials'
    if (d / tid).exists():
        return tid
    r = _round()
    if r and (d / f'{r}_{tid}').exists():
        return f'{r}_{tid}'
    hits = sorted(p.name for p in d.glob(f'*_{tid}'))
    return hits[-1] if hits else tid


def result(a):
    tid = _resolve(a.id)
    r = read_json(OUT / 'trials' / tid / 'result.json')
    if not r:
        st = read_json(OUT / 'status.json') or {}
        q = st.get('queue') or []
        print(f'{tid}: not started' + (f' (queue position {q.index(tid) + 1}/{len(q)})' if tid in q else ''))
        return None
    keep = {k: r.get(k) for k in ('id', 'status', 'tier', 'score', 'score_detail', 'gates', 'startup_s', 'started',
                                  'finished', 'suite_error')}
    cells = r.get('cells') or {}
    keep['key_metrics'] = {c: {m: v for m, v in (cells.get(c) or {}).items()
                               if m in ('out_tok_s', 'interactivity_p90', 'ttft_p90', 'tpot_p50', 'tpot_p90',
                                        'cache_hit', 'accuracy', 'found', 'error')}
                           for c in cells}
    if r.get('status') in ('FAILED_START', 'FAILED_SUITE'):
        keep['engine_tail'] = (r.get('engine_tail') or [])[-25:]
    lb = [x for x in (read_json(OUT / 'trials' / f'{tid}_confirm' / 'result.json') or {},) if x]
    if lb:
        keep['confirm'] = {k: lb[0].get(k) for k in ('status', 'score', 'score_detail')}
    print(json.dumps(keep, indent=1))
    return r


def wait(a):
    tid = _resolve(a.id)
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        r = read_json(OUT / 'trials' / tid / 'result.json')
        if r and r.get('status') not in (None, 'RUNNING'):
            result(argparse.Namespace(id=tid))
            return
        time.sleep(20)
    sys.exit(f'timeout; {tid} not finished')


def queue(_a):
    st = read_json(OUT / 'status.json') or {}
    print(json.dumps({k: st.get(k) for k in ('phase', 'message', 'queue', 'best', 'current', 'updated')}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('gpu-acquire'); p.add_argument('--minutes', type=int, default=45)
    p.add_argument('--why', default=''); p.add_argument('--wait', type=int, default=3600); p.set_defaults(f=gpu_acquire)
    sp.add_parser('gpu-release').set_defaults(f=gpu_release)
    sp.add_parser('gpu-status').set_defaults(f=gpu_status)
    p = sp.add_parser('submit'); p.add_argument('spec'); p.set_defaults(f=submit)
    p = sp.add_parser('result'); p.add_argument('id'); p.set_defaults(f=result)
    p = sp.add_parser('wait'); p.add_argument('id'); p.add_argument('--timeout', type=int, default=3600); p.set_defaults(f=wait)
    sp.add_parser('queue').set_defaults(f=queue)
    a = ap.parse_args()
    a.f(a)


if __name__ == '__main__':
    main()
