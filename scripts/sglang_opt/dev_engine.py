#!/usr/bin/env python3
"""Development engine for agent rounds (port 31020, Supervisor program chenxiang-baseline-sglang-opt-dev).

Runs the agent's live sglang-opt tree (or a commit / the baseline tree) with the baseline flags plus a delta.
Numbers measured here are for debugging only; only controller trials are scored.

  (requires an active GPU grant: agentctl.py gpu-acquire)
  dev_engine.py start [--src dev|opt|baseline] [--commit REF] [--args '{"--flag": "v"}'] [--env '{"K": "v"}'] [--wait 2400]
  dev_engine.py stop
  dev_engine.py status
  dev_engine.py log [N]
"""
import argparse, json, pathlib, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (DEV_PORT, DEV_PROG, OUT, TRIAL_PROG, grant_info, healthy, prog_running, sv,  # noqa: E402
                    wait_gpus_free, write_engine_cmd)

LOG = OUT / 'slots/dev/engine.log'
URL = f'http://127.0.0.1:{DEV_PORT}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['start', 'stop', 'status', 'log'])
    ap.add_argument('n', nargs='?', type=int, default=80)
    ap.add_argument('--src', default='dev')
    ap.add_argument('--commit')
    ap.add_argument('--args', default='{}')
    ap.add_argument('--env', default='{}')
    ap.add_argument('--wait', type=int, default=2400)
    ap.add_argument('--force', action='store_true', help='operator use only: start without a GPU grant')
    a = ap.parse_args()
    if a.cmd == 'stop':
        sv('stop', DEV_PROG)
        print('stopped; gpus free:', wait_gpus_free(1000, 180))
    elif a.cmd == 'status':
        print(sv('status', DEV_PROG).strip(), '| healthy:', healthy(URL))
    elif a.cmd == 'log':
        print('\n'.join(LOG.read_text(errors='ignore').splitlines()[-a.n:]) if LOG.exists() else 'no log')
    else:
        if prog_running(TRIAL_PROG):
            sys.exit('trial engine is running; dev engine needs a GPU grant (agentctl.py gpu-acquire)')
        if not grant_info() and not a.force:
            sys.exit('no active GPU grant: run `agentctl.py gpu-acquire --why ...` first (GPUs are shared with scored trials)')
        sv('stop', DEV_PROG)
        wait_gpus_free(1000, 180)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        LOG.write_text('')
        spec = {'src': a.src, 'commit': a.commit, 'args': json.loads(a.args), 'env': json.loads(a.env)}
        r = write_engine_cmd(OUT / 'slots/dev', spec, DEV_PORT, LOG)
        print('launch:', ' '.join(r['argv'][-12:]), '| PYTHONPATH', r['env'].get('PYTHONPATH'))
        sv('start', DEV_PROG)
        t0 = time.time()
        while time.time() - t0 < a.wait:
            if healthy(URL):
                print(f'healthy after {time.time() - t0:.0f}s at {URL}')
                return
            if not prog_running(DEV_PROG) and time.time() - t0 > 20:
                print('engine exited; last log lines:')
                print('\n'.join(LOG.read_text(errors='ignore').splitlines()[-60:]))
                sys.exit(1)
            time.sleep(10)
        sys.exit('timeout waiting for health; see log')


if __name__ == '__main__':
    main()
