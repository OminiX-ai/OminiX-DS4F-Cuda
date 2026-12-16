#!/usr/bin/env python3
"""Run one optimization trial: start the candidate engine under Supervisor, run the benchmark suite,
stop the engine, apply quality/stability gates and score against the baseline.

Spec (JSON):
  id          unique, [A-Za-z0-9_.-]
  src         "baseline" (untouched sglang tree) | "opt" (frozen worktree of an sglang-opt commit)
  commit      required for src=opt (sha or ref in sglang-opt)
  args        {"--flag": "value" | true | false}   delta on the baseline launch flags (false removes a flag)
  env         {"NAME": "value" | null}            delta on the baseline environment (null removes)
  reps        perf repetitions (default 1); quality cells run once
  cells       optional explicit cell list (default: fast suite)
  profile     true -> also run the profile cell
  hypothesis  free text
  tier        "screen" (fast suite minus AgentX, 4-metric score) | "fast" (default; full fast suite, 5 metrics)
"""
import argparse, json, math, pathlib, re, statistics, subprocess, sys, threading, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bench_suite as bs  # noqa: E402
from common import (OUT, TRIAL_PORT, TRIAL_PROG, gpu_mem_used, healthy, log, now, read_json,  # noqa: E402
                    sv, wait_gpus_free, write_engine_cmd, write_json)

ENGINE_URL = f'http://127.0.0.1:{TRIAL_PORT}'
PERF_CELLS = {'mt_c1', 'mt_c16', 'sharegpt_c128', 'agentx_c4', 'agentx_c16'}
ID_RE = re.compile(r'^[A-Za-z0-9_.-]{1,80}$')


def engine_state():
    s = sv('status', TRIAL_PROG)
    for st in ('RUNNING', 'STARTING', 'EXITED', 'FATAL', 'STOPPED', 'BACKOFF'):
        if st in s:
            return st
    return s.strip()


def stop_engine():
    sv('stop', TRIAL_PROG)
    wait_gpus_free(1000, 180)


def start_engine(tdir, spec, timeout=2400):
    log_path = tdir / 'engine.log'
    resolved = write_engine_cmd(OUT / 'slots/trial', spec, TRIAL_PORT, log_path)
    write_json(tdir / 'launch.json', resolved)
    sv('start', TRIAL_PROG)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if healthy(ENGINE_URL):
            return True, round(time.time() - t0, 1), resolved
        st = engine_state()
        if st in ('EXITED', 'FATAL', 'STOPPED', 'BACKOFF') and time.time() - t0 > 20:
            return False, round(time.time() - t0, 1), resolved
        time.sleep(10)
    return False, round(time.time() - t0, 1), resolved


def tail(path, n=60):
    try:
        return pathlib.Path(path).read_text(errors='ignore').splitlines()[-n:]
    except Exception:
        return []


def median_cells(reps):
    """Per-cell numeric median across repetitions."""
    out = {}
    for cell in reps[0]:
        vals = [r.get(cell) or {} for r in reps]
        merged = dict(vals[0])
        for k, v in vals[0].items():
            nums = [x.get(k) for x in vals if isinstance(x.get(k), (int, float)) and not isinstance(x.get(k), bool)]
            if len(nums) == len(vals) and isinstance(v, (int, float)) and not isinstance(v, bool):
                merged[k] = statistics.median(nums)
        out[cell] = merged
    return out


def gates(cells, base):
    g = {}
    sm = cells.get('gate_smoke') or {}
    g['smoke'] = bool(sm.get('pass'))
    gk, bk = cells.get('gsm8k_dev') or {}, (base or {}).get('gsm8k_dev') or {}
    if 'accuracy' in gk:
        thr = (bk.get('accuracy') or 0.9) - 0.03
        g['gsm8k_dev'] = gk['accuracy'] >= thr
        g['gsm8k_dev_detail'] = f"{gk['accuracy']} >= {round(thr, 4)}"
    nd, bn = cells.get('needle') or {}, (base or {}).get('needle') or {}
    if 'found' in nd:
        thr = max(4, (bn.get('found') or 6) - 1)
        g['needle'] = nd['found'] >= thr
        g['needle_detail'] = f"{nd['found']}/{nd['n']} >= {thr}"
    errs = []
    for c in PERF_CELLS:
        v = cells.get(c)
        if v is None:
            continue
        if v.get('error'):
            errs.append(f'{c}: {v["error"]}')
        elif c.startswith('agentx'):
            if (v.get('error_rate_pct') or 0) > 1.0:
                errs.append(f'{c}: error rate {v.get("error_rate_pct")}%')
        elif v.get('n_err', 0) > 0:
            errs.append(f'{c}: {v["n_err"]}/{v["n"]} failed')
    g['perf_errors'] = errs
    g['stable'] = not errs
    g['pass'] = all([g['smoke'], g.get('gsm8k_dev', False), g.get('needle', False), g['stable']])
    return g


class ForeignGpuWatch(threading.Thread):
    """Record GPU compute processes that are not SGLang engine processes (other users' jobs) during a trial."""

    def __init__(self):
        super().__init__(daemon=True)
        self.seen, self.stop_ev = {}, threading.Event()

    @staticmethod
    def ours(pid):
        """True if pid descends from the trial engine's supervisor process."""
        try:
            root = int(sv('pid', TRIAL_PROG).strip() or 0)
        except ValueError:
            root = 0
        p = int(pid)
        for _ in range(12):
            if root and p == root:
                return True
            try:
                p = int(pathlib.Path(f'/proc/{p}/stat').read_text().rsplit(')', 1)[1].split()[1])
            except Exception:
                return False
            if p <= 1:
                return False
        return False

    def run(self):
        while not self.stop_ev.wait(15):
            out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True).stdout
            for line in out.splitlines():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) < 2 or not parts[0].isdigit():
                    continue
                try:
                    cmd = pathlib.Path(f'/proc/{parts[0]}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='ignore')
                except Exception:
                    cmd = '?'
                # '?' = already gone; '' = exiting process (our own engine ranks during shutdown read empty)
                if 'sglang' in cmd or cmd.strip() in ('?', '') or self.ours(parts[0]):
                    continue
                if not self.seen:  # yield policy: free the GPUs at once, the measurement is void anyway
                    log('foreign GPU process', parts[0], cmd[:120], '-> stopping trial engine')
                    sv('stop', TRIAL_PROG)
                self.seen.setdefault(parts[0], {'cmd': cmd[:200], 'mib': parts[1], 'first_seen': now()})


def run_trial(spec, baseline=None):
    tid = spec['id']
    if not ID_RE.match(tid):
        raise ValueError(f'bad id {tid!r}')
    tdir = OUT / 'trials' / tid
    tdir.mkdir(parents=True, exist_ok=True)
    write_json(tdir / 'spec.json', spec)
    res = {'id': tid, 'spec': spec, 'started': now(), 'status': 'RUNNING'}
    write_json(tdir / 'result.json', res)
    if max(gpu_mem_used() or [0]) > 1000:
        stop_engine()
        if not wait_gpus_free(1000, 300):
            res.update(status='SKIPPED_GPU_BUSY', finished=now())
            write_json(tdir / 'result.json', res)
            return res
    watch = ForeignGpuWatch()
    watch.start()
    ok, t_start, resolved = start_engine(tdir, spec)
    res['startup_s'] = t_start
    res['resolved'] = {k: resolved.get(k) for k in ('src', 'commit', 'argv', 'workdir')}
    if not ok:
        res.update(status='FAILED_START', engine_tail=tail(tdir / 'engine.log'), finished=now())
        watch.stop_ev.set()
        stop_engine()
        if watch.seen:
            res.update(status='CONTAMINATED', foreign_gpu_procs=watch.seen)
        write_json(tdir / 'result.json', res)
        return res
    try:
        screen = spec.get('tier') == 'screen'
        cells = spec.get('cells') or list(bs.SCREEN_CELLS if screen else bs.FAST_CELLS)
        base_cons = OUT / 'trials/B000_baseline/rep1/consistency_texts.json'
        reps = []
        for i in range(int(spec.get('reps', 1))):
            use = cells if i == 0 else [c for c in cells if c in PERF_CELLS]
            suite = bs.run_suite(ENGINE_URL, tdir / f'rep{i + 1}', use,
                                 str(base_cons) if base_cons.exists() and tid != 'B000_baseline' else None)
            reps.append(suite['cells'])
            if suite.get('aborted') or not healthy(ENGINE_URL):
                break
        merged = {**reps[0], **median_cells([{c: r.get(c) for c in reps[0] if c in PERF_CELLS} for r in reps])}
        if spec.get('profile') and healthy(ENGINE_URL):
            prof = bs.run_suite(ENGINE_URL, tdir / 'profile', ['profile'])
            res['profile'] = (prof['cells'].get('profile') or {})
        res['cells'] = merged
        res['reps_raw'] = [{c: {k: v for k, v in (r.get(c) or {}).items() if isinstance(v, (int, float))}
                            for c in r if c in PERF_CELLS} for r in reps]
        res['engine_alive_after'] = healthy(ENGINE_URL)
    except Exception as e:  # noqa: BLE001
        res['suite_error'] = repr(e)[:800]
    finally:
        watch.stop_ev.set()
        stop_engine()
    res['foreign_gpu_procs'] = watch.seen
    base_cells = (baseline or {}).get('cells') or (res.get('cells') if tid == 'B000_baseline' else {})
    if res.get('cells'):
        g = gates(res['cells'], base_cells)
        sc, detail = bs.score(res['cells'], base_cells, bs.SCREEN_METRICS if spec.get('tier') == 'screen' else None)
        res['tier'] = spec.get('tier') or 'fast'
        res.update(gates=g, score=sc, score_detail=detail)
        res['status'] = 'OK' if g['pass'] and sc is not None else 'GATE_FAIL'
        if watch.seen:
            res['status'] = 'CONTAMINATED'  # other GPU jobs ran during the measurement; controller re-queues
    else:
        res['status'] = 'FAILED_SUITE'
        res['engine_tail'] = tail(tdir / 'engine.log')
    res['finished'] = now()
    write_json(tdir / 'result.json', res)
    log('trial', tid, res['status'], 'score', res.get('score'))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True, help='spec JSON file')
    a = ap.parse_args()
    spec = json.loads(pathlib.Path(a.spec).read_text())
    run_trial(spec, read_json(OUT / 'baseline.json'))
