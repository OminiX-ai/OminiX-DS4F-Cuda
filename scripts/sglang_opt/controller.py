#!/usr/bin/env python3
"""Background controller of the SGLang RTX PRO 6000 auto-optimization campaign (Supervisor program
chenxiang-baseline-sglang-opt-controller, runs as root, survives terminal/session loss).

Phases (state in OUT/state.json, resumable):
  baseline  B000: official cookbook config, fast suite x3 reps + decode profile -> OUT/baseline.json
  sweep     one-knob launch-parameter / NCCL / speculative / KV-cache trials (no code change)
  combine   merge the winning knobs, confirm with 3 reps
  agent     Claude Code rounds (headless, as user ychen) that read results/profiles, change code in
            sglang-opt (git commits) and propose up to MAX_TRIALS_PER_ROUND trials per round
  done      target reached (confirmed fast-suite score >= TARGET plus full-suite check) or rounds exhausted

Every promising trial (score > best*1.03) is re-run (reps=2) before it counts; leaderboard uses confirmed medians.
Control files in OUT: STOP (exit after current step), PAUSE (hold GPUs free between steps).
"""
import json, os, pathlib, re, shutil, signal, subprocess, sys, threading, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from repetition_score import repetition_summary
import report  # noqa: E402
import trial as tr  # noqa: E402
from common import (BASELINE_ARGS, DEV_PROG, GPU_DIR, GRANT_MAX_MIN, INBOX, OFFICIAL_PROGS, OPT_REPO, OUT,  # noqa: E402
                    SCRIPTS, deepinfer_jobs_running, git_opt, gpu_mem_used, grant_info, log, now,
                    official_service_running, read_json, sh, sv, wait_gpus_free, write_json)

TARGET = float(os.environ.get('OPT_TARGET', '2.0'))
MAX_ROUNDS = int(os.environ.get('OPT_MAX_ROUNDS', '60'))
MAX_TRIALS_PER_ROUND = 10          # per round, submitted any time during the round (agentctl.py submit) or in plan.json
ROUND_TIMEOUT = int(os.environ.get('OPT_ROUND_TIMEOUT', str(2 * 3600)))
MAX_PENDING_AGENT_TRIALS = 3       # start the next round only when at most this many agent trials are still queued
CONFIRM_MARGIN = 1.03
SCREEN_MARGIN = 1.02   # screen results (no AgentX) promoted to a full fast-suite confirm above best x this
STATE = OUT / 'state.json'
STATUS = OUT / 'status.json'
CLAUDE = '/home/ychen/.local/bin/claude'
AGENT_USER = 'ychen'
HELP_TXT = OUT / 'sglang_launch_help.txt'

SWEEP = [
    ('S01_nccl_proto_LL', {}, {'NCCL_PROTO': 'LL'}, 'NCCL low-latency protocol for small all-reduce messages over PCIe'),
    ('S02_nccl_proto_LL128', {}, {'NCCL_PROTO': 'LL128'}, 'NCCL LL128 protocol'),
    ('S03_nccl_algo_tree', {}, {'NCCL_ALGO': 'Tree'}, 'NCCL tree all-reduce across the 2 NUMA sockets'),
    ('S04_nccl_channels_default', {}, {'NCCL_MIN_NCHANNELS': None}, 'fewer NCCL channels -> lower per-call latency'),
    ('S05_dspark_block3', {'--speculative-dspark-block-size': '3'}, {}, 'shorter draft: cheaper verify, real text accepts ~3.2'),
    ('S06_dspark_block4', {'--speculative-dspark-block-size': '4'}, {}, 'draft block 4'),
    ('S07_chunk16k', {'--chunked-prefill-size': '16384', '--max-prefill-tokens': '32768'}, {}, 'bigger prefill chunks for long agentic prompts'),
    ('S08_chunk32k', {'--chunked-prefill-size': '32768', '--max-prefill-tokens': '65536'}, {}, 'even bigger prefill chunks'),
    ('S09_running256', {'--max-running-requests': '256', '--cuda-graph-max-bs-decode': '256', '--mem-fraction-static': '0.75'}, {},
     'more concurrent requests (KV pool is almost unused)'),
    ('S10_sched_lpm', {'--schedule-policy': 'lpm'}, {}, 'longest-prefix-match scheduling for multi-turn reuse'),
    ('S11_hicache', {'--enable-hierarchical-cache': True, '--hicache-ratio': '2', '--hicache-write-policy': 'write_through'}, {},
     'GPU->CPU hierarchical KV cache (host RAM 1.5 TB)'),
    ('S12_mixed_chunk', {'--enable-mixed-chunk': True}, {}, 'mix prefill chunks with decode to cut decode stalls'),
    ('S13_page64', {'--page-size': '64'}, {}, 'finer prefix-match granularity (theoretical hit 94.5% vs 90.6%)'),
    ('S14_mem080', {'--mem-fraction-static': '0.80'}, {}, 'more KV / graph memory'),
    ('S15_engram_shard', {'--engram-config': '{"placement": "cpu", "replication": "none"}'}, {},
     'engram host tables sharded per rank in private memory: THP madvise applies (per_node shmem gets 0% huge pages, '
     'engram.py warns ~10x slower lookups)'),
    ('S16_engram_rs', {'--engram-config': '{"placement": "cpu", "replication": "per_node", "lookup": "reduce_scatter"}'}, {},
     'engram lookup via reduce_scatter instead of all_reduce'),
]


# ----------------------------------------------------------------------------------------------- state
def load_state():
    st = read_json(STATE)
    if not st:
        st = {'phase': 'baseline', 'queue': [], 'done': [], 'round': 0, 'round_failures': 0,
              'next_round_after': 0, 'created': now(), 'target': TARGET}
    return st


def save_state(st):
    st['updated'] = now()
    write_json(STATE, st)


def set_status(st, msg, **kw):
    s = {'phase': st['phase'], 'message': msg, 'updated': now(), 'round': st['round'], 'queue': [q['id'] for q in st['queue']],
         'trials_done': len(st['done']), 'target': TARGET}
    best = best_trial()
    if best:
        s['best'] = {'id': best['id'], 'score': best['confirmed_score'], 'reps': best['n_reps']}
    s.update(kw)
    write_json(STATUS, s)


def results():
    out = []
    for p in sorted((OUT / 'trials').glob('*/result.json')):
        if '.contaminated' in p.parent.name:
            continue
        r = read_json(p)
        if r:
            out.append(r)
    return out


def leaderboard():
    """Group trial results by config key (base id without _confirm suffix); confirmed score = median score."""
    groups = {}
    for r in results():
        if r.get('id', '').startswith('B') or r.get('id', '').endswith('_full'):
            continue
        key = r['spec'].get('confirms') or r['id']
        groups.setdefault(key, []).append(r)
    rows = []
    for key, rs in groups.items():
        ok = [r for r in rs if r.get('status') == 'OK']
        full = [r for r in ok if r.get('tier', 'fast') != 'screen']
        scr = [r for r in ok if r.get('tier') == 'screen']
        aggregation = repetition_summary(full, (read_json(OUT / 'baseline.json') or {}).get('cells') or {}, tr.bs.score)
        scores = aggregation['scores']
        failed = [r for r in rs if r.get('status') != 'OK']
        first = next((r for r in rs if r['id'] == key), rs[0])
        row = {'id': key, 'spec': first['spec'], 'n_reps': aggregation['n_reps'], 'scores': scores,
               'confirmed_score': aggregation['confirmed_score'], 'aggregation_errors': aggregation['aggregation_errors'], 'any_failed': bool(failed) or bool(aggregation['aggregation_errors']),
               'screen_score': (scr[0]['score'] if scr else None),
               'status': first.get('status'), 'score_detail': (full[-1] if full else first).get('score_detail'),
               'gates': first.get('gates')}
        rows.append(row)
    rows.sort(key=lambda r: (r['confirmed_score'] is None, -(r['confirmed_score'] or r['screen_score'] or 0)))
    return rows


def best_trial(min_reps=2):
    for r in leaderboard():
        if r['n_reps'] >= min_reps and not r['any_failed'] and r['confirmed_score']:
            return r
    return None


def spec_for(tid, args=None, env=None, hyp='', **kw):
    s = {'id': tid, 'src': 'baseline', 'args': args or {}, 'env': env or {}, 'reps': 1, 'hypothesis': hyp}
    s.update(kw)
    return s


# ----------------------------------------------------------------------------------------------- gating
def gpu_gate(st):
    """True when we may use the GPUs now."""
    if (OUT / 'PAUSE').exists():
        set_status(st, 'PAUSED (remove OUT/PAUSE to continue)')
        return False
    if official_service_running():
        set_status(st, 'WAITING: official SGLang service is running (serve_official.sh); not touching it')
        return False
    jobs = deepinfer_jobs_running()
    if jobs:
        set_status(st, f'WAITING: DeepInfer jobs still running/yielding: {jobs}')
        return False
    if sv('status', DEV_PROG).find('RUNNING') >= 0:
        sv('stop', DEV_PROG)
    used = gpu_mem_used()
    if used and max(used) > 1000 and not wait_gpus_free(1000, 120):
        set_status(st, f'WAITING: GPUs busy by others {used}')
        return False
    return True


# ----------------------------------------------------------------------------------------------- phases
def after_trial(st, spec, res):
    if res.get('status') == 'SKIPPED_GPU_BUSY':
        shutil.rmtree(OUT / 'trials' / spec['id'], ignore_errors=True)
        st['queue'].insert(0, spec)
        log('trial', spec['id'], 'skipped: GPUs busy; re-queued')
        time.sleep(120)
        return
    if res.get('status') == 'CONTAMINATED':  # other GPU users have priority; retry when the GPUs are idle again
        old = OUT / 'trials' / spec['id']
        old.rename(old.with_name(f"{spec['id']}.contaminated{spec.get('_contaminated', 0) + 1}"))
        st['queue'].insert(0, dict(spec, _contaminated=spec.get('_contaminated', 0) + 1))
        log('trial', spec['id'], 'contaminated by foreign GPU jobs; re-queued')
        return
    st['done'].append(spec['id'])
    if spec['id'] == 'B000_baseline' and res.get('status') == 'OK':
        write_json(OUT / 'baseline.json', {'id': 'B000_baseline', 'cells': res['cells'], 'finished': res['finished'],
                                           'reps_raw': res.get('reps_raw')})
    if spec['id'].startswith('B') or spec.get('confirms') or spec['id'].endswith('_full'):
        return
    best = best_trial()
    screen = spec.get('tier') == 'screen'
    bar = (best['confirmed_score'] if best else 1.0) * (SCREEN_MARGIN if screen else CONFIRM_MARGIN)
    if res.get('status') == 'OK' and (res.get('score') or 0) > bar:
        c = dict(spec, id=spec['id'] + '_confirm', reps=2, confirms=spec['id'], profile=False, tier='fast')
        st['queue'].insert(0, c)
        log('queue confirm for', spec['id'], res.get('score'))


def maybe_baseline_recheck(st):
    n = len([d for d in st['done'] if not d.startswith('B')])
    if n and n % 12 == 0 and f'B{n:03d}_recheck' not in st['done'] and not any(q['id'].startswith('B') for q in st['queue']):
        st['queue'].insert(0, spec_for(f'B{n:03d}_recheck', hyp='baseline drift check'))


# KV-cache management knobs are reserved for a later dedicated project (user decision 2026-11-24): measured, never combined.
KV_DEFERRED = {'S11_hicache', 'S13_page64', 'S14_mem080'}


def plan_combine(st):
    lb = [r for r in leaderboard() if r['id'].startswith('S') and r['n_reps'] >= 2 and not r['any_failed']
          and (r['confirmed_score'] or 0) >= 1.02 and r['id'] not in KV_DEFERRED]
    args, env, used = {}, {}, []
    for r in lb:  # best first; first writer wins on conflicts
        a, e = r['spec'].get('args') or {}, r['spec'].get('env') or {}
        if any(k in args for k in a) or any(k in env for k in e):
            continue
        args.update(a); env.update(e); used.append(r['id'])
    if len(used) >= 2:
        st['queue'].append(spec_for('C01_combined', args, env, 'combination of sweep winners: ' + ', '.join(used),
                                    reps=3, profile=True))
    st['phase'] = 'agent'


def round_context(st, rdir):
    lb = leaderboard()
    base = read_json(OUT / 'baseline.json') or {}
    lines = [f'# Round {st["round"]} context ({now()})', '',
             f'Target: confirmed fast-suite score >= {TARGET} (geometric mean of 5 metric ratios vs baseline B000).',
             f'Trials done: {len(st["done"])}. Rounds so far: {st["round"] - 1}.', '', '## Leaderboard (top 15)', '',
             '| id | score | reps | src/commit | args | env | per-metric ratios |', '|---|---|---|---|---|---|---|']
    for r in lb[:15]:
        sp = r['spec']
        lines.append(f"| {r['id']} | {r['confirmed_score'] if r['confirmed_score'] is not None else 'screen ' + str(r.get('screen_score'))} | {r['n_reps']}{' (has failures)' if r['any_failed'] else ''} | "
                     f"{sp.get('src')}/{(sp.get('commit') or '')[:10]} | `{json.dumps(sp.get('args') or {})}` | "
                     f"`{json.dumps(sp.get('env') or {})}` | `{json.dumps(r.get('score_detail'))}` |")
    lines += ['', '## Last 10 trials (all statuses)', '']
    for r in sorted(results(), key=lambda x: x.get('finished') or '')[-10:]:
        lines.append(f"- {r['id']}: {r.get('status')} score={r.get('score')} gates={json.dumps(r.get('gates'))[:300]} "
                     f"hypothesis={r['spec'].get('hypothesis', '')[:200]}")
    lines += ['', '## Baseline B000 cell metrics (median of 3 reps)', '', '```json',
              json.dumps(base.get('cells'), indent=1)[:6000], '```']
    (rdir / 'context.md').write_text('\n'.join(lines) + '\n')


ROUND_PROC = {}


def ensure_dirs():
    for d in (GPU_DIR, INBOX, INBOX / 'verdicts', INBOX / 'accepted', INBOX / 'queued', INBOX / 'processed'):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o777)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return b'claude' in pathlib.Path(f'/proc/{pid}/cmdline').read_bytes() or \
            b'timeout' in pathlib.Path(f'/proc/{pid}/cmdline').read_bytes()
    except Exception:  # noqa: BLE001
        return False


def kill_agent_gpu_procs():
    """Stop the dev engine and any GPU process of the agent user (end of a GPU grant / round)."""
    sv('stop', DEV_PROG)
    sh(['pkill', '-u', AGENT_USER, '-f', 'sglang.launch_server'])
    out = sh('nvidia-smi --query-compute-apps=pid --format=csv,noheader').stdout.split()
    import pwd
    uid = pwd.getpwnam(AGENT_USER).pw_uid
    for pid in out:
        try:
            if pid.isdigit() and os.stat(f'/proc/{pid}').st_uid == uid:
                os.kill(int(pid), signal.SIGTERM)
        except Exception:  # noqa: BLE001
            pass
    if not wait_gpus_free(1000, 90):
        for pid in sh('nvidia-smi --query-compute-apps=pid --format=csv,noheader').stdout.split():
            try:
                if pid.isdigit() and os.stat(f'/proc/{pid}').st_uid == uid:
                    os.kill(int(pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        wait_gpus_free(1000, 90)


def end_grant(g, why):
    kill_agent_gpu_procs()
    write_json(GPU_DIR / 'grant.json', {'active': False, 'last': g, 'ended': now(), 'why': why})
    os.chmod(GPU_DIR / 'grant.json', 0o644)
    for f in ('release.json',):
        try:
            (GPU_DIR / f).unlink()
        except FileNotFoundError:
            pass
    log('gpu grant', g.get('id'), 'ended:', why)


def handle_gpu_lending(st):
    """Lend the GPUs to the agent between trials. Returns True while they are lent (no trial may start)."""
    g = read_json(GPU_DIR / 'grant.json') or {}
    if g.get('active'):
        rel = read_json(GPU_DIR / 'release.json') or {}
        why = ('released' if rel.get('grant_id') == g['id'] else 'expired' if time.time() >= g['expires_at']
               else 'round ended' if not st.get('round_active') else None)
        if why:
            end_grant(g, why)
            st['last_was_trial'] = False
            return False
        set_status(st, f"GPUs lent to agent round {g.get('round')} until "
                       f"{time.strftime('%H:%M:%S', time.gmtime(g['expires_at']))} UTC: {str(g.get('why'))[:100]}")
        return True
    req = read_json(GPU_DIR / 'request.json')
    if not req or not st.get('round_active'):
        return False
    if st['queue'] and not st.get('last_was_trial', True):
        return False  # alternate: one scored trial between two grants when trials are waiting
    if not gpu_gate(st):
        return True
    sv('stop', tr.TRIAL_PROG)
    if not wait_gpus_free(1000, 180):
        set_status(st, 'agent GPU request pending: GPUs busy by others')
        return True
    minutes = max(5, min(int(req.get('minutes') or 45), GRANT_MAX_MIN))
    g = {'active': True, 'id': f'G{int(time.time())}', 'request_id': req.get('id'), 'granted_at': time.time(),
         'expires_at': time.time() + minutes * 60, 'why': req.get('why'), 'round': st['round_active']['rid']}
    write_json(GPU_DIR / 'grant.json', g)
    os.chmod(GPU_DIR / 'grant.json', 0o644)
    try:
        (GPU_DIR / 'request.json').unlink()
    except FileNotFoundError:
        pass
    log('gpu grant', g['id'], f'{minutes} min to', g['round'], str(g.get('why'))[:120])
    set_status(st, f"GPUs lent to agent round {g['round']} for {minutes} min")
    return True


class InboxValidator(threading.Thread):
    """Validate agent submissions within seconds (read-only on state); the main loop queues accepted ones."""

    def __init__(self):
        super().__init__(daemon=True)

    def run(self):
        while True:
            try:
                self.scan()
            except Exception as e:  # noqa: BLE001
                log('inbox validator error', repr(e)[:300])
            time.sleep(8)

    def scan(self):
        for f in sorted(INBOX.glob('*.json')):
            d = read_json(f) or {}
            st = load_state()
            ra = st.get('round_active') or {}
            rid = ra.get('rid')
            spec = d.get('spec') if isinstance(d.get('spec'), dict) else None
            used = sum(1 for v in (INBOX / 'verdicts').glob('*.json')
                       if (read_json(v) or {}).get('accepted') and (read_json(v) or {}).get('round') == rid)
            if not rid:
                ok, why = False, 'no agent round is active'
            elif spec is None:
                ok, why = False, 'payload must be {"spec": {...}}'
            elif used >= MAX_TRIALS_PER_ROUND:
                ok, why = False, f'round trial budget ({MAX_TRIALS_PER_ROUND}) used up'
            else:
                ok, why = validate_spec(spec, rid)
            verdict = {'accepted': ok, 'why': why, 'round': rid, 'id': (spec or {}).get('id'), 'ts': now()}
            if ok:
                write_json(INBOX / 'accepted' / f.name, spec)
                q = [x for x in (read_json(OUT / 'status.json') or {}).get('queue') or []]
                verdict['queue_ahead'] = len(q)
            write_json(INBOX / 'verdicts' / f.name, verdict)
            os.chmod(INBOX / 'verdicts' / f.name, 0o644)
            shutil.move(str(f), str(INBOX / 'processed' / f.name))
            log('inbox', f.name, 'accepted' if ok else f'rejected: {why}')


def ingest_accepted(st):
    for f in sorted((INBOX / 'accepted').glob('*.json')):
        spec = read_json(f)
        if spec and spec['id'] not in st['done'] and not any(q['id'] == spec['id'] for q in st['queue']):
            st['queue'].append(spec)
            if st.get('round_active'):
                st['round_active']['n_trials'] = st['round_active'].get('n_trials', 0) + 1
            log('queued agent trial', spec['id'])
        shutil.move(str(f), str(INBOX / 'queued' / f.name))


def maybe_start_round(st):
    if st.get('round_active') or st['round'] >= MAX_ROUNDS or time.time() < st.get('next_round_after', 0):
        return False
    if len([q for q in st['queue'] if q['id'].startswith('R')]) > MAX_PENDING_AGENT_TRIALS:
        return False
    start_round(st)
    return True


def start_round(st):
    """Launch one headless Claude Code round in the background; scored trials keep running meanwhile."""
    st['round'] += 1
    rid = f'R{st["round"]:03d}'
    rdir = OUT / 'rounds' / rid
    rdir.mkdir(parents=True, exist_ok=True)
    os.chmod(rdir, 0o777)
    round_context(st, rdir)
    prompt = (SCRIPTS / 'PROMPT.md').read_text().replace('{{ROUND}}', rid).replace('{{ROUND_DIR}}', str(rdir)) \
        .replace('{{TARGET}}', str(TARGET)).replace('{{MAX_TRIALS}}', str(MAX_TRIALS_PER_ROUND)) \
        .replace('{{ROUND_MINUTES}}', str(ROUND_TIMEOUT // 60))
    (rdir / 'prompt.md').write_text(prompt)
    cmd = ['sudo', '-u', AGENT_USER, '-H', '--', 'bash', '-lc',
           f'cd {OPT_REPO} && timeout {ROUND_TIMEOUT} {CLAUDE} -p "$(cat {rdir}/prompt.md)" '
           f'--dangerously-skip-permissions --output-format stream-json --verbose']
    with open(rdir / 'claude_stream.jsonl', 'w') as f, open(rdir / 'claude_stderr.log', 'w') as fe:
        p = subprocess.Popen(cmd, stdout=f, stderr=fe, start_new_session=True)
    ROUND_PROC[rid] = p
    st['round_active'] = {'rid': rid, 'pid': p.pid, 'started': time.time(), 'n_trials': 0}
    st['last_was_trial'] = True
    save_state(st)
    log('agent round', rid, 'started pid', p.pid)


def poll_round(st):
    ra = st.get('round_active')
    if not ra:
        return
    p = ROUND_PROC.get(ra['rid'])
    rc = p.poll() if p is not None else None
    alive = (rc is None) if p is not None else pid_alive(ra['pid'])
    if alive and time.time() - ra['started'] < ROUND_TIMEOUT + 900:
        return
    if alive:
        try:
            os.killpg(ra['pid'], signal.SIGTERM)
        except Exception:  # noqa: BLE001
            pass
    finish_round(st, ra, rc)


def finish_round(st, ra, rc):
    rid = ra['rid']
    rdir = OUT / 'rounds' / rid
    st['round_active'] = None
    g = read_json(GPU_DIR / 'grant.json') or {}
    if g.get('active'):
        end_grant(g, 'round ended')
    else:
        kill_agent_gpu_procs()
    try:
        (GPU_DIR / 'request.json').unlink()
    except FileNotFoundError:
        pass
    ingest_accepted(st)
    n = st_n = ra.get('n_trials', 0)
    plan = read_json(rdir / 'plan.json')
    accepted, rejected = [], []
    for s in (plan or {}).get('trials', []):
        if n >= MAX_TRIALS_PER_ROUND:
            rejected.append({'spec': s, 'why': 'round trial budget used up'})
            continue
        ok, why = validate_spec(s, rid)
        if ok:
            accepted.append(s)
            n += 1
        else:
            rejected.append({'spec': s, 'why': why})
    st['queue'].extend(accepted)
    info = {'round': rid, 'rc': rc, 'elapsed_s': round(time.time() - ra['started']), 'plan_found': bool(plan),
            'submitted_during_round': st_n, 'accepted_from_plan': [s['id'] for s in accepted], 'rejected': rejected}
    write_json(rdir / 'controller_round.json', info)
    if n:
        st['round_failures'] = 0
    else:
        st['round_failures'] += 1
        backoff = min(4 * 3600, 1800 * 2 ** (st['round_failures'] - 1))
        st['next_round_after'] = time.time() + backoff
        log('round', rid, 'produced no runnable trials; backoff', backoff)
    if plan and plan.get('done_reason'):
        st['agent_done_reason'] = plan['done_reason']
    log('agent round', rid, 'finished rc', rc, 'trials', n)
    save_state(st)


def validate_spec(s, rid):
    if not isinstance(s, dict) or not tr.ID_RE.match(str(s.get('id', ''))):
        return False, 'bad id'
    if not s['id'].startswith(rid + '_'):
        s['id'] = f"{rid}_{s['id']}"
    st_ = load_state()
    if (s['id'] in st_['done'] or (OUT / 'trials' / s['id']).exists() or any(q['id'] == s['id'] for q in st_['queue'])
            or any((read_json(f) or {}).get('id') == s['id'] for f in (INBOX / 'accepted').glob('*.json'))):
        return False, 'duplicate id'
    if s.get('src', 'baseline') not in ('baseline', 'opt'):
        return False, 'src must be baseline or opt'
    if s.get('src') == 'opt':
        try:
            s['commit'] = git_opt('rev-parse', '--verify', f"{s.get('commit', 'HEAD')}^{{commit}}")
        except Exception as e:  # noqa: BLE001
            return False, f'commit not found: {e}'
    helptxt = HELP_TXT.read_text() if HELP_TXT.exists() else ''
    for k in (s.get('args') or {}):
        if not re.match(r'^--[a-z0-9-]+$', k) or (helptxt and k not in helptxt):
            return False, f'unknown flag {k}'
        if k in ('--model-path', '--host', '--port', '--tp', '--served-model-name'):
            return False, f'flag {k} is fixed'
    for k in (s.get('env') or {}):
        if not re.match(r'^[A-Z][A-Z0-9_]*$', k):
            return False, f'bad env {k}'
    s['reps'] = 1
    s['cells'] = None
    s['tier'] = 'fast' if s.get('tier') == 'fast' else 'screen'
    s.pop('confirms', None)
    s['profile'] = bool(s.get('profile'))
    return True, ''


def target_check(st):
    best = best_trial()
    if not best or best['confirmed_score'] < TARGET:
        return False
    fid = best['id'] + '_full'
    if fid not in st['done'] and not any(q['id'] == fid for q in st['queue']):
        st['queue'].insert(0, dict({k: v for k, v in best['spec'].items() if k not in ('confirms', 'tier')}, id=fid, reps=1, profile=True,
                                   cells=['gate_smoke', 'gsm8k_dev', 'needle', 'consistency', 'mt_c1', 'mt_c16',
                                          'sharegpt_c128', 'agentx_c4', 'agentx_c16']))
        return False
    r = read_json(OUT / 'trials' / fid / 'result.json') or {}
    return r.get('status') == 'OK' and (r.get('score') or 0) >= TARGET * 0.95


# ----------------------------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_dirs()
    if not HELP_TXT.exists():
        shutil.copy(pathlib.Path(__file__).with_name('sglang_launch_help.txt'), HELP_TXT)
    st = load_state()
    if st['phase'] == 'baseline' and not st['queue'] and 'B000_baseline' not in st['done']:
        st['queue'].append(spec_for('B000_baseline', hyp='official cookbook RTX PRO 6000 config', reps=3, profile=True))
    save_state(st)
    log('controller start, phase', st['phase'], 'queue', [q['id'] for q in st['queue']],
        'round_active', st.get('round_active'))
    InboxValidator().start()
    while True:
        st = load_state()
        if (OUT / 'STOP').exists():
            set_status(st, 'STOPPED by STOP file' + (' (agent round keeps running detached)' if st.get('round_active') else ''))
            log('STOP file present, exiting')
            return 0
        ingest_accepted(st)
        poll_round(st)
        save_state(st)
        if st['phase'] == 'agent' and st['queue']:
            maybe_start_round(st)  # next round may start while earlier submissions are still being scored
        if handle_gpu_lending(st):
            save_state(st)
            time.sleep(10)
            continue
        if st['queue']:
            if not gpu_gate(st):
                time.sleep(60)
                continue
            spec = st['queue'].pop(0)
            save_state(st)
            set_status(st, f'running trial {spec["id"]}', current=spec)
            res = tr.run_trial(spec, read_json(OUT / 'baseline.json'))
            st = load_state()
            st['last_was_trial'] = True
            after_trial(st, spec, res)
            maybe_baseline_recheck(st)
            save_state(st)
            try:
                report.write_report()
            except Exception as e:  # noqa: BLE001
                log('report failed', e)
            continue
        # queue empty -> advance phase
        idle = False
        if st['phase'] == 'baseline':
            if not (OUT / 'baseline.json').exists():
                set_status(st, 'FAILED: baseline did not produce valid results; see trials/B000_baseline')
                log('baseline failed; waiting for operator')
                time.sleep(600)
                continue
            st['phase'] = 'sweep'
            st['queue'] = [spec_for(t, a, e, h, tier='screen') for t, a, e, h in SWEEP]
        elif st['phase'] == 'sweep':
            st['phase'] = 'combine'
            plan_combine(st)
        elif st['phase'] in ('combine', 'agent'):
            st['phase'] = 'agent'
            pending = [q for q in st['queue'] if q['id'].startswith('R')]
            if target_check(st):
                st['phase'] = 'done'
            elif st['queue']:
                pass
            elif st.get('round_active'):
                set_status(st, f"agent round {st['round_active']['rid']} running; waiting for its submissions")
                idle = True
            elif len(pending) > MAX_PENDING_AGENT_TRIALS:
                pass
            elif st['round'] >= MAX_ROUNDS:
                st['phase'] = 'done'
                st['done_reason'] = f'max rounds {MAX_ROUNDS} reached'
            elif time.time() < st.get('next_round_after', 0):
                set_status(st, f'agent backoff until {time.ctime(st["next_round_after"])}')
                idle = True
            else:
                start_round(st)
        elif st['phase'] == 'done':
            ra = st.get('round_active')
            if ra:
                try:
                    os.killpg(ra['pid'], signal.SIGTERM)
                except Exception:  # noqa: BLE001
                    pass
                finish_round(st, ra, None)
            save_state(st)
            report.write_report()
            set_status(st, 'DONE: ' + st.get('done_reason', f'target {TARGET} reached and confirmed'))
            log('campaign done')
            return 0
        save_state(st)
        if idle:
            time.sleep(10)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    sys.exit(main())
