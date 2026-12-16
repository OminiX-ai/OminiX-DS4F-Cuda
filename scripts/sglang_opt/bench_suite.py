#!/usr/bin/env python3
"""Fixed benchmark + development quality gates for the SGLang RTX PRO 6000 optimization campaign.

Runs against an already running engine (OpenAI-compatible /v1/chat/completions, streaming).
Every perf cell flushes the radix cache first, so cells are independent and repeatable.

Cells (fast suite, ~17 min on the baseline):
  gate_smoke      4 short chats must succeed
  gsm8k_dev       200 GSM8K *train* questions (never the formal test/oracle set), T=0, thinking off
  needle          6 synthetic passkey retrievals at ~32K / ~100K / ~200K tokens
  consistency     16 SPEED-Bench prompts, T=0, 128 tokens; token-prefix agreement vs baseline (report only)
  mt_c1           real multi-turn agentic sessions (Thoughtworks SWE traces), 1 lane, 3 sessions x <=12 turns
  mt_c16          same, 16 concurrent lanes, 32 sessions x <=12 turns  (multi-concurrency + KV reuse)
  sharegpt_c128   640 ShareGPT prompts, fixed output lengths, 128 concurrent (throughput)
  agentx_c4       official AgentX client (agentx-harness 1.0.14), 4 lanes, 240 s, fixed seed
Optional:
  agentx_c16      AgentX, 16 lanes, 600 s (full suite)
  profile         torch-profiler capture of decode steps at 1 x 64K and 16 x 24K context; top-kernel summary

Usage: bench_suite.py --url http://127.0.0.1:31010 --out DIR [--cells a,b] [--baseline-consistency FILE]
"""
import argparse, asyncio, gzip, hashlib, json, math, os, pathlib, random, re, statistics, subprocess, sys, time
import urllib.request

import aiohttp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, MODEL_PATH, OUT, ROOT, SERVED, admin_headers, log, read_json, write_json  # noqa: E402

WL = OUT / 'workloads'
FAST_CELLS = ['gate_smoke', 'gsm8k_dev', 'needle', 'consistency', 'mt_c1', 'mt_c16', 'sharegpt_c128', 'agentx_c4']
# screen tier: same cells minus AgentX (35% of suite time, noisiest metric); scored on the first 4 metrics only
SCREEN_CELLS = [c for c in FAST_CELLS if c != 'agentx_c4']
# (cell, metric, direction) -> scored with geometric mean of ratios vs baseline
from repetition_score import SCORE_METRICS, SCREEN_METRICS, score


def sha(s):
    return hashlib.sha1(s.encode()).hexdigest()


# ----------------------------------------------------------------------------------------------- workloads
def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)


def _merge(msgs):
    out = []
    for m in msgs:
        if out and out[-1]['role'] == m['role']:
            out[-1]['content'] += '\n\n' + m['content']
        else:
            out.append(dict(m))
    return out


def prepare_workloads():
    """Deterministic workload files, built once and then frozen (sha recorded)."""
    WL.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    if not (WL / 'mt_sessions.json').exists():
        s = pd.read_parquet(DATA / 'raw/thoughtworks/sessions.parquet')
        s['max_isl'] = s['max_isl'].astype(int)
        s['n_turns'] = s['n_turns'].astype(int)
        s = s[(s.max_isl >= 24000) & (s.max_isl <= 110000) & (s.n_turns >= 8)].copy()
        s['h'] = s.session_id.map(sha)
        s = s.sort_values('h').head(64)
        sessions = []
        for _, r in s.iterrows():
            msgs = []
            for m in json.loads(r.messages_json):
                role, content = m.get('role'), m.get('content') or ''
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                if role == 'assistant' and m.get('tool_calls_json'):
                    content += '\n<tool_call>' + str(m['tool_calls_json']) + '</tool_call>'
                if role == 'tool':
                    role, content = 'user', '<tool_result>\n' + content + '\n</tool_result>'
                if role not in ('system', 'user', 'assistant'):
                    role = 'user'
                msgs.append({'role': role, 'content': content})
            msgs = _merge(msgs)
            turns = [i for i, m in enumerate(msgs) if m['role'] == 'assistant' and i > 0]
            turns = turns[-12:]
            if len(turns) < 4:
                continue
            sessions.append({'id': r.session_id, 'messages': msgs,
                             'turns': [{'k': i, 'max_tokens': max(16, min(384, int(len(msgs[i]['content']) / 3.5)))}
                                       for i in turns]})
        write_json(WL / 'mt_sessions.json', sessions)
    if not (WL / 'sharegpt.json').exists():
        rows = [json.loads(l) for l in open(DATA / 'workloads/sharegpt.jsonl')]
        rows = [r for r in rows if int(r['raw_prompt_tokens']) <= 4096]
        rows.sort(key=lambda r: sha(r['id']))
        write_json(WL / 'sharegpt.json', [{'id': r['id'], 'prompt': r['prompt'],
                                           'max_tokens': max(16, min(1024, int(r['historical_output_tokens'])))}
                                          for r in rows[:640]])
    if not (WL / 'gsm8k_dev.json').exists():
        d = pd.read_parquet(OUT / 'devdata/main/train-00000-of-00001.parquet')
        rows = [{'id': f'gsm8k_train:{i}', 'q': q, 'a': a.split('####')[-1].strip().replace(',', '')}
                for i, (q, a) in enumerate(zip(d.question, d.answer))]
        rows.sort(key=lambda r: sha(r['id']))
        write_json(WL / 'gsm8k_dev.json', rows[:200])
    if not (WL / 'consistency.json').exists():
        q = pd.read_parquet(DATA / 'raw/speed/qualitative/test-00000-of-00001.parquet')
        q['h'] = q.question_id.map(sha)
        picks = []
        for cat, g in q.sort_values('h').groupby('category'):
            for _, r in g.head(2).iterrows():
                picks.append({'id': r.question_id, 'category': cat, 'prompt': str(r.turns[0])[:6000]})
        picks.sort(key=lambda r: sha(r['id']))
        write_json(WL / 'consistency.json', picks[:16])
    if not (WL / 'needle.json').exists():
        tok = _tokenizer()
        filler_rows = [json.loads(l)['prompt'] for l in open(DATA / 'workloads/sharegpt.jsonl')]
        filler_rows.sort(key=sha)
        filler = '\n\n'.join(filler_rows)
        ids = tok.encode(filler, add_special_tokens=False)
        rng = random.Random(20261124)
        items = []
        for n_tok in (32000, 100000, 200000):
            for depth in (0.25, 0.75):
                key = str(rng.randint(10**6, 10**7 - 1))
                body = ids[:n_tok]
                cut = int(len(body) * depth)
                text = (tok.decode(body[:cut]) + f'\n\nIMPORTANT: the secret passkey is {key}. Remember it.\n\n'
                        + tok.decode(body[cut:]))
                items.append({'id': f'needle_{n_tok}_{depth}', 'tokens': n_tok, 'key': key,
                              'prompt': text + '\n\nWhat is the secret passkey mentioned above? Reply with the number only.'})
        write_json(WL / 'needle.json', items)
    man = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(WL.glob('*.json')) if p.name != 'manifest.json'}
    write_json(WL / 'manifest.json', man)
    return man


# ----------------------------------------------------------------------------------------------- client
async def chat(session, url, messages, max_tokens, ignore_eos=True, temperature=0.0):
    body = {'model': SERVED, 'messages': messages, 'max_tokens': max_tokens, 'temperature': temperature,
            'stream': True, 'stream_options': {'include_usage': True}}
    if ignore_eos:
        body['ignore_eos'] = True
    t0 = time.perf_counter()
    ttft, text, usage, times = None, [], {}, []
    try:
        async with session.post(url + '/v1/chat/completions', json=body) as resp:
            if resp.status != 200:
                return {'ok': False, 'error': f'HTTP {resp.status}: {(await resp.text())[:300]}'}
            buf = b''
            async for chunk in resp.content.iter_any():
                buf += chunk
                while b'\n' in buf:
                    line, buf = buf.split(b'\n', 1)
                    line = line.strip()
                    if not line.startswith(b'data:'):
                        continue
                    data = line[5:].strip()
                    if data == b'[DONE]':
                        continue
                    ev = json.loads(data)
                    if ev.get('usage'):
                        usage = ev['usage']
                    for ch in ev.get('choices') or []:
                        d = ch.get('delta') or {}
                        piece = (d.get('content') or '') + (d.get('reasoning_content') or '')
                        if piece:
                            t = time.perf_counter()
                            if ttft is None:
                                ttft = t - t0
                            times.append(t)
                            text.append(piece)
    except Exception as e:  # noqa: BLE001
        return {'ok': False, 'error': repr(e)[:300]}
    e2e = time.perf_counter() - t0
    n = int(usage.get('completion_tokens') or 0)
    if ttft is None or n == 0:
        return {'ok': False, 'error': 'no tokens', 'e2e': e2e}
    return {'ok': True, 'ttft': ttft, 'e2e': e2e, 'n_out': n, 'n_in': int(usage.get('prompt_tokens') or 0),
            'tpot': (e2e - ttft) / max(1, n - 1), 'text': ''.join(text)}


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    f, c = math.floor(k), math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


def metrics_text(url):
    try:
        with urllib.request.urlopen(url + '/metrics', timeout=10) as r:
            return r.read().decode()
    except Exception:
        return ''


def metric_sum(txt, name, label_filter=None):
    tot, found = 0.0, False
    for line in txt.splitlines():
        if line.startswith(name + '{') or line.startswith(name + ' '):
            if label_filter and label_filter not in line:
                continue
            try:
                tot += float(line.rsplit(' ', 1)[1]); found = True
            except ValueError:
                pass
    return tot if found else None


def flush_cache(url):
    for _ in range(30):
        try:
            req = urllib.request.Request(url + '/flush_cache', method='POST', headers=admin_headers())
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def summarize(results, wall, m0, m1):
    ok = [r for r in results if r.get('ok')]
    out = {'n': len(results), 'n_ok': len(ok), 'n_err': len(results) - len(ok), 'wall_s': round(wall, 2)}
    if ok:
        out.update({
            'out_tok_s': round(sum(r['n_out'] for r in ok) / wall, 2),
            'ttft_p50': round(pct([r['ttft'] for r in ok], 50), 4), 'ttft_p90': round(pct([r['ttft'] for r in ok], 90), 4),
            'tpot_p50': round(pct([r['tpot'] for r in ok], 50), 5), 'tpot_p90': round(pct([r['tpot'] for r in ok], 90), 5),
            'interactivity_p90': round(1.0 / pct([r['e2e'] / r['n_out'] for r in ok], 90), 3),
            'in_tokens': sum(r['n_in'] for r in ok), 'out_tokens': sum(r['n_out'] for r in ok),
        })
    p0, p1 = metric_sum(m0, 'sglang:prompt_tokens_total'), metric_sum(m1, 'sglang:prompt_tokens_total')
    c0, c1 = metric_sum(m0, 'sglang:cached_tokens_total') or 0.0, metric_sum(m1, 'sglang:cached_tokens_total') or 0.0
    if p0 is not None and p1 is not None and p1 > p0:
        out['cache_hit'] = round((c1 - c0) / (p1 - p0), 4)
    acc = metric_sum(m1, 'sglang:spec_accept_length')
    if acc is not None:
        out['spec_accept_len_gauge'] = round(acc, 3)
    errs = [r.get('error') for r in results if not r.get('ok')]
    if errs:
        out['errors_sample'] = errs[:5]
    return out


def new_session(conc):
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                 connector=aiohttp.TCPConnector(limit=max(conc, 8) + 8))


async def run_pool(url, jobs, conc):
    """jobs: list of (messages, max_tokens, ignore_eos)."""
    sem = asyncio.Semaphore(conc)
    async with new_session(conc) as s:
        async def one(j):
            async with sem:
                return await chat(s, url, j[0], j[1], ignore_eos=j[2])
        return await asyncio.gather(*[one(j) for j in jobs])


async def run_sessions(url, sessions, lanes):
    q = asyncio.Queue()
    for ss in sessions:
        q.put_nowait(ss)
    results = []
    async with new_session(lanes) as s:
        async def lane():
            while not q.empty():
                ss = q.get_nowait()
                for t in ss['turns']:
                    r = await chat(s, url, ss['messages'][:t['k']], t['max_tokens'])
                    r['session'] = ss['id']
                    results.append(r)
        await asyncio.gather(*[lane() for _ in range(lanes)])
    return results


# ----------------------------------------------------------------------------------------------- cells
def cell_gate_smoke(url, outdir, **_):
    jobs = [([{'role': 'user', 'content': q}], 32, False) for q in
            ['What is 2+2? Answer with a number.', 'Name the capital of France.', 'Say hello.', 'Count from 1 to 5.']]
    res = asyncio.run(run_pool(url, jobs, 4))
    ok = all(r.get('ok') for r in res)
    return {'pass': ok, 'answers': [r.get('text', r.get('error'))[:80] for r in res]}


NUM = re.compile(r'-?\d[\d,]*\.?\d*')


def _gsm_extract(text):
    tail = text.split('####')[-1] if '####' in text else text
    nums = NUM.findall(tail.replace('$', ''))
    if not nums:
        return None
    return nums[-1].replace(',', '').rstrip('.')


def cell_gsm8k_dev(url, outdir, **_):
    rows = read_json(WL / 'gsm8k_dev.json')
    suffix = "\nSolve the problem step by step, then give the final numeric answer on the last line as '#### <number>'."
    jobs = [([{'role': 'user', 'content': r['q'] + suffix}], 768, False) for r in rows]
    t0 = time.perf_counter()
    res = asyncio.run(run_pool(url, jobs, 32))
    correct, per = 0, []
    for r, out in zip(rows, res):
        pred = _gsm_extract(out.get('text', '')) if out.get('ok') else None
        try:
            good = pred is not None and abs(float(pred) - float(r['a'])) < 1e-6
        except ValueError:
            good = False
        correct += good
        per.append({'id': r['id'], 'ok': out.get('ok'), 'pred': pred, 'gold': r['a'], 'correct': good})
    write_json(outdir / 'gsm8k_dev_items.json', per)
    return {'n': len(rows), 'correct': correct, 'accuracy': round(correct / len(rows), 4),
            'errors': sum(1 for o in res if not o.get('ok')), 'wall_s': round(time.perf_counter() - t0, 1)}


def cell_needle(url, outdir, **_):
    items = read_json(WL / 'needle.json')
    jobs = [([{'role': 'user', 'content': it['prompt']}], 32, False) for it in items]
    res = asyncio.run(run_pool(url, jobs, 2))
    per = [{'id': it['id'], 'ok': o.get('ok'), 'found': it['key'] in (o.get('text') or ''),
            'answer': (o.get('text') or o.get('error') or '')[:60], 'ttft': o.get('ttft')} for it, o in zip(items, res)]
    write_json(outdir / 'needle_items.json', per)
    return {'n': len(items), 'found': sum(p['found'] for p in per), 'items': per}


def cell_consistency(url, outdir, baseline_file=None, **_):
    items = read_json(WL / 'consistency.json')
    jobs = [([{'role': 'user', 'content': it['prompt']}], 128, False) for it in items]
    res = asyncio.run(run_pool(url, jobs, 16))
    texts = {it['id']: (o.get('text') if o.get('ok') else None) for it, o in zip(items, res)}
    write_json(outdir / 'consistency_texts.json', texts)
    out = {'n': len(items), 'ok': sum(1 for t in texts.values() if t)}
    base = read_json(baseline_file) if baseline_file else None
    if base:
        agree = []
        for k, t in texts.items():
            b = base.get(k)
            if not t or not b:
                continue
            tw, bw = t.split(), b.split()
            n = 0
            for x, y in zip(tw, bw):
                if x != y:
                    break
                n += 1
            agree.append(n / max(1, min(len(tw), len(bw))))
        out['prefix_agreement_mean'] = round(sum(agree) / len(agree), 4) if agree else None
        out['exact_match'] = sum(1 for k, t in texts.items() if t and t == base.get(k))
    return out


def _perf_cell(url, outdir, name, runner):
    flush_cache(url)
    m0 = metrics_text(url)
    t0 = time.perf_counter()
    res = runner()
    wall = time.perf_counter() - t0
    m1 = metrics_text(url)
    with open(outdir / f'{name}_requests.jsonl', 'w') as f:
        for r in res:
            f.write(json.dumps({k: v for k, v in r.items() if k != 'text'}) + '\n')
    return summarize(res, wall, m0, m1)


def cell_mt(url, outdir, lanes, n_sessions, offset, name, **_):
    sess = read_json(WL / 'mt_sessions.json')[offset:offset + n_sessions]
    return _perf_cell(url, outdir, name, lambda: asyncio.run(run_sessions(url, sess, lanes)))


def cell_sharegpt(url, outdir, conc, name, **_):
    rows = read_json(WL / 'sharegpt.json')
    jobs = [([{'role': 'user', 'content': r['prompt']}], r['max_tokens'], True) for r in rows]
    return _perf_cell(url, outdir, name, lambda: asyncio.run(run_pool(url, jobs, conc)))


def cell_agentx(url, outdir, conc, duration, name, **_):
    flush_cache(url)
    art = outdir / f'{name}_aiperf'
    cmd = [str(ROOT / '.venv-agentx/bin/agentx'), 'profile', '--url', url, '--endpoint', '/v1/chat/completions',
           '--model', SERVED, '--tokenizer', MODEL_PATH, '--tokenizer-trust-remote-code',
           '--concurrency', str(conc), '--public-dataset', 'semianalysis_cc_traces_weka_062126_256k',
           '--benchmark-duration', str(duration), '--benchmark-grace-period', '600', '--random-seed', '20261124',
           '--server-metrics', url + '/metrics', '--output-artifact-dir', str(art), '--unsafe-override']
    hf = os.environ.get('AGENTX_HF_HOME', str(ROOT / '.hf_agentx'))
    env = dict(os.environ, HF_HOME=hf, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', AIPERF_HTTP_TCP_USER_TIMEOUT='900000')
    t0 = time.perf_counter()
    with open(outdir / f'{name}.log', 'w') as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=duration + 1500).returncode
    d = read_json(art / 'profile_export_aiperf.json') or {}

    def g(k, f='avg'):
        v = d.get(k)
        return v.get(f) if isinstance(v, dict) else None
    out = {'rc': rc, 'wall_s': round(time.perf_counter() - t0, 1), 'n_ok': g('request_count'),
           'error_rate_pct': g('request_error_rate'),
           'interactivity_p90': g('e2e_normalized_interactivity_p90'),
           'interactivity_p75': g('e2e_normalized_interactivity_p75'),
           'out_tok_s': g('output_token_throughput'), 'ttft_p50': g('time_to_first_token', 'p50'),
           'ttft_p90': g('time_to_first_token', 'p90'), 'itl_p50': g('inter_token_latency', 'p50'),
           'isl_p50': g('input_sequence_length', 'p50'), 'theoretical_prefix_hit': g('theoretical_prefix_cache_hit')}
    if rc != 0 or not out['interactivity_p90']:
        out['error'] = f'agentx rc={rc}'
    return out


def cell_profile(url, outdir, **_):
    """Profile decode at 1 x ~64K and 16 x ~24K contexts (rank-0 kernel time table)."""
    needle = read_json(WL / 'needle.json')
    long_prompt = needle[2]['prompt']  # ~100K tokens
    tok = _tokenizer()
    ids = tok.encode(long_prompt, add_special_tokens=False)
    p64 = tok.decode(ids[:64000])
    p24 = [tok.decode(ids[i * 1000: i * 1000 + 24000]) for i in range(16)]
    summary = {}
    for tag, prompts in (('c1_64k', [p64]), ('c16_24k', p24)):
        pdir = outdir / f'profile_{tag}'
        pdir.mkdir(parents=True, exist_ok=True)
        os.chmod(pdir, 0o777)
        jobs = [([{'role': 'user', 'content': p + '\n\nSummarize the text above in detail.'}], 4000, True) for p in prompts]

        async def go():
            task = asyncio.create_task(run_pool(url, jobs, len(jobs)))
            await asyncio.sleep(10 if tag == 'c1_64k' else 24)  # prefill done (TTFT ~6 s / ~18 s), decode lasts >15 s
            body = json.dumps({'output_dir': str(pdir), 'num_steps': 10, 'activities': ['GPU'],
                               'with_stack': False, 'record_shapes': False, 'profile_prefix': tag}).encode()
            req = urllib.request.Request(url + '/start_profile', data=body, method='POST',
                                         headers={'Content-Type': 'application/json', **admin_headers()})
            await asyncio.to_thread(urllib.request.urlopen, req, None, 300)
            return await task
        res = asyncio.run(go())
        t0 = time.time()  # wait until every rank has exported its trace (export blocks the scheduler)
        while time.time() - t0 < 300 and len([p for p in pdir.rglob('*') if p.is_file()]) < 8:
            time.sleep(10)
        time.sleep(10)
        summary[tag] = {'requests': summarize(res, 1, '', ''), 'kernels': parse_trace(pdir)}
    write_json(outdir / 'profile_summary.json', summary)
    return {'tags': list(summary), 'top': {k: v['kernels'].get('top', [])[:12] for k, v in summary.items()}}


def parse_trace(pdir):
    files = sorted([p for p in pathlib.Path(pdir).rglob('*.json*') if 'TP-0' in p.name or 'TP0' in p.name or 'rank0' in p.name]
                   or list(pathlib.Path(pdir).rglob('*.trace.json*')))
    if not files:
        return {'error': 'no trace file', 'files': [str(p) for p in pathlib.Path(pdir).rglob('*')][:20]}
    f = files[0]
    data = json.load(gzip.open(f) if f.suffix == '.gz' else open(f))
    ev = data.get('traceEvents', data) if isinstance(data, dict) else data
    k = {}
    t_min, t_max = None, None
    for e in ev:
        if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            n = e.get('name', '?')
            k[n] = k.get(n, 0.0) + float(e.get('dur', 0))
            ts, te = float(e['ts']), float(e['ts']) + float(e.get('dur', 0))
            t_min = ts if t_min is None else min(t_min, ts)
            t_max = te if t_max is None else max(t_max, te)
    tot = sum(k.values())
    top = sorted(k.items(), key=lambda x: -x[1])[:60]
    return {'file': str(f), 'gpu_busy_us': round(tot, 1), 'span_us': round((t_max or 0) - (t_min or 0), 1),
            'top': [{'name': n[:160], 'us': round(v, 1), 'pct': round(100 * v / tot, 2)} for n, v in top]}


CELL_FUNCS = {
    'gate_smoke': cell_gate_smoke,
    'gsm8k_dev': cell_gsm8k_dev,
    'needle': cell_needle,
    'consistency': cell_consistency,
    'mt_c1': lambda url, outdir, **kw: cell_mt(url, outdir, 1, 3, 0, 'mt_c1'),
    'mt_c16': lambda url, outdir, **kw: cell_mt(url, outdir, 16, 32, 3, 'mt_c16'),
    'sharegpt_c128': lambda url, outdir, **kw: cell_sharegpt(url, outdir, 128, 'sharegpt_c128'),
    'agentx_c4': lambda url, outdir, **kw: cell_agentx(url, outdir, 4, 240, 'agentx_c4'),
    'agentx_c16': lambda url, outdir, **kw: cell_agentx(url, outdir, 16, 600, 'agentx_c16'),
    'profile': cell_profile,
}


def run_suite(url, outdir, cells, baseline_consistency=None):
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = prepare_workloads()
    res = {'url': url, 'cells': {}, 'workload_manifest': manifest, 'started': time.time()}
    for c in cells:
        log('cell', c, 'start')
        t0 = time.time()
        try:
            r = CELL_FUNCS[c](url, outdir, baseline_file=baseline_consistency)
        except Exception as e:  # noqa: BLE001
            r = {'error': repr(e)[:500]}
        r['_elapsed_s'] = round(time.time() - t0, 1)
        res['cells'][c] = r
        write_json(outdir / 'suite.json', res)
        log('cell', c, json.dumps({k: v for k, v in r.items() if k not in ('items', 'answers', 'top')})[:600])
        if c == 'gate_smoke' and not r.get('pass'):
            res['aborted'] = 'smoke failed'
            break
    res['finished'] = time.time()
    write_json(outdir / 'suite.json', res)
    return res




if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cells', default=','.join(FAST_CELLS))
    ap.add_argument('--baseline-consistency')
    ap.add_argument('--prepare-only', action='store_true')
    a = ap.parse_args()
    if a.prepare_only:
        print(json.dumps(prepare_workloads(), indent=1))
        sys.exit(0)
    run_suite(a.url, a.out, [c for c in a.cells.split(',') if c], a.baseline_consistency)
