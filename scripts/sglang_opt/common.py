"""DS4F test configuration. The baseline is a sibling repository.
Frozen trials export only the sglang-opt subtree from this repository.
"""
import datetime, json, os, pathlib, shlex, subprocess, time, urllib.request

ROOT = pathlib.Path(os.environ.get('DEEPSEEK_PROJECT_ROOT', pathlib.Path(__file__).resolve().parents[2]))
OUT = pathlib.Path(os.environ.get('SGLANG_OPT_OUTPUT', ROOT / 'results/sglang-live'))
DOCS = ROOT / 'docs/sglang_opt_rtx6000'
SCRIPTS = ROOT / 'scripts/sglang_opt'
BASE_SRC = pathlib.Path(os.environ.get('SGLANG_BASE_ROOT', ROOT.parent / 'OminiX-ds4f-SGLang-base/upstream/main'))
OPT_REPO = ROOT / 'sglang-opt'
RUNS_DIR = ROOT / 'sglang-opt-runs'        # frozen worktrees, one per tested commit
BASE_PY = os.environ.get('SGLANG_PYTHON', str(BASE_SRC / '.venv/bin/python'))
MODEL_PATH = os.environ.get('DEEPSEEK_MODEL_PATH', str(ROOT.parent / 'models/DeepSeek-V4.1-Flash-1214'))
SERVED = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
DATA = ROOT / 'datasets/deepseek-inference-bench-v1'

TRIAL_PORT = 31010
DEV_PORT = 31020
TRIAL_PROG = 'chenxiang-baseline-sglang-opt-engine'
DEV_PROG = 'chenxiang-baseline-sglang-opt-dev'
OFFICIAL_PROGS = ['chenxiang-baseline-sglang-official-engine', 'chenxiang-baseline-sglang-official-router']

# Ordered flag -> value (None = boolean flag). Host/port are appended per launch.
BASELINE_ARGS = {
    '--trust-remote-code': None,
    '--model-path': MODEL_PATH,
    '--served-model-name': SERVED,
    '--tp': '8',
    '--ep-size': '8',
    '--engram-config': '{"placement": "cpu", "replication": "per_node"}',
    '--enable-deepseek-v4-fp4-indexer': None,
    '--context-length': '262144',
    '--mem-fraction-static': '0.70',
    '--fp8-gemm-backend': 'flashinfer_cutlass',
    '--speculative-algorithm': 'DSPARK',
    '--speculative-dspark-block-size': '5',
    '--cuda-graph-backend-prefill': 'breakable',
    '--cuda-graph-max-bs-prefill': '2048',
    '--cuda-graph-backend-decode': 'full',
    '--cuda-graph-max-bs-decode': '128',
    '--max-running-requests': '128',
    '--chunked-prefill-size': '8192',
    '--reasoning-parser': 'auto',
    '--tool-call-parser': 'auto',
    '--enable-metrics': None,
}
BASELINE_ENV = {
    'NCCL_P2P_LEVEL': 'NODE',
    'NCCL_IB_DISABLE': '1',
    'NCCL_MIN_NCHANNELS': '16',
    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    'TOKENIZERS_PARALLELISM': 'false',
}


def admin_key():
    """Local admin key for /start_profile & /flush_cache (engines listen on 127.0.0.1 only)."""
    p = OUT / '.admin_key'
    if not p.exists():
        import secrets
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as stream:
            stream.write(secrets.token_hex(16))
        os.chmod(p, 0o600)
    return p.read_text().strip()


def admin_headers():
    return {'Authorization': 'Bearer ' + admin_key()}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def log(*a):
    print(now(), *a, flush=True)


def read_json(p, default=None):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except Exception:
        return default


def write_json(p, obj):
    p = pathlib.Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(tmp, p)


def sh(cmd, check=False, timeout=None, **kw):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout, **kw)
    if check and r.returncode != 0:
        raise RuntimeError(f'{cmd} -> {r.returncode}: {r.stderr[-2000:]}')
    return r


def sudo():
    return [] if os.geteuid() == 0 else ['sudo', '-n']


def sv(*args):
    return sh(sudo() + ['supervisorctl', *args]).stdout


def prog_running(name):
    s = sv('status', name)
    return 'RUNNING' in s or 'STARTING' in s


def gpu_mem_used():
    out = sh('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits').stdout.split()
    return [int(x) for x in out if x.strip().isdigit()]


def healthy(url, path='/health', timeout=5):
    try:
        with urllib.request.urlopen(url + path, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def merge_args(base, delta):
    """delta: {flag: "value" | true (boolean flag) | false (remove flag)}"""
    args = dict(base)
    for k, v in (delta or {}).items():
        if not k.startswith('--'):
            raise ValueError(f'bad flag {k!r}')
        if v is False:
            args.pop(k, None)
        elif v is True or v is None:
            args[k] = None
        else:
            args[k] = str(v)
    return args


def argv_from(args):
    out = []
    for k, v in args.items():
        out.append(k)
        if v is not None:
            out.append(v)
    return out


def git_opt(*a, check=True):
    return sh(['git', '-C', str(ROOT), *a], check=check).stdout.strip()


def ensure_worktree(commit):
    """Materialize the selected SGLang source without creating nested repositories."""
    import tempfile
    full = git_opt('rev-parse', '--verify', '--end-of-options', f'{commit}^{{commit}}')
    dest = RUNS_DIR / full
    if not dest.exists():
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUNS_DIR) as folder:
            tmp = pathlib.Path(folder)
            archive = tmp / 'source.tar'
            subprocess.run(['git', '-C', str(ROOT), 'archive', '-o', str(archive),
                            f'{full}:sglang-opt'], check=True)
            tree = tmp / 'source'
            tree.mkdir()
            subprocess.run(['tar', '-xf', str(archive), '-C', str(tree)], check=True)
            tree.rename(dest)
    if not (dest / 'python/sglang/__init__.py').is_file():
        raise RuntimeError(f'Incomplete source snapshot at {dest}')
    return full, dest / 'python'


def write_engine_cmd(dirpath, spec, port, log_path):
    """Write the exec script the supervisor wrapper runs; returns the resolved launch description."""
    dirpath = pathlib.Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    env = dict(BASELINE_ENV)
    for k, v in (spec.get('env') or {}).items():
        if v is None or v is False:
            env.pop(k, None)
        else:
            env[k] = str(v)
    src = spec.get('src', 'baseline')
    resolved = {'src': src}
    if src == 'baseline':
        workdir, pypath = BASE_SRC, str(BASE_SRC / 'python')
    elif src == 'opt':
        full, pyd = ensure_worktree(spec['commit'])
        resolved['commit'] = full
        workdir, pypath = pyd.parent, str(pyd)
    elif src == 'dev':  # agent's live working tree: dev engine only, never scored
        workdir, pypath = OPT_REPO, str(OPT_REPO / 'python')
    else:
        raise ValueError(f'unknown src {src}')
    if pypath:
        env['PYTHONPATH'] = pypath
    py = spec.get('python') or BASE_PY
    args = merge_args(BASELINE_ARGS, spec.get('args'))
    argv = [py, '-m', 'sglang.launch_server', *argv_from(args), '--host', '127.0.0.1', '--port', str(port),
            '--admin-api-key', admin_key()]
    lines = ['#!/bin/bash', f'cd {shlex.quote(str(workdir))}']
    lines += [f'export {k}={shlex.quote(v)}' for k, v in env.items()]
    lines.append('exec ' + ' '.join(shlex.quote(a) for a in argv) + f' >> {shlex.quote(str(log_path))} 2>&1')
    (dirpath / 'engine_cmd.sh').write_text('\n'.join(lines) + '\n')
    (dirpath / 'engine_cmd.sh').chmod(0o600)
    # The launcher needs the key, but persisted launch descriptions must not contain it.
    argv = argv[:-1] + ['<redacted>']
    resolved.update({'argv': argv, 'env': env, 'workdir': str(workdir), 'python': py})
    return resolved


def wait_gpus_free(limit_mib=1000, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = gpu_mem_used()
        if m and max(m) < limit_mib:
            return True
        time.sleep(5)
    return False


def official_service_running():
    return any(prog_running(p) for p in OFFICIAL_PROGS)


def deepinfer_jobs_running():
    st = sv('status')
    return [l.split()[0] for l in st.splitlines()
            if l.startswith('chenxiang-deepinfer-agent-job') and ('RUNNING' in l or 'STARTING' in l)]


# ------------------------------------------------------------------------------- GPU lending (agent rounds)
# The controller is the only arbiter of the 8 GPUs. During agent rounds the agent asks for them with
# `agentctl.py gpu-acquire`; the controller grants between trials (OUT/gpu/grant.json) and takes them back on
# release / expiry / round end. Files: request.json + release.json (agent-written), grant.json (controller-written).
GPU_DIR = OUT / 'gpu'
INBOX = OUT / 'inbox'
GRANT_MAX_MIN = 60


def grant_info():
    g = read_json(GPU_DIR / 'grant.json') or {}
    if g.get('active') and g.get('expires_at', 0) > time.time():
        return g
    return None
