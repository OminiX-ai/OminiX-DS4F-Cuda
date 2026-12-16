#!/usr/bin/env python3
"""Manage only this project's loopback development service; run on the GPU host."""
import json, os, pathlib, secrets, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports'
PID = REPORT / 'dev-service.pid'
AUTH = ROOT / 'configs' / 'auth-dev.json'
SOCKET = ROOT / '.cache' / 'oasp.sock'

def stop():
    if PID.exists():
        pid = int(PID.read_text())
        cmdline = pathlib.Path(f'/proc/{pid}/cmdline')
        if cmdline.exists() and str(ROOT / 'target/release/ominix-ds4f-cuda').encode() in cmdline.read_bytes():
            os.kill(pid, signal.SIGINT)
            for _ in range(100):
                if not SOCKET.exists(): break
                time.sleep(.1)
        PID.unlink(missing_ok=True)

if sys.argv[1:] == ['stop']:
    stop()
else:
    REPORT.mkdir(exist_ok=True)
    AUTH.parent.mkdir(exist_ok=True)
    SOCKET.parent.mkdir(exist_ok=True)
    if PID.exists(): raise SystemExit('Existing owned PID record: stop this service first')
    if SOCKET.exists(): raise SystemExit('Existing UDS: inspect ownership before removing')
    if not AUTH.exists():
        entries = [dict(token=secrets.token_urlsafe(32), principal=p, max_priority=m, max_pinned_tokens=q)
                   for p,m,q in [('alice',255,4096),('bob',100,16),(f'unix:uid:{os.getuid()}',255,4096)]]
        AUTH.write_text(json.dumps(entries))
        AUTH.chmod(0o600)
    cmd = [str(ROOT/'target/release/ominix-ds4f-cuda'), '--model-dir', str(ROOT/'models/qwen3-0.6b'),
           '--auth-config',str(AUTH),'--uds',str(SOCKET),'--chunk','64','--slots','2',
           '--replay-capacity','64','--cache-limit','8192']
    log = open(REPORT/'server.log','ab',buffering=0)
    proc = subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
    PID.write_text(str(proc.pid))
    for _ in range(300):
        if proc.poll() is not None: raise SystemExit(f'Server exited {proc.returncode}; see reports/server.log')
        try:
            with urllib.request.urlopen('http://127.0.0.1:18193/readyz',timeout=1) as r:
                if r.status==200: break
        except Exception: time.sleep(.2)
    else: raise SystemExit('Readiness timeout; inspect log')
    meta = dict(pid=proc.pid, command=cmd, ready=True, unix_socket_mode=oct(SOCKET.stat().st_mode & 0o777),
                measured_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (REPORT/'service-run.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta))
