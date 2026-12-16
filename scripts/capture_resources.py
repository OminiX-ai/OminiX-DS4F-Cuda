#!/usr/bin/env python3
"""Sample only our service PID's GPU allocation while running a test command."""
import json, pathlib, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parents[1]
pid=int((ROOT/'reports/dev-service.pid').read_text()); samples=[]
with (ROOT/'reports/integration.log').open('w') as log:
    proc=subprocess.Popen(sys.argv[1:],cwd=ROOT,stdout=log,stderr=log)
    while True:
        rows=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout.splitlines()
        mine=[int(r.split(',')[1].strip()) for r in rows if r.split(',')[0].strip()==str(pid)]
        samples.append({'monotonic':time.monotonic(),'service_pid':pid,'gpu_memory_mib':mine[0] if mine else None})
        if proc.poll() is not None: break
        time.sleep(.1)
data={'method':'nvidia-smi compute-app PID memory; samples at >=100ms intervals; sampled peak is not an absolute peak','samples':samples,'sampled_peak_mib':max(s['gpu_memory_mib'] or 0 for s in samples),'test_exit_code':proc.returncode}
(ROOT/'reports/gpu-resources.json').write_text(json.dumps(data,indent=2)); print(json.dumps({k:v for k,v in data.items() if k!='samples'}))
raise SystemExit(proc.returncode)
