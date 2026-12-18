"""Offline quick-v1 / 8192×16 attribution. Export only numeric scheduler fields."""
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

KEYS = ("p1-b0-seed-7", "p1-b1-seed-8")
FIELDS = ("new-seq", "new-token", "cached-token", "running-req", "queue-req", "pending-token")


def extract(log):
    rows = []
    for line in log.decode(errors="replace").splitlines():
        if "Prefill batch," not in line or "#new-token: 8192," not in line:
            continue
        counters = dict(re.findall(r"#([a-z-]+): (\d+)",line))
        row = [int(counters[k]) for k in FIELDS]
        rows.append(row + ["cuda graph: True" in line])
    if len(rows) != 36:
        raise ValueError("expected 2 warmup + 16 timed requests per route")
    return {"sha256":hashlib.sha256(log).hexdigest(),"batches":rows}


def measure(data):
    rows = [r for r in map(json.loads,data.splitlines())
            if r["length"] == 8192 and r["concurrency"] == 16 and not r["warmup"]]
    if len(rows)!=16 or len({r["index"] for r in rows})!=16 or not all(r["ok"] for r in rows):
        raise ValueError("incomplete timed requests")
    start = min(r["start"] for r in rows)
    times = sorted((r["blocks"][0][0]-start)*1000 for r in rows)
    return dict(sha256=hashlib.sha256(data).hexdigest(),replies_ms=times,
                launch_span_ms=(max(r["start"] for r in rows)-start)*1000,
                interval_ms=statistics.median(b-a for a,b in zip(times,times[1:])))


def summary(raw,root):
    rows=[]
    for key in KEYS:
        batches=raw[key]["batches"]
        for route,offset,folder in [("HTTP",2,root/"g1"/key/"http"),("OASP",20,root/"c0"/(key+"-oasp"))]:
            timed=batches[offset:offset+16]
            if (len(batches)!=36 or [r[3] for r in timed]!=list(range(16))
                    or any(r[:3]!=[1,8192,0] or r[-1] is not True for r in timed)):
                raise ValueError("unexpected prefill schedule")
            metrics=measure((folder/"requests.jsonl").read_bytes())
            rows.append(dict(key=key,route=route,queue=max(x[4] for x in timed),**metrics))
    return dict(fields=list(FIELDS)+["cuda_graph"],logs=raw,rows=rows)


if __name__=="__main__":
    if sys.argv[1:] == ["extract"]:
        logs=Path(__file__).resolve().parents[4]/".phase1/logs"
        print(json.dumps({k:extract((logs/(k+".log")).read_bytes()) for k in KEYS}))
    elif sys.argv[1:] == ["summarize"]:
        print(json.dumps(summary(json.load(sys.stdin),Path(__file__).resolve().parents[3]/"reports/phase1")))
    else:
        raise SystemExit("prefill.py extract | prefill.py summarize  (G1 to exported evidence root)")
