"""Stable source inventory, no model bytes, environment variables or credentials."""
import hashlib
import json
from pathlib import Path
import sys
from link import P,save

M=Path(__file__).resolve().parents[2]
BASE=M.parent
PATHS=[
 'Cargo.toml','Cargo.lock','src','scripts/start_ds4f.py','scripts/sglang_opt/common.py',
 'sglang-opt/python/sglang/srt/layers/engram.py','configs/models/1214.json',
 'tests/phase1','tests/sglang_gateway.py','tests/test_launch_ds4f.py','tests/test_phase1.py',
 'ops/phase1','CUDA-PLAN.md','docs/metrics.md','AGENTS.md','docs/codex-setup.md',
 '.agents/skills/ds4f-cuda-run'
]


def hashes():
    result={}
    for top in [M/path for path in PATHS]+[BASE/'OminiX-Cuda']:
        if not top.exists():
            raise FileNotFoundError(top)
        for f in sorted(top.rglob('*')) if top.is_dir() else [top]:
            if f.is_symlink() or not f.is_file() or f.suffix in {'.pyc','.pyo'}:
                continue
            parts=f.relative_to(top).parts if top.is_dir() else ()
            if any(part.startswith('.') or part in ('__pycache__','target','dist') for part in parts):
                continue
            result[str(f.relative_to(BASE))]=hashlib.sha256(f.read_bytes()).hexdigest()
    return result


if __name__=='__main__':
    files=hashes()
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    if len(sys.argv)>1 and sys.argv[1]=='--save':
        save(P/'records/evidence/manifest.json',dict(files=files,sha256=digest))
    print(digest,len(files))
