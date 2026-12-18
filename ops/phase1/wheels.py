"""Recover interrupted Linux installs using PyPI's verified wheel digests."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen
try:
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
except ImportError:
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename

tags = {t: i for i, t in enumerate(sys_tags())}
dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)


def get(item):
    name, ver = item.split('==')
    with urlopen(f'https://pypi.org/pypi/{name}/{ver}/json',timeout=25) as resp:
        entries = json.load(resp)['urls']
    candidates = []
    for entry in entries:
        if entry['filename'].endswith('.whl'):
            matches = parse_wheel_filename(entry['filename'])[3].intersection(tags)
            if matches:
                candidates.append((min(tags[t] for t in matches), entry))
    best = min(candidates, key=lambda x:x[0])[1]
    size, url, expected = best['size'], best['url'], best['digests']['sha256']
    out = dest / best['filename']
    if out.exists() and hashlib.file_digest(out.open('rb'),'sha256').hexdigest() == expected:
        return
    tmp = out.with_suffix('.part')
    def fetch(offset):
        end = min(size, offset+block)-1
        target = tmp.with_suffix(f".chunk-{offset}")
        if target.exists() and target.stat().st_size == end-offset+1:
            return target
        for host in ("files.pythonhosted.org","mirrors.aliyun.com/pypi","pypi.tuna.tsinghua.edu.cn"):
            link = url.replace("files.pythonhosted.org",host)
            args = ["curl","-fsSL","--max-time","22","--range",f"{offset}-{end}","-o",str(target),link]
            if subprocess.run(args).returncode == 0 and target.stat().st_size==end-offset+1:
                return target
        raise RuntimeError(f"no valid range {offset}..{end}")
    block = 8*1024*1024
    with cf.ThreadPoolExecutor(3) as executor:
        chunks=list(executor.map(fetch,range(0,size,block)))
    with tmp.open("wb") as f:
        for c in chunks:
            f.write(c.read_bytes())
            c.unlink()
    if hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()!=expected:
        tmp.unlink()
        raise ValueError("SHA256 "+name)
    os.replace(tmp, out)
    print('verified', item, size,flush=True)


tasks = {s.strip() for s in Path(sys.argv[2]).read_text().splitlines() if '==' in s and not s.startswith('#')}
for attempt in range(3):
    with cf.ThreadPoolExecutor(10) as pool:
        jobs = {pool.submit(get,item):item for item in sorted(tasks)}
        for fut in cf.as_completed(jobs):
            if fut.exception() is None:
                tasks.remove(jobs[fut])
            else:
                print('retry',jobs[fut],str(fut.exception())[:200],flush=True)
    if not tasks:
        sys.exit(0)
    time.sleep(3)
sys.exit(f"unavailable wheels: {sorted(tasks)}")
