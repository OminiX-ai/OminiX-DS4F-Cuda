"""Freeze the two CUDA source trees without the live checkout's data and secrets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
from freeze import hashes, BASE, M, P, save


def tracked():
    raw=subprocess.check_output(['git','ls-files','-z','--','sglang-opt','tests/sdk-interop'],cwd=M)
    if not raw:
        raise RuntimeError('a git checkout with the engine files is required')
    return [M/name.decode() for name in raw.split(b'\0') if name]


def tree():
    names={BASE/path for path in hashes()}
    names.update(tracked())
    files={}
    for f in sorted(names):
        key=f.relative_to(BASE).as_posix()
        if f.is_symlink():
            f.resolve().relative_to(BASE.resolve())
            payload=b'link\0'+os.fsencode(os.readlink(f))
        else:
            payload=f.read_bytes()
        files[key]=hashlib.sha256(payload).hexdigest()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=M,text=True).strip()
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    return dict(files=files,commit=commit,sha256=digest)


def freeze():
    manifest=tree()
    path=P/'snapshots'
    path.mkdir(exist_ok=True,parents=True,mode=0o700)
    target=path/(manifest['sha256']+'.tar')
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=path) as tmp:
            work=Path(tmp)/'source.tar'
            with tarfile.open(work,'w',dereference=False) as out:
                for key in manifest['files']:
                    out.add(BASE/key,arcname=key,recursive=False)
            if tree()!=manifest:
                raise ValueError('changed during read')
            work.replace(target)
    with tarfile.open(target,'r') as src:
        seen={}
        for member in src:
            if member.issym():
                payload=b'link\0'+os.fsencode(member.linkname)
            elif member.isfile():
                payload=src.extractfile(member).read()
            else:
                raise ValueError(member.name)
            seen[member.name]=hashlib.sha256(payload).hexdigest()
        if seen!=manifest['files']:
            raise ValueError('archive mismatch')
    save(path/(manifest['sha256']+'.json'),manifest)
    proof=dict(tree=manifest['sha256'],commit=manifest['commit'],count=len(seen),
               archive=target.name,verified=True,sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    save(P/'records/evidence/source.json',proof)
    return proof


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--save',action='store_true')
    if arg.parse_args().save:
        print(json.dumps(freeze()))
    else:
        x=tree()
        print(x['sha256'],len(x['files']))

