"""Read-only source, private checksum-verified local mirror for repeated starts."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / 'configs/models/1214.json').read_text())


def stage(source, dest):
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    if source.resolve() == dest.resolve():
        raise ValueError('source must be separate from destination')
    lock = (dest / ".stage.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hashes = MANIFEST["files"] | {k: v["sha256_from_hub"] for k, v in MANIFEST["shards"].items()}
    needed = sum(v["bytes"] for k,v in MANIFEST["shards"].items() if not (dest/k).exists())
    if shutil.disk_usage(dest).free < needed + 100 * 1024**3:
        raise RuntimeError("insufficient space for local mirror")

    def copy(item):
        name, expected = item
        src, dst = source / name, dest / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        if dst.exists():
            with dst.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() == expected:
                    return name
        sha = hashlib.sha256()
        with src.open("rb") as inp, tmp.open("wb") as out:
            for chunk in iter(lambda: inp.read(8 << 20), b""):
                sha.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if sha.hexdigest() != expected:
            raise ValueError(f"sha256 mismatch: {name}")
        tmp.replace(dst)
        return name

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(copy, item) for item in hashes.items()]):
            name = fut.result()
            print(name, hashes[name], flush=True)
    shutil.copyfile(source / "LICENSE", dest / "LICENSE")
    (dest / ".verified").write_text(MANIFEST["revision"] + '\n')


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    stage(args.source, args.dest)
