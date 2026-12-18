"""Copy only this deployment's allowlisted, completed evidence over mTLS to C0."""
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
import zipfile

from link import HOST, P, save, tls

PORT = 38473
MAX = 64 << 20
SAFE = re.compile(r"(?:plan\.json|evidence/(?:gpu-latest\.json|device\.txt|verified-files\.txt|shared\.lock|arena\.json)|p1-[a-z0-9-]+/(?:result\.json|gpu\.jsonl|http/(?:requests\.jsonl|load\.json|summary\.json)))")
DEST = P/'campaigns'/'arena-gpu1-20261218'/'g1'
SOURCE = P/'records'


def make_archive(root):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in sorted(root.rglob("*")):
            key = p.relative_to(root).as_posix()
            if not SAFE.fullmatch(key) or p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root.resolve()):
                continue
            data = p.read_bytes()
            if key.endswith(".jsonl") and not data.endswith(b"\n"):
                data = data[:data.rfind(b"\n")+1]
            if key.endswith(".json"):
                json.loads(data)
            z.writestr(key, data)
    return buf.getvalue()


def accept_archive(data, dest):
    digests = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(i.file_size for i in z.infolist()) > MAX * 4 or not all(SAFE.fullmatch(k) for k in z.namelist()):
            raise ValueError("invalid evidence archive")
        plan = json.loads(z.read("plan.json"))
        if plan.get("campaign") != dest.parent.name:
            raise ValueError("campaign mismatch")
        for key in sorted(z.namelist(), key=lambda k:k=="plan.json"):
            path = dest/"records"/key
            if not path.resolve().is_relative_to(dest.resolve()) or key in digests:
                raise ValueError("unsafe record")
            content = z.read(key)
            digests[key] = hashlib.sha256(content).hexdigest()
            if not path.exists() or path.read_bytes() != content:
                path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
                tmp = path.with_name("."+path.name+".tmp")
                with tmp.open("wb") as out:
                    out.write(content)
                    out.flush()
                    os.fsync(out.fileno())
                tmp.replace(path)
    save(dest/"receipt.json",dict(at=time.time(),phase=plan['phase'],epoch=plan['epoch'],sha256=digests))
    return plan["phase"]


def serve():
    ctx = tls(True)
    with socket.create_server((HOST, PORT)) as server:
        while True:
            conn,_ = server.accept()
            conn.settimeout(25)
            try:
                with ctx.wrap_socket(conn,server_side=True) as s:
                    data = make_archive(SOURCE)
                    s.sendall(len(data).to_bytes(8,"big")+data)
            except (OSError, ValueError) as exc:
                print(type(exc).__name__, flush=True)
            finally:
                conn.close()


def pull():
    with socket.create_connection((HOST,PORT), timeout=30) as sock:
        with tls().wrap_socket(sock,server_hostname=HOST) as s, s.makefile('rb') as reader:
            n = int.from_bytes(reader.read(8),"big")
            if not 0 < n <= MAX:
                raise ValueError("invalid message length")
            data = reader.read(n)
            if len(data)!=n:
                raise ValueError("truncated message")
    return accept_archive(data,DEST)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["serve"]:
        serve()
    elif sys.argv[1:] in (["watch"], ["pull"]):
        with (P/"run/mirror.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                try:
                    phase = pull()
                    print(time.time(),phase,flush=True)
                    if sys.argv[1]=="pull" or phase in ("DONE","PAUSED","REVIEW","NO_GAIN","BLOCKED"):
                        break
                except (OSError,ValueError,zipfile.BadZipFile,KeyError) as exc:
                    print(time.time(),type(exc).__name__,str(exc)[:120],flush=True)
                    if sys.argv[1]=="pull":
                        raise
                time.sleep(30)
    else:
        raise SystemExit("expected serve, watch or pull")

