"""Two fixed mTLS endpoints. No shell commands or arbitrary paths over the network."""
import asyncio
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time

P = Path(__file__).resolve().parents[3] / ".phase1"
TLS_DIR = (P.parents[2] / ".submission-private/tls"
           if str(P.parent) in ("/workspace/submission/larry_cx", "/scratch/submission/larry_cx") else P / "tls")
HOST = os.getenv("OMX_GPU_IP", "10.25.2.2")
SERVICE = 38471
QUEUE = 38472


def tls(server=False):
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH if server else ssl.Purpose.SERVER_AUTH,
                                     cafile=str(TLS_DIR/"peer.pem"))
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(TLS_DIR/"local.pem", TLS_DIR/"local.key")
    return ctx


def save(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('w') as f:
        json.dump(obj, f, ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


async def pipe(r, w):
    while buf := await r.read(65536):
        w.write(buf)
        await w.drain()


async def relay(reader, writer):
    peer = None
    try:
        r, peer = await asyncio.open_connection("127.0.0.1",18193)
        done, pending = await asyncio.wait([asyncio.create_task(pipe(reader,peer)),asyncio.create_task(pipe(r,writer))],
                                           return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*done,*pending,return_exceptions=True)
    except OSError:
        pass
    finally:
        if peer:
            peer.close()
        writer.close()


async def queue(reader, writer):
    try:
        data = json.loads(await asyncio.wait_for(reader.readline(),30))
        task = P/'inbox/current.json'
        current = json.loads(task.read_text()) if task.exists() else {}
        reply = {}
        if data.get('action') == 'pull':
            reply = current
        elif data.get('action') == 'result':
            key = data['id']
            if key == current.get('id') and re.fullmatch(r'[A-Za-z0-9_-]{1,100}',key):
                path = P/'outbox'/f'{key}.json'
                if not path.exists():
                    save(path, data)
                reply = {'stored':key}
        writer.write(json.dumps(reply).encode()+b'\n')
        await writer.drain()
    finally:
        writer.close()


async def serve():
    ctx = tls(True)
    api = await asyncio.start_server(relay,HOST,SERVICE,ssl=ctx)
    jobs = await asyncio.start_server(queue,HOST,QUEUE,ssl=ctx,limit=64<<20)
    print('mTLS ready',time.time(),flush=True)
    async with api,jobs:
        await asyncio.gather(api.serve_forever(),jobs.serve_forever())


def rpc(obj):
    import socket
    with socket.create_connection((HOST,QUEUE),timeout=15) as sock:
        with tls().wrap_socket(sock,server_hostname=HOST) as s:
            s.sendall(json.dumps(obj,allow_nan=False).encode()+b'\n')
            return json.loads(s.makefile('rb').readline())


if __name__ == '__main__':
    if sys.argv[1]=='serve':
        asyncio.run(serve())
    elif sys.argv[1]=='ping':
        print('connected',rpc({'action':'pull'}).get('id','idle'))
