"""Real OASP client. Tools are a finite sandbox, never a shell."""
from contextlib import ExitStack
import subprocess
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"ops/phase1"))
from link import P, TLS_DIR, HOST, SERVICE, rpc, save, tls

MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
TOOLS = [{"type":"function","function":{"name":"read_code",
          "description":"Read the exact code in a sandbox file. Call once per requested file.",
          "parameters":{"type":"object","properties":{"file":{"type":"string","enum":["alpha","beta"]}},
                        "required":["file"],"additionalProperties":False}}}]


class Client:
    def __init__(self, user=0):
        self.messages = []
        self.user = user
        key = json.loads((TLS_DIR/'auth.json').read_text())[user]['token']
        self.connections=ExitStack()
        self.ws = self.connections.enter_context(connect(f"wss://{HOST}:{SERVICE}/v1/oasp/ws",ssl=tls(),proxy=None,open_timeout=10,
                          additional_headers={"Authorization":"Bearer "+key}))
        self.events = []
        self.timing = []
        self.seq = 0
        self.hello = self.call("oasp/hello",protocol="oasp/1.0-draft",profiles=["oasp.core.v1"])
        if self.hello["models"][0]["id"] != MODEL:
            raise RuntimeError("wrong model")

    def close(self):
        self.connections.close()

    def receive(self):
        frame = json.loads(self.ws.recv(timeout=150))
        if frame.get("method") == "task/event":
            self.events.append(frame["params"])
            self.timing.append((time.perf_counter(),frame["params"]))
        return frame

    def call(self, method, expect=None, **params):
        self.seq += 1
        self.ws.send(json.dumps(dict(jsonrpc="2.0",id=self.seq,method=method,params=params)))
        while True:
            frame=self.receive()
            if frame.get('id') != self.seq:
                continue
            if expect is not None:
                assert frame.get('error',{}).get('code') == expect, frame
                return
            if 'error' in frame:
                raise RuntimeError(str(frame['error'])[:400])
            return frame['result']

    def finish(self, tid):
        end=time.monotonic()+180
        while time.monotonic()<end:
            for event in reversed(self.events):
                if event["task_id"]==tid and event["type"] in ('task.completed','task.failed','task.cancelled'):
                    return event
            self.receive()
        raise TimeoutError(tid)

    def submit(self,delta,ctx=None,tools=False,limit=192,**kwargs):
        gen={"temperature":0,"max_output_tokens":limit}
        if tools:
            gen["tools"]=TOOLS
            gen["tool_choice"]="auto"
        if ctx:
            kwargs['ctx_id']=ctx
        tid=self.call("task.submit",delta=delta,generation=gen,**kwargs)["task_id"]
        event=self.finish(tid)
        if event['type']!='task.completed':
            raise RuntimeError(str(event)[:380])
        return event


def text_of(event):
    return ''.join(part.get('text','') for item in event['output'] for part in item.get('content',[]))


def scenario(directory, row):
    start=time.perf_counter()
    result=dict(id=row['id'],kind=row['kind'],ok=False)
    clients=[]
    def new(user=0):
        c=Client(user)
        clients.append(c)
        return c
    ctx=None
    try:
        a=new()
        result['epoch']=a.hello['engine_epoch_id']
        kind=row['kind']
        code=row['alpha']
        ctx=a.call("ctx.fork",items=[{"role":"system","content":
            "You are a concise testing assistant. When tools are requested always call them before replying. Return only requested code values."}])['ctx_id']
        result['ctx_id']=ctx
        if kind=='branch':
            first=a.submit("Remember "+code+". Reply OK.",ctx)
            other=a.submit("Remember "+row['beta']+". Reply OK.",ctx)
            for ev,expected in [(first,code),(other,row['beta'])]:
                answer=text_of(a.submit("Return the exact code I asked you to remember.",ev['output_ctx_id']))
                assert expected in answer and (row['beta'] if expected==code else code) not in answer, answer
        elif kind=='cancel':
            tid=a.call('task.submit',ctx_id=ctx,delta="Write an extensive 5000 word essay on oceans.",generation={"max_output_tokens":512})['task_id']
            b=new(1)
            b.call('task.attach',task_id=tid,after_seq=0,expect=-32003)
            a.call('task.cancel',task_id=tid)
            assert a.finish(tid)['type']=='task.cancelled'
        else:
            files=['alpha','beta'] if kind=='parallel' else ['alpha']
            folder=directory/row['id']
            folder.mkdir(exist_ok=True,parents=True)
            for f in files:
                (folder/f).write_text(row[f])
            prompt="Call read_code for "+' and '.join(files)+". Use one tool call per file in one parallel batch. Then answer only the exact codes in file order."
            key=directory.name+'-'+row['id']
            e=a.submit(prompt,ctx,True,idempotency_key=key)
            calls=[x for x in e['output'] if x['type']=='function_call']
            assert len(calls)==len(files),str(e['output'])[:300]
            assert len({c['call_id'] for c in calls}) == len(files)
            assert {json.loads(c['arguments'])['file'] for c in calls} == set(files)
            assert {x['call_id'] for x in a.events if x.get("kind")=="tool_call"}=={c['call_id'] for c in calls}
            if kind=='timeout':
                try:
                    subprocess.run([sys.executable,"-c","import time;time.sleep(1)"],timeout=.05,check=True)
                except subprocess.TimeoutExpired:
                    result['injected']='tool timeout 50ms'
                else:
                    raise AssertionError('missing timeout')
                errs=[dict(type='function_call_output',call_id=c['call_id'],output="ERROR: tool timeout. Retry read_code once now.") for c in calls]
                e=a.submit(errs,e['output_ctx_id'],True)
                calls=[x for x in e['output'] if x['type']=='function_call']
                assert len(calls)==1, e['output']
            outputs=[]
            with sqlite3.connect(folder/'tools.sqlite') as db:
                db.execute("CREATE TABLE IF NOT EXISTS receipts(k TEXT PRIMARY KEY, file TEXT, value TEXT)")
                def execute(c):
                    assert c['name']=='read_code'
                    f=json.loads(c['arguments'])['file']
                    assert f in files
                    ident=key+'-'+c['call_id']
                    existing=db.execute("SELECT file,value FROM receipts WHERE k=?",(ident,)).fetchone()
                    if existing:
                        assert existing[0]==f
                        return existing[1]
                    value=(folder/f).read_text()
                    db.execute("INSERT INTO receipts VALUES(?,?,?)",(ident,f,value))
                    db.commit()
                    return value
                for c in reversed(calls):
                    outputs.append(dict(type="function_call_output",call_id=c['call_id'],output=execute(c)))
                if kind=='replay':
                    a.close()
                    a=new()
                    a.call("task.attach",task_id=e['task_id'],after_seq=1)
                    again=a.finish(e['task_id'])
                    assert again['output']==e['output']
                    again=a.submit(prompt,ctx,True,idempotency_key=key)
                    assert again['task_id']==e['task_id']
                    assert execute(calls[0])==code
                assert db.execute('SELECT count(*) FROM receipts').fetchone()[0]==len(files)
            result['receipts']=outputs
            final=a.submit(outputs,e['output_ctx_id'],False)
            answer=text_of(final)
            assert all(row[f] in answer for f in files),answer
            if len(files)>1:
                assert answer.index(code)<answer.index(row['beta'])
            result['answer']=answer
        a.call("ctx.drop",ctx_id=ctx,cascade=True)
        a.call("ctx.inspect",ctx_id=ctx,expect=-32010)
        result['ok']=True
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'[:450]
    finally:
        result['events']=[event for c in clients for event in c.events]
        for c in clients:
            c.close()
        result['seconds']=time.perf_counter()-start
        save(directory/(row['id']+'.json'),result)
    return result


def run(job):
    key=job['id']
    directory=P/'records'/key
    directory.mkdir(exist_ok=True,parents=True)
    rows=json.loads((ROOT/'tests/phase1/data/agent.json').read_text())
    out=[]
    for row in rows:
        file=directory/(row['id']+'.json')
        r=json.loads(file.read_text()) if file.exists() else scenario(directory,row)
        out.append({k:v for k,v in r.items() if k!='events'}|{'trace_sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
        if 'epoch' not in r:break
    return dict(action='result',id=key,ok=len(out)==len(rows) and all(x['ok'] for x in out),records=out)


def worker():
    import re
    prev=''
    while True:
        try:
            job=rpc({'action':'pull'})
            key=job.get('id','')
            if key!=prev and re.fullmatch('[A-Za-z0-9_-]{1,100}',key):
                directory=P/'records'/key
                file=directory/'result.json'
                if file.exists():
                    result=json.loads(file.read_text())
                elif job['kind']=='agent':
                    result=run(job)
                else:
                    try:
                        if job['kind']=='plan':
                            from planner import propose
                            result=propose(job)
                        elif job['kind']=='score':
                            from planner import score
                            result=score(job)
                        else:
                            from bench import client_job
                            result=client_job(job)
                    except Exception as exc:
                        result=dict(id=key,action='result',ok=False,error=str(exc)[:300])
                save(file,result)
                if rpc(result).get('stored')==key:
                    prev=key
                    print(time.time(),key,result.get('ok'),flush=True)
        except Exception as exc:
            print(time.time(),type(exc).__name__,str(exc)[:180],flush=True)
        time.sleep(3)


if __name__ == '__main__':
    worker()
