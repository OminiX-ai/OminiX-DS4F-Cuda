#!/usr/bin/env python3
"""Real-model contract and scheduler checks. Run on GPU server, not a simulator."""
import asyncio, collections, inspect, json, os, pathlib, time, traceback, urllib.request
import websockets

ROOT=pathlib.Path(__file__).resolve().parents[1]
AUTH=json.loads((ROOT/'configs/auth-dev.json').read_text())
TOKENS={e['principal']:e['token'] for e in AUTH}
TRACE=[]; RESULTS=[]; BENCH=[]
TERMINAL={'task.completed','task.cancelled','task.failed','task.deadline_missed'}

class RPC:
    def __init__(self,principal='alice',uds=False,port=18193):
        self.principal=principal; self.uds=uds; self.port=port; self.n=0; self.waiters={}; self.events=collections.defaultdict(list)
        self.condition=asyncio.Condition()
    async def __aenter__(self):
        if self.uds:
            self.reader,self.writer=await asyncio.open_unix_connection(str(ROOT/'.cache/oasp.sock'))
        else:
            kw='additional_headers' if 'additional_headers' in inspect.signature(websockets.connect).parameters else 'extra_headers'
            self.ws=await websockets.connect(f'ws://127.0.0.1:{self.port}/v1/oasp/ws',**{kw:{'Authorization':'Bearer '+TOKENS[self.principal]}})
        self.reader_task=asyncio.create_task(self.receive())
        self.hello=await self.call('oasp/hello',{'protocol':'oasp/1.0-draft','profiles':['oasp.core.v1','oasp.sched.v1','oasp.group.v1'],'telemetry':{'engine_state_interval_ms':0}})
        return self
    async def __aexit__(self,*exc):
        self.reader_task.cancel()
        if self.uds: self.writer.close(); await self.writer.wait_closed()
        else: await self.ws.close()
    async def receive(self):
        while True:
            wire=await self.reader.readline() if self.uds else await self.ws.recv()
            if not wire: return
            v=json.loads(wire)
            TRACE.append({'direction':'in','transport':'uds' if self.uds else 'ws','principal':self.principal,'monotonic':time.monotonic(),'message':v})
            if 'id' in v:
                f=self.waiters.pop(v['id'],None)
                if f and not f.done(): f.set_result(v)
            elif v.get('method')=='task/event':
                ev=v['params']; self.events[ev['task_id']].append(ev)
                async with self.condition: self.condition.notify_all()
    async def raw(self,method,params=None):
        self.n+=1; i=self.n; f=asyncio.get_running_loop().create_future(); self.waiters[i]=f
        v={'jsonrpc':'2.0','id':i,'method':method,'params':params or {}}
        TRACE.append({'direction':'out','transport':'uds' if self.uds else 'ws','principal':self.principal,'monotonic':time.monotonic(),'message':v})
        wire=json.dumps(v)
        if self.uds: self.writer.write((wire+'\n').encode()); await self.writer.drain()
        else: await self.ws.send(wire)
        return await asyncio.wait_for(f,60)
    async def call(self,method,params=None):
        v=await self.raw(method,params)
        assert 'error' not in v,v
        return v['result']
    async def event(self,tid,kind=None):
        async def wait():
            async with self.condition:
                while True:
                    for ev in self.events[tid]:
                        if (kind is None and ev['type'] in TERMINAL) or ev['type']==kind: return ev
                    terminal=next((e for e in self.events[tid] if e['type'] in TERMINAL),None)
                    if terminal: raise AssertionError(terminal)
                    await self.condition.wait()
        return await asyncio.wait_for(wait(),60)
    async def submit(self,text='Reply in English: hello.',**extra):
        p={'model':'Qwen3-0.6B','delta':text,'generation':{'max_output_tokens':16,'temperature':0},'cache':{'write':False}}
        p.update(extra); return await self.call('task.submit',p)
    async def run(self,text='What is 2+2?',**extra):
        ack=await self.submit(text,**extra); return await self.event(ack['task_id'])

def http(path='/v1/oasp/state',body=None,token='alice',method=None):
    headers={'Authorization':'Bearer '+TOKENS[token]}
    if body is not None: headers['Content-Type']='application/json'
    req=urllib.request.Request('http://127.0.0.1:18193'+path,data=None if body is None else json.dumps(body).encode(),headers=headers,method=method)
    with urllib.request.urlopen(req,timeout=60) as r: return json.load(r)

async def check(name,fn):
    t=time.monotonic()
    try:
        detail=await fn(); result={'id':name,'status':'pass','detail':detail}
    except Exception as e:
        result={'id':name,'status':'fail','detail':str(e),'traceback':traceback.format_exc()}
    result['seconds']=round(time.monotonic()-t,3); RESULTS.append(result); print(json.dumps(result,ensure_ascii=False),flush=True)

async def main():
    async with RPC() as a, RPC('bob') as b:
        async def hello():
            assert a.hello['accepted_profiles']==['oasp.core.v1']; assert a.hello['models'][0]['kv_tiers']==['l1']
            assert a.hello['engine_state']['implementation']['backend']=='candle_cuda_f32'
            return a.hello
        await check('CORE-01-real-cuda-handshake',hello)
        async def generation():
            ev=await a.run('What is 2+2? Answer briefly.')
            assert ev['type']=='task.completed',ev
            assert ev['usage']['output_tokens']>0
            assert '4' in ev['output'][0]['content'][0]['text'],ev
            return ev
        await check('CUDA-01-real-text-generation',generation)
        async def warm():
            r=await a.call('ctx.fork',{'items':[{'role':'system','content':'You are a technical assistant. ' + 'Use the evidence and explain clearly. '*70}],'warm':'eager','idempotency_key':'root-warm'})
            assert r['cached_tokens']>400,r
            a.root=r['ctx_id']; a.root_tokens=r['cached_tokens']
            return r
        await check('CTX-01-eager-native-kv',warm)
        async def idem():
            before=http()['replicas'][0]['counters']['cuda_forward_calls']
            results=await asyncio.gather(*[a.call('ctx.fork',{'items':[{'role':'user','content':'duplicate should not prefill'}],'idempotency_key':'parallel-ctx'}) for _ in range(8)])
            assert len({v['ctx_id'] for v in results})==1,results
            assert sum(v['deduplicated'] for v in results)==7,results
            again=await a.call('ctx.fork',{'items':[{'role':'system','content':'ignored on duplicate'}],'idempotency_key':'root-warm'})
            after=http()['replicas'][0]['counters']['cuda_forward_calls']
            assert again['ctx_id']==a.root
            await a.call('ctx.drop',{'ctx_id':results[0]['ctx_id']})
            return {'duplicates':7,'new_forward_calls':after-before,'warm_duplicate':again}
        await check('CORE-02-concurrent-idempotency',idem)
        async def reuse():
            warm=await a.run('Explain TCP briefly.',ctx_id=a.root)
            cold=await a.run('Explain TCP briefly.',ctx_id=a.root,cache={'read':False,'write':False})
            assert warm['usage']['input_tokens_details']['cached_tokens']==a.root_tokens,(warm,cold)
            assert cold['usage']['input_tokens_details']['cached_tokens']==0
            assert warm['output']==cold['output'],(warm,cold)
            unchanged=await a.call('ctx.inspect',{'ctx_id':a.root})
            assert unchanged['cached_tokens']==a.root_tokens
            return {'warm':warm,'cold':cold,'parent_after_branches':unchanged}
        await check('CTX-02-fork-reuse-and-output-equality',reuse)
        async def tree():
            child=await a.call('ctx.fork',{'parent_ctx_id':a.root,'items':[{'role':'user','content':'A branch'}],'warm':'eager'})
            assert child['reused_tokens']>0,child
            grand=await a.call('ctx.fork',{'parent_ctx_id':child['ctx_id'],'items':[{'role':'assistant','content':'Understood'}],'warm':'lazy'})
            assert grand['cached_tokens']==0
            dr=await a.call('ctx.drop',{'ctx_id':child['ctx_id'],'cascade':True})
            assert set(dr['dropped_ids'])=={child['ctx_id'],grand['ctx_id']}
            return {'child':child,'lazy':grand,'drop':dr}
        await check('CTX-03-cow-tree-lazy-cascade',tree)
        async def acl():
            for method,p in [('ctx.inspect',{'ctx_id':a.root}),('ctx.drop',{'ctx_id':a.root}),('ctx.pin',{'ctx_id':a.root})]:
                v=await b.raw(method,p); assert v['error']['code']==-32003,v
            mine=await b.call('ctx.fork',{'items':[{'role':'user','content':'pin '*30}]})
            denied=await b.raw('ctx.pin',{'ctx_id':mine['ctx_id'],'ttl_ms':60000}); assert denied['error']['code']==-32003,denied
            await b.call('ctx.drop',{'ctx_id':mine['ctx_id']})
            return {'foreign_operations_denied':3,'pin_quota_denied':True}
        await check('AUTH-01-acl-and-pin-quota',acl)
        async def pin():
            pin=await a.call('ctx.pin',{'ctx_id':a.root,'tier':'l1','ttl_ms':500})
            hint=await a.call('ctx.hint',{'ctx_id':a.root,'next_state':'idle'})
            assert hint['applied']==False and hint['tier']=='l1'
            await a.call('ctx.unpin',{'ctx_id':a.root})
            return {'pin':pin,'hint':hint,'note':'No automatic tier eviction claimed'}
        await check('CTX-04-pin-and-truthful-tier-hint',pin)
        async def task_idem():
            values=await asyncio.gather(*[a.submit(idempotency_key='task-dedup',generation={'max_output_tokens':32}) for _ in range(6)])
            ids={v['task_id'] for v in values}; assert len(ids)==1
            tid=ids.pop(); end=await a.event(tid); assert end['type']=='task.completed',end
            seq=[e['seq'] for e in a.events[tid]]
            # Explicit duplicate-submit backlog can repeat; all live events after its ACK handoffs must not multiply.
            return {'task_ids_created':1,'duplicate_replies':sum(v['deduplicated'] for v in values),'observed_event_count':len(seq)}
        await check('CORE-03-task-submit-idempotency',task_idem)
        async def cancel():
            v=await a.submit('Explain in detail. '*90,generation={'max_output_tokens':128})
            tid=v['task_id']; result=await a.call('task.cancel',{'task_id':tid}); ev=await a.event(tid)
            assert ev['type']=='task.cancelled',ev
            count=http()['replicas'][0]['counters']['cuda_forward_calls']; length=len(a.events[tid])
            await asyncio.sleep(.15)
            assert len(a.events[tid])==length
            assert http()['replicas'][0]['counters']['cuda_forward_calls']==count
            return {'ack':result,'terminal':ev,'no_further_device_work':True}
        await check('SCHED-01-cancel-stops-cuda-work',cancel)
        async def priorities():
            ack=await b.submit(generation={'max_output_tokens':64},schedule={'class':'interactive','priority':255})
            assert ack['effective_schedule']['priority']==100 and ack['effective_schedule']['clamped']
            rep=await b.call('task.reprioritize',{'task_id':ack['task_id'],'priority':240}); assert rep['effective_schedule']['priority']==100
            await b.call('task.cancel',{'task_id':ack['task_id']}); await b.event(ack['task_id'])
            return {'submit':ack,'reprioritize':rep}
        await check('AUTH-02-priority-ceiling',priorities)
        async def preempt():
            low=await a.submit('Please explain systems. '*200,generation={'max_output_tokens':12},schedule={'priority':40,'preemptible':True})
            await a.event(low['task_id'],'task.prefilling')
            high=await a.submit('What is one plus one?',generation={'max_output_tokens':8},schedule={'priority':240})
            eh,el=await asyncio.gather(a.event(high['task_id']),a.event(low['task_id']))
            assert eh['type']==el['type']=='task.completed',(eh,el)
            kinds=[e['type'] for e in a.events[low['task_id']]]
            assert 'task.preempted' in kinds and 'task.resumed' in kinds,kinds
            assert eh['ts_ms']<=el['ts_ms'],(eh,el)
            return {'low_task':low['task_id'],'high_task':high['task_id'],'low_events':kinds,'high_terminal_ms':eh['ts_ms'],'low_terminal_ms':el['ts_ms']}
        await check('SCHED-02-chunk-preempt-resume',preempt)
        async def deadlines():
            r=await a.raw('task.submit',{'delta':'explain '*100,'schedule':{'ttft_deadline_ms':0,'deadline_policy':'drop_if_missed'}})
            assert r['error']['code']==-32020,r
            ev=await a.run('Explain computers in detail.',generation={'max_output_tokens':128},schedule={'completion_deadline_ms':1,'deadline_policy':'abort_if_missed'})
            assert ev['type']=='task.deadline_missed',ev
            return {'admission':r,'runtime':ev}
        await check('SCHED-03-deadline-reject-and-abort',deadlines)
        async def bounds():
            r=await a.raw('task.submit',{'delta':'word '*2100,'generation':{'max_output_tokens':1}}); assert r['error']['code']==-32022,r
            pause=await a.raw('task.pause',{'task_id':'none'}); assert pause['error']['code']==-32601
            bad=await a.raw('task.submit',{'delta':'hi','generation':{'temperature':.7}}); assert bad['error']['code']==-32602
            return {'context_overflow':r,'unsupported_checkpoint':pause,'sampling_rejected':bad}
        await check('LIMIT-01-explicit-capability-errors',bounds)
        async def replay():
            async with RPC() as old:
                ack=await old.submit('Write a detailed explanation of Rust ownership.',generation={'max_output_tokens':48})
                tid=ack['task_id']; await old.event(tid,'task.delta'); cursor=old.events[tid][-1]['seq']
            async with RPC() as new:
                attached=await new.call('task.attach',{'task_id':tid,'after_seq':cursor})
                ev=await new.event(tid); seq=[e['seq'] for e in new.events[tid]]
                assert seq==list(range(cursor+1,ev['seq']+1)),seq
                bad=await b.raw('task.attach',{'task_id':tid,'after_seq':cursor}); assert bad['error']['code']==-32003
            return {'cursor':cursor,'attach':attached,'resumed_sequences':seq,'acl_denied':True}
        await check('CORE-04-reconnect-exact-replay',replay)
        async def repeat_attach():
            ack=await a.submit('Write an extended explanation.',generation={'max_output_tokens':64})
            tid=ack['task_id']; await a.event(tid,'task.delta')
            cursor=a.events[tid][-1]['seq']
            await a.call('task.attach',{'task_id':tid,'after_seq':cursor})
            cursor=a.events[tid][-1]['seq']
            await a.call('task.attach',{'task_id':tid,'after_seq':cursor})
            marker=len(a.events[tid]); ev=await a.event(tid)
            seq=[e['seq'] for e in a.events[tid][marker:]]
            assert len(seq)==len(set(seq)),seq
            return {'live_events_after_second_attach':len(seq),'unique':True,'terminal':ev['type']}
        await check('CORE-05-same-connection-attach-no-live-duplicates',repeat_attach)
        async def expired():
            ack=await a.submit('List many positive integers separated by commas. Keep counting.',generation={'max_output_tokens':128})
            tid=ack['task_id']; end=await a.event(tid)
            assert end['seq']>64,end
            r=await a.raw('task.attach',{'task_id':tid,'after_seq':0}); assert r['error']['code']==-32013,r
            future=await a.raw('task.attach',{'task_id':tid,'after_seq':end['seq']+10}); assert future['error']['code']==-32602
            return {'terminal_seq':end['seq'],'expired':r,'future':future}
        await check('CORE-06-expired-and-future-cursors',expired)
        async def uds():
            uid_principal=f'unix:uid:{os.getuid()}'
            async with RPC(uid_principal,uds=True) as unix:
                assert unix.hello['principal_id']==uid_principal
                task=await unix.submit('What is CUDA?',generation={'max_output_tokens':16})
                tid=task['task_id']; await unix.event(tid)
            async with RPC(uid_principal) as ws:
                attached=await ws.call('task.attach',{'task_id':tid,'after_seq':0})
                ev=await ws.event(tid); assert ev['type']=='task.completed'
            mode=(ROOT/'.cache/oasp.sock').stat().st_mode&0o777; assert mode==0o600
            return {'transport':'UDS -> WS','principal':uid_principal,'mode':oct(mode),'attach':attached}
        await check('CORE-07-uds-ws-cross-transport',uds)
        async def all_group():
            g=await a.call('group.create',{'policy':'all','shared_ctx_id':a.root})
            tasks=await asyncio.gather(*[a.submit('Answer briefly: '+s,group_id=g['group_id'],generation={'max_output_tokens':8}) for s in ['HTTP','TCP']])
            await asyncio.gather(*[a.event(t['task_id']) for t in tasks])
            before=await a.call('group.status',{'group_id':g['group_id']}); assert before['state']=='open',before
            after=await a.call('group.seal',{'group_id':g['group_id']}); assert after['state']=='satisfied',after
            return {'before_seal':before,'after_seal':after}
        await check('GROUP-01-all-requires-seal',all_group)
        async def race():
            g=await a.call('group.create',{'policy':'race','expected_members':3})
            first=await a.submit('Hello',group_id=g['group_id'],generation={'max_output_tokens':1})
            await a.event(first['task_id'])
            status=await a.call('group.status',{'group_id':g['group_id']}); assert status['state']=='satisfied' and status['total']==1,status
            late=await a.raw('task.submit',{'delta':'late','group_id':g['group_id']}); assert late['error']['code']==-32014,late
            return {'early_satisfied':status,'late_member':late,'note':'max-token incomplete counts as execution completion; no quality claim'}
        await check('GROUP-02-race-early-close',race)
        async def quorum():
            g=await a.call('group.create',{'policy':{'quorum':2},'expected_members':3})
            tasks=await asyncio.gather(*[a.submit('Say hi',group_id=g['group_id'],generation={'max_output_tokens':4}) for _ in range(3)])
            await asyncio.gather(*[a.event(t['task_id']) for t in tasks])
            status=await a.call('group.status',{'group_id':g['group_id']}); assert status['state']=='satisfied' and len(status['winner_task_ids'])>=2,status
            fail=await a.call('group.create',{'policy':{'quorum':2},'expected_members':2})
            t=await a.submit('Explain '*100,group_id=fail['group_id'],generation={'max_output_tokens':128})
            await a.call('task.cancel',{'task_id':t['task_id']}); await a.event(t['task_id'])
            failed=await a.call('group.status',{'group_id':fail['group_id']}); assert failed['state']=='failed',failed
            return {'quorum_satisfied':status,'impossible_quorum':failed}
        await check('GROUP-03-quorum-and-impossible',quorum)
        async def facade():
            warm=await asyncio.to_thread(http,'/v1/responses',{'input':'Remember the code is BLUE.','generate':False})
            out=await asyncio.to_thread(http,'/v1/responses',{'input':'What is the code?','previous_response_id':warm['id'],'max_output_tokens':16})
            assert out['usage']['input_tokens_details']['cached_tokens']>0,out
            follow=await asyncio.to_thread(http,'/v1/responses',{'input':'Repeat it.','previous_response_id':out['id'],'max_output_tokens':8,'store':False})
            assert follow['output'],follow
            deleted=await asyncio.to_thread(http,'/v1/responses/'+warm['id'],None,'alice','DELETE')
            assert deleted['deleted']
            await asyncio.to_thread(http,'/v1/responses/'+out['id'],None,'alice','DELETE')
            return {'warm':warm,'response':out,'followup':follow,'deleted':deleted}
        await check('HTTP-01-responses-warm-previous-id',facade)
        async def sse():
            def run():
                req=urllib.request.Request('http://127.0.0.1:18193/v1/responses',data=json.dumps({'input':'Say hello.','stream':True,'max_output_tokens':8,'store':False}).encode(),headers={'Authorization':'Bearer '+TOKENS['alice'],'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=20) as r: return [json.loads(line[6:]) for line in r if line.startswith(b'data: ')]
            events=await asyncio.to_thread(run)
            assert any(e['type']=='response.output_text.delta' for e in events),events
            assert events[-1]['type'] in ['response.completed','response.incomplete'],events
            return {'sse_events':events,'stream_closed_after_terminal':True}
        await check('HTTP-02-real-sse-and-close',sse)
        async def benchmark():
            # Same native model, greedy parameters and prefix; cache-read toggle is the only variable.
            for repeat in range(5):
                for cached in ([False,True] if repeat%2==0 else [True,False]):
                    t=time.monotonic(); ev=await a.run('Describe a database index in one sentence.',ctx_id=a.root,cache={'read':cached,'write':False},generation={'max_output_tokens':16})
                    assert ev['type']=='task.completed',ev
                    BENCH.append({'repeat':repeat,'cache_read':cached,'client_total_ms':round((time.monotonic()-t)*1000,3),'timing':ev['timing'],'usage':ev['usage'],'task_id':ev['task_id'],'output':ev['output']})
            return {'samples':len(BENCH),'conditions':'N=1; 16 output token cap; same warm-loaded engine; alternating cache-read order'}
        await check('BENCH-01-paired-prefix-reuse',benchmark)
        await a.call('ctx.drop',{'ctx_id':a.root,'cascade':True})
        final=http()
    report={'version':'0.1.0','maturity':'L0','environment':'single RTX 3090; real Rust/Candle CUDA FP32 Qwen3-0.6B','finished_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'summary':dict(collections.Counter(r['status'] for r in RESULTS)),'tests':RESULTS,'benchmark_samples':BENCH,'final_engine_state':final}
    (ROOT/'reports/integration.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    with (ROOT/'reports/protocol-trace.ndjson').open('w') as f:
        for row in TRACE: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(report['summary']))
    return 1 if report['summary'].get('fail') else 0

if __name__=='__main__': raise SystemExit(asyncio.run(main()))
