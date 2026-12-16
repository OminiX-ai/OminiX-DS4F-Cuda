#!/usr/bin/env python3
"""Short-retention and saturation regression on a separately owned real CUDA runtime."""
import asyncio, json, os, pathlib, signal, subprocess, time, urllib.request
from integration import RPC, ROOT, RESULTS, TRACE, check

async def run():
    async with RPC(port=18194) as a:
        async def retention():
            first=await a.submit('Say hi.',idempotency_key='ttl-check',generation={'max_output_tokens':8})
            tid=first['task_id']; end=await a.event(tid); assert end['type']=='task.completed',end
            await asyncio.sleep(.25) # replay TTL=100ms; idempotency TTL=3000ms
            async with RPC(port=18194) as again:
                ack=await again.submit('Say hi.',idempotency_key='ttl-check',generation={'max_output_tokens':8})
                assert ack['task_id']==tid and ack['deduplicated']
                replay=await again.event(tid); assert replay['type']=='task.completed'
            return {'replay_ttl_ms':100,'idem_ttl_ms':3000,'retry_after_ms':250,'terminal_replayed':True}
        await check('EDGE-01-idempotency-outlives-replay-ttl',retention)
        async def saturation_cancel():
            low=await a.submit('Explain operating systems in detail. '*80,generation={'max_output_tokens':128},schedule={'priority':30})
            await a.event(low['task_id'],'task.prefilling')
            high=await a.submit('Explain networking.',generation={'max_output_tokens':128},schedule={'priority':250})
            # slots=1: high remains queued until low releases the occupied slot.
            await a.call('task.cancel',{'task_id':high['task_id']})
            eh=await a.event(high['task_id']); assert eh['type']=='task.cancelled'
            assert not any(e['type']=='task.preempted' for e in a.events[low['task_id']])
            await a.call('task.cancel',{'task_id':low['task_id']}); await a.event(low['task_id'])
            return {'slots':1,'queued_high_cancelled_without_waiting_for_low':True,'no_false_slot_eviction':True}
        await check('EDGE-02-saturated-slot-queued-cancel',saturation_cancel)
        async def pressure():
            values=await asyncio.gather(*[a.raw('task.submit',{'delta':'List integers from 1 onwards.','generation':{'max_output_tokens':256},'cache':{'write':False,'on_complete':'drop'}}) for _ in range(40)])
            ids=[v['result']['task_id'] for v in values if 'result' in v]
            errors=[v['error'] for v in values if 'error' in v]
            assert errors and all(e['code']==-32021 for e in errors),values
            await asyncio.gather(*[a.call('task.cancel',{'task_id':tid}) for tid in ids])
            ends=await asyncio.gather(*[a.event(tid) for tid in ids]); assert all(e['type'] in ['task.cancelled','task.completed'] for e in ends)
            return {'requests':40,'accepted':len(ids),'shed':len(errors),'all_accepted_terminal':True}
        await check('EDGE-03-bounded-queue-load-shed',pressure)
        async def cold_handle():
            ev=await a.run('Remember the code is BLUE.',generation={'max_output_tokens':8},cache={'write':False,'on_complete':'keep'})
            assert ev['type']=='task.completed' and ev['output_ctx_id']
            info=await a.call('ctx.inspect',{'ctx_id':ev['output_ctx_id']}); assert info['cached_tokens']==0 and info['tier']=='cold'
            follow=await a.run('What code did I provide?',ctx_id=ev['output_ctx_id'],cache={'write':False,'on_complete':'drop'})
            assert follow['type']=='task.completed' and follow['usage']['input_tokens_details']['cached_tokens']==0
            await a.call('ctx.drop',{'ctx_id':ev['output_ctx_id']})
            return {'cold_handle':info,'continuation':follow}
        await check('EDGE-04-record-retention-independent-of-kv',cold_handle)
        async def budget():
            root=await a.call('ctx.fork',{'items':[{'role':'user','content':'word '*400}]})
            ev=await a.run('word '*200,generation={'max_output_tokens':8},cache={'write':True,'on_complete':'keep'})
            # A completion over remaining native-cache budget retains a usable cold record.
            assert ev['type']=='task.completed' and ev['output_ctx_id']
            assert ev['cache_retention']['reason']=='cache_budget_exhausted_cold_handle',ev
            too=await a.raw('ctx.fork',{'items':[{'role':'user','content':'word '*300}]})
            assert too['error']['code']==-32021,too
            await a.call('ctx.drop',{'ctx_id':root['ctx_id']}); await a.call('ctx.drop',{'ctx_id':ev['output_ctx_id']})
            return {'over_budget_fork':too,'completed_record_preserved':True}
        await check('EDGE-05-cache-budget-explicit-rejection',budget)
    (ROOT/'reports/edge-cases.json').write_text(json.dumps({'tests':RESULTS,'summary':{'pass':sum(r['status']=='pass' for r in RESULTS),'fail':sum(r['status']=='fail' for r in RESULTS)},'config':{'slots':1,'chunk':32,'cache_limit':512,'replay_ttl_ms':100,'idem_ttl_ms':3000}},indent=2))
    with (ROOT/'reports/edge-trace.ndjson').open('w') as f:
        for row in TRACE: f.write(json.dumps(row)+'\n')
    return 1 if any(r['status']=='fail' for r in RESULTS) else 0

if __name__=='__main__':
    cmd=[str(ROOT/'target/release/ominix-ds4f-cuda'),'--model-dir',str(ROOT/'models/qwen3-0.6b'),'--auth-config',str(ROOT/'configs/auth-dev.json'),'--listen','127.0.0.1:18194','--slots','1','--chunk','32','--replay-ttl-ms','100','--idem-ttl-ms','3000','--cache-limit','512','--starvation-ms','100']
    with (ROOT/'reports/edge-server.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if proc.poll() is not None: raise RuntimeError('edge server exited')
                try:
                    urllib.request.urlopen('http://127.0.0.1:18194/readyz',timeout=.2); break
                except Exception: time.sleep(.1)
            else: raise RuntimeError('edge server not ready')
            code=asyncio.run(run())
        finally:
            proc.send_signal(signal.SIGINT); proc.wait(timeout=30)
    raise SystemExit(code)
