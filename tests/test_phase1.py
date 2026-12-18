"""CPU-only regression tests for the CUDA measurement and scheduling logic."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tests/phase1/tools'),str(ROOT/'ops/phase1')]
import bench,planner,supervisor,resources


class PhaseTests(unittest.TestCase):
    def test_data(self):
        load=lambda name:json.loads((bench.DATA/(name+'.json')).read_text())
        self.assertEqual(len(load('encoding')),5)
        agent=load('agent')
        self.assertEqual(len({x['id'] for x in agent}),12)
        self.assertEqual({sum(r['kind']==k for r in agent) for k in {x['kind'] for x in agent}}, {2})
        self.assertEqual([len(x) for x in load('suite127').values()],[87,20,20])
        self.assertEqual(len(set(sum(load('suite127').values(),[]))),127)
        self.assertNotEqual(bench.profile('quick')['seed'],bench.profile('formal')['seed'])
        self.assertEqual(bench.profile('formal')['pairs'],3)

    def test_nearest_rank_legacy_interpolation_and_drain(self):
        self.assertEqual(bench.quantile([400,200,100],.9),400)
        self.assertEqual(bench.quantile([400,200,100],.9,legacy=True),360)
        self.assertIsNone(bench.quantile([], .9))
        ok=dict(start=0,end=3,ok=True,tokens=128,ttft_ms=500,e2e_ms=3000)
        r=bench.summarize([ok,ok|dict(ttft_ms=501),dict(ok=False,start=1,end=4)],4,bench.profile('quick'))
        self.assertEqual((r['ok'],r['failed'],r['tok_s'],r['goodput'],r['tpot_ms']['n']),(2,1,64,.25,0))

    def test_response_field_and_lengths(self):
        values=(json.loads((bench.DATA/'encoding.json').read_text()))
        def api(endpoint,body=None):
            if endpoint=='v1/models':
                return {'data':[{'id':bench.MODEL}]}
            row=next(r for r in values if r['messages']==body['messages'])
            if endpoint=='tokenize':
                return dict(tokens=row['ids'])
            return {'choices':[dict(prompt_token_ids=row['ids'],response_token_ids=[1,2],message={'content':'a'})]}
        with patch.object(bench,'api',side_effect=api):
            self.assertTrue(all(r['tokens']==[1,2] and r['actual'] for r in bench.check()))

    def test_proof(self):
        f=bench.runtime_flags(dict(inner=dict(speculative_algorithm='DSPARK',disable_radix_cache=False,
            cuda_graph_config=dict(prefill=dict(backend='breakable'),decode=dict(backend='full'))),api_key='unrelated'))
        self.assertNotIn('api_key',f)
        data={'before':{},'flags':f,'prefix':[{},dict(cached=256)]}
        ok=dict(spec_verify_calls_total=2,prefill_cuda_graph=1,decode_cuda_graph=3)
        with patch.object(bench,'counters',return_value=ok):
            self.assertTrue(bench.validate(data))
        for k in ok:
            with patch.object(bench,'counters',return_value=ok|{k:0}):
                self.assertFalse(bench.validate(data))

    def test_eight_gpu_ownership(self):
        free=dict(used_MiB=[4]*8,other_compute=[],own_compute=[])
        self.assertTrue(resources.idle(free))
        for changed in [dict(used_MiB=[4]*4),dict(other_compute=[5]),dict(used_MiB=[0]*7+[1024])]:
            self.assertFalse(resources.idle(free|changed))
        owned=free|dict(own_compute=list(range(8)))
        with patch.object(resources,'snapshot',return_value=owned):
            self.assertEqual(resources.verify('unit',dict(tp_size=8,ep_size=8)),owned)
            with self.assertRaises(RuntimeError):
                resources.verify('unit',dict(tp_size=4,ep_size=4))
        for changed in [dict(own_compute=[0,1,2,3]),dict(other_compute=[6])]:
            with patch.object(resources,'snapshot',return_value=owned|changed):
                with self.assertRaises(RuntimeError):
                    resources.verify('unit',dict(tp_size=8,ep_size=8))

    def test_no_disable(self):
        for args in [supervisor.DEFAULT,*planner.PATCHES.values()]:
            self.assertFalse(set(args)&{'--cold','--eager','0'})
            self.assertFalse(any(k.startswith('--disable-') for k in args))

    def test_formal_gate(self):
        def side(t):
            return [dict(length=n,concurrency=c,index=i,start=0,end=t,tokens=100,sha256=str(i),
                         ttft_ms=100,e2e_ms=300) for n,c in bench.profile('formal')['cells'] for i in range(128)]
        pairs=[(side(105),side(100)) for i in range(3)]
        self.assertTrue(planner.evaluate(pairs,.02)['pass_gate'])
        self.assertFalse(planner.evaluate(pairs,.06)['pass_gate'])
        for r in pairs[0][1]:
            r['ttft_ms']=106
        self.assertFalse(planner.evaluate(pairs,.02)['pass_gate'])
        pairs[1][0][0]['sha256']='other'
        with self.assertRaises(ValueError):
            planner.evaluate(pairs,0)

    def test_lease_retry_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            state=dict(start=supervisor.time.time()-supervisor.LIMIT-1,history=[],runs={},epoch=0)
            counter=[]
            def trial(key,*args):
                counter.append(key)
                res=dict(ok=len(counter)>1,id=key)
                supervisor.save(p/'records'/key/'result.json',res)
                return res
            with patch.multiple(supervisor,P=p,DB=p/'state.json',ROOT=p,stop=lambda:None,launch=lambda *a:None,trial=trial), \
                 patch.object(supervisor,'snapshot',side_effect=[dict(used_MiB=v,other_compute=[],own_compute=[]) for v in [[0]*7+[80000],[0]*8,[0]*8]]), \
                 patch.object(supervisor.time,'sleep'), patch.object(supervisor.signal,'alarm') as timer:
                x=supervisor.run(state,'t1')
                y=supervisor.run(json.loads((p/'state.json').read_text()),'t1')
                self.assertTrue(x['ok'])
                self.assertEqual(x,y)
                timer.assert_called_once_with(supervisor.LIMIT)
                self.assertEqual(counter,['p1-t1-1','p1-t1-2'])

    def test_external_job_does_not_exhaust_trial_limit(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            state=dict(history=[],runs={},epoch=0)
            def trial(key,*args):
                path=p/'records'/key
                res=dict(id=key,ok=key!='p1-b0-1')
                supervisor.save(path/'result.json',res)
                if key=='p1-b0-2':
                    r=dict(id=key,ts=123,own_compute=list(range(8)),other_compute=[6])
                    (path/'gpu.jsonl').write_text(json.dumps(r|dict(stage='load'))+'\n')
                return res
            with patch.multiple(supervisor,P=p,DB=p/'plan.json',ROOT=p,stop=lambda:None,
                    launch=lambda *a:None,trial=trial,snapshot=lambda:dict(used_MiB=[2]*8,other_compute=[],own_compute=[])), \
                    patch.object(supervisor.time,'sleep'), patch.object(supervisor.signal,'alarm'):
                self.assertEqual(supervisor.run(state,'b0')['id'],'p1-b0-3')
                self.assertEqual(state['runs']['b0']['attempts'][1]['resource_conflict']['gpus'],[6])
                self.assertEqual(sum(x['event']=='conflict' for x in state['history']),1)

    def test_recalibrate_eligible_only_once(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            state=dict(phase='BLOCKED',current=dict(reason=supervisor.GATE_REASON),runs={})
            for name in ('t1','b0','b1'):
                state['runs'][name]=dict(attempts=[dict(id=name,ok=True)])
                sample=dict(id='plain',prompt_ids=[1],tokens=[2 if name=='b0' else 3])
                supervisor.save(p/name/'result.json',dict(id=name,ok=True,ids_ok=True,agent=dict(ok=True),
                    features_ok=True,checks=[sample]*5))
            self.assertEqual(supervisor.calibration_sources(state,p),['t1','b0','b1'])
            for override in [dict(phase='PAUSED'),dict(current=dict(reason='timeout')),dict(proposals={'x':1}),
                             dict(calibration={'seed':1214}),dict(runs={})]:
                self.assertIsNone(supervisor.calibration_sources(state|override,p))
            state['runs']['b1']['attempts'][-1]['resource_conflict']={'gpus':[0]}
            self.assertIsNone(supervisor.calibration_sources(state,p))
            item={'optimizations':{'flags':{'random_seed':1214,'prefill_shapes':[6,512]}}}
            self.assertTrue(supervisor.verified_seed(item))
            item['optimizations']['flags']['random_seed']=0
            self.assertFalse(supervisor.verified_seed(item))

    def test_seeded_resume_uses_distinct_runs(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            state=dict(history=[],runs={'b1':{'attempts':[{'id':'previous'}]}},epoch=5,calibration={'seed':1214})
            def trial(key,*args):
                res=dict(id=key,ok=True)
                supervisor.save(p/'records'/key/'result.json',res)
                return res
            with patch.multiple(supervisor,P=p,DB=p/'plan.json',ROOT=p,stop=lambda:None,trial=trial,
                    snapshot=lambda:dict(used_MiB=[2]*8,other_compute=[],own_compute=[])), \
                    patch.object(supervisor,'launch') as launch, patch.object(supervisor.signal,'alarm'):
                r=supervisor.run(state,'b1')
                self.assertEqual(r['id'],'p1-b1-seed-6')
                self.assertEqual(supervisor.run(state,'b1'),r)
                self.assertEqual(state['runs']['b1']['attempts'][0]['id'],'previous')
                launch.assert_called_once_with('p1-b1-seed-6','opt',['--seed','1214'])

    def test_reject_inconsistent_reference(self):
        row=dict(id='1',tokens=[1,2],prompt_ids=[1])
        ref=dict(checks=[row]*5)
        self.assertTrue(supervisor.compare(ref,ref))
        self.assertFalse(supervisor.compare(ref,dict(checks=[row|dict(tokens=[])]*5)))


if __name__=='__main__':
    unittest.main()

