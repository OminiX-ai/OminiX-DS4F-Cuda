import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import bench, diagnostics, matrix

OPS=bench.M/'ops/phase1'
sys.path.insert(0,str(OPS))
import main_trial, rehearse


class MainTests(unittest.TestCase):
    def test_nearest_rank_and_archive(self):
        self.assertEqual(bench.quantile([400,100,200],.9),400)
        self.assertEqual(bench.quantile([400,100,200],.9,True),360)
        rows=[dict(start=0,end=1,ok=True,tokens=10,cached=3,actual_input=30,ttft_ms=30,
                   e2e_ms=1000,tpot_ms=21,blocks=[[.03,1],[.04,2],[.2,10]]),
              dict(start=.5,end=2,ok=False,timeout=True)]
        v=bench.summarize(rows,2,bench.profile('quick'))
        self.assertEqual((v['tok_s'],v['total_tok_s'],v['timeouts'],v['itl_ms']['n']),(5,20,1,1))
        self.assertEqual((v['peak_inflight'],v['cache_token_ratio'],v['sla2_req_s']),(2,.1,.5))
        self.assertTrue(v['e2e_ms']['limited_p99'])
        self.assertNotIn('percentile',bench.summarize(rows,2,bench.profile('quick'),legacy=True))
        del rows[0]['tpot_ms']
        self.assertIsNone(bench.summarize(rows,2,bench.profile('quick'))['sla1_req_s'])

    def test_shape(self):
        cells={r['id']:r for r in matrix.cells()}
        self.assertEqual(len(cells),35)
        self.assertEqual(cells['A-random-128']['count'],384)
        self.assertEqual(matrix.budget(cells['C-32768-16'],65536),532480)
        with self.assertRaises(ValueError):
            matrix.budget(cells['B-32768-4'],32768)
        self.assertTrue({127,128,129,8191,8193,513}<=set(matrix.boundaries(128,8192,[512])))
        t=list(matrix.schedule(cells['D-mix-6']))
        self.assertEqual(t,list(matrix.schedule(cells['D-mix-6'])))
        self.assertGreater(t[-1][2],0)

    def test_dp(self):
        root=bench.P/'upstream/99420f1a'
        if not (root/'python/sglang/launch_server.py').exists():
            root=bench.M/'sglang-opt'
        env={**os.environ,'SGLANG_BASE_ROOT':str(root),'OMX_CONTEXT':'262144'}
        cmd=[sys.executable,'-B',str(bench.M/'scripts/start_ds4f.py'),'--dry-run','--engine','base',
             '--model-path','/unused','--phase1-graphs','--dp-lm-head']
        r=subprocess.run(cmd+['--attention-dp','8'],capture_output=True,text=True,env=env)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn('--context-length 262144',r.stdout)
        self.assertIn('--cuda-graph-max-bs-prefill 1024',r.stdout)
        self.assertIn('--attn-dp-size 8',r.stdout)
        self.assertNotIn('--dp-size ',r.stdout)
        self.assertEqual(r.stdout.split()[-1],'1024')
        for args in ([],['--attention-dp','8','--context','65536'],['--attention-dp','8','--max-prefill-tokens','512']):
            self.assertNotEqual(subprocess.run(cmd+args,capture_output=True,env=env).returncode,0)

    def test_private_fields(self):
        data=main_trial.effective({'api_key':'secret','nested':{'attn_dp_size':8},'internal_states':[{}]*8})
        self.assertEqual(data,{'attn_dp_size':8,'schedulers':8})

    def test_probe_affinity_only(self):
        with patch.object(bench,'api',return_value={}), patch.object(bench,'prompt',return_value=('x','h')), \
             patch.object(bench,'counters',return_value={}), patch.object(bench,'send') as send:
            send.side_effect=lambda t,n,r,**kw: r.update(cached=1,tokens=n,ok=True,blocks=[])
            bench.probe(route=0)
            self.assertEqual([x.kwargs for x in send.call_args_list],[{'route':0}]*2)
            bench.probe()
            self.assertEqual(send.call_args.kwargs,{})

    def test_integration(self):
        rows=[dict(ts=t,own_compute=list(range(8)),**{k:[v]*8 for k,v in [
            ('clocks.current.sm',1400),('utilization.gpu',60),('power.draw',200),('memory.used',45)]})
             for t in (0,5)]
        self.assertEqual(diagnostics.telemetry(rows,1,3,400)['j_per_output'],8)
        self.assertIsNone(diagnostics.telemetry(rows,1,7,400))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.gz'
            with gzip.open(p,'wt') as f:
                json.dump({'traceEvents':[dict(cat='kernel',dur=4,ts=t,name='x') for t in [1,2]]},f)
            self.assertEqual(diagnostics.trace(p)['busy_us'],5)
            with patch.dict(os.environ,MODELS_DIR=d):
                with self.assertRaises(FileNotFoundError):
                    rehearse.locate()

