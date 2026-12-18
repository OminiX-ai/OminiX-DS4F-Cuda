"""Offline checks for the 1214-only diagnostic. No GPU or remote services."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"ops/phase1"))
import diagnose as diag
import greedy_trace as trace
import supervisor
from trial import bench


def example(key, token):
    cases = json.loads((bench.DATA/"encoding.json").read_text())
    checks = [dict(id=c["id"], prompt_ids=c["ids"], tokens=[1,token]) for c in cases]
    proof = dict(flags=dict(tp_size=8,ep_size=8,random_seed=1214,prefill_shapes=[12,17,8192],
                       prefill="breakable",decode="full",disable_radix_cache=False,
                       speculative_algorithm="DSPARK",prefill_max=8192))
    owned = dict(own_compute=list(range(8)),other_compute=[])
    return dict(id=key, model=bench.MODEL, checks=checks, ok=True, ids_ok=True, features_ok=True,
                allocation_start=owned, allocation_end=owned, optimizations=proof,
                agent=dict(ok=True,records=[dict(ok=True)]*12),
                oasp=dict(metrics=[dict(length=8192,concurrency=16,inputs="a",sent=16,ok=16,
                                         peak_inflight=16,tok_s=232)]))


class Diagnosis(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = dict(first_acquired=100,phase="BLOCKED",current=dict(reason=supervisor.GATE_REASON),
                          calibration=dict(seed=1214),runs={})
        for name in diag.NAMES:
            key="p1-"+name+"-1"
            supervisor.save(self.root/key/"result.json",example(key,2 if name=="b0-seed" else 3))
            self.state["runs"][name]={"attempts":[dict(id=key,ok=True)]}

    def test_eligible_once_and_no_budget_extension(self):
        d=diag.prepare(self.state,self.root,120)
        self.assertEqual(d["deadline"],100+supervisor.LIMIT)
        self.assertEqual(d["seeded"]["equal"],0)
        for change in [dict(phase="RUNNING"),dict(diagnosis=d),dict(calibration={}),
                       dict(scores={"anything":1}),dict(first_acquired=0)]:
            with self.assertRaises(ValueError):
                diag.prepare(self.state|change,self.root,supervisor.LIMIT+1)
        row=self.state["runs"]["b0-seed"]["attempts"][0]
        row["resource_conflict"]={"gpus":[4]}
        with self.assertRaises(ValueError):
            diag.prepare(self.state,self.root,120)

    def test_wrong_identity_or_ownership(self):
        item=example("x",3)
        for change in [dict(model="other"),dict(features_ok=False),dict(checks=item["checks"][:4]),
                       dict(allocation_end=dict(own_compute=list(range(8)),other_compute=[5]))]:
            self.assertFalse(diag.valid(item|change))
        item["checks"][1]["prompt_ids"]=[7]
        self.assertFalse(diag.valid(item))

    def test_common_history_and_topk(self):
        a,b=example("a",2),example("b",3)
        with patch.object(bench,"api",return_value=dict(output_ids=[1,2],meta_info=dict(
                prompt_tokens=12,output_top_logprobs=[[[-.2,1,None]],[[-.4,2,None],[-.8,3,None]]]))):
            a["trace"]=trace.capture(a["checks"])
        diff=trace.compare(a,b)["differences"]
        self.assertEqual(diff[0]["position"],2)
        self.assertAlmostEqual(diff[0]["gap_a"],.4)
        self.assertIsNone(diff[1]["gap_a"])
        a["trace"][0]["tokens"]=[8,2]
        self.assertIsNone(trace.compare(a,b)["differences"][0]["gap_a"])
        b["checks"][0]["prompt_ids"]=[9]
        with self.assertRaises(ValueError):
            trace.compare(a,b)

    def test_no_score_on_any_branch(self):
        for test,reason,n in [
            ("aligned","cross_reproduced",7),("unstable","cross_unstable",4),
            ("broken","cross_unavailable",3),("drift","same_stack_divergence",3),
            ("bad-repeat","reproduction_incomplete",3)]:
            s=copy.deepcopy(self.state)
            s["diagnosis"]=diag.prepare(s,self.root,120)
            calls=[]
            def run(state,label,engine,args,smoke):
                calls.append(label)
                if test=="broken" and engine=="cross":
                    return None
                token=3 if engine=="opt" else 2
                if ((test=="drift" and engine=="cross") or
                    (test=="unstable" and label=="diag-repeat") or
                    (test=="bad-repeat" and engine=="base")):
                    token=4
                item=example(label,token)
                if label=="diag-chunk":
                    item["optimizations"]["flags"].update(prefill_max=4096,prefill_shapes=[12,17])
                return item
            with patch.object(supervisor,"DB",self.root/"plan.json"), patch.object(supervisor,"run",run), \
                 patch.object(supervisor,"persist") as persist:
                supervisor.workflow(s)
                self.assertEqual(persist.call_args.args[1],"BLOCKED")
                self.assertEqual(s["diagnosis"]["outcome"],reason)
                self.assertEqual(len(calls),n)
                self.assertNotIn("scores",s)
                self.assertEqual(s["runs"],self.state["runs"])
                if test=="aligned":
                    self.assertTrue(s["diagnosis"]["probes"]["chunk"]["consistent"])


if __name__=="__main__":
    unittest.main()
