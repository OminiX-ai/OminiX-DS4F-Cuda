import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from prefill import extract, measure


class PreFill(unittest.TestCase):
    def test_only_counters(self):
        log=b"Prefill batch, #new-seq: 1, #new-token: 8192, #cached-token: 0, #running-req: 0, #queue-req: 14, #pending-token: 8192, cuda graph: True, private content\n"
        result=extract(log*36)
        self.assertNotIn("private",json.dumps(result))
        self.assertEqual(result["batches"][0],[1,8192,0,0,14,8192,True])
        with self.assertRaises(ValueError):
            extract(log*35)

    def test_arrival_and_warmup(self):
        def request(i):
            return json.dumps(dict(index=i,ok=True,length=8192,concurrency=16,
                                   warmup=i<0,start=i/1000,blocks=[[i/4+1,None]]))
        data="\n".join(map(request,range(-2,16))).encode()
        m=measure(data)
        self.assertEqual(m["interval_ms"],250)
        self.assertEqual(m["launch_span_ms"],15)
        with self.assertRaises(ValueError):
            measure(data+b"\n"+request(0).encode())


if __name__=="__main__":
    unittest.main()
