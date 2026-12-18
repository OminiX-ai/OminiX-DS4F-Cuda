"""Measure cache updates inside decode; measure batch-two quantized KV residency."""
import json
import os
import random
import time
from pathlib import Path

import torch
import long_decode_probe as base

lib = base.lib
report = {"pid": os.getpid(), "start": time.time(), "versions": [torch.__version__,base.lib["report"]["transformers"]],
          "profile": [], "timings": [], "capacity": []}

def save():
    path = Path(lib["a"].output)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report,indent=2))
    temp.replace(path)

def cache(mode, cap):
    if mode.startswith("chunk"):
        return base.ChunkCache(int(mode[5:]))
    return lib["fresh"](mode,cap,cap)

@torch.inference_mode()
def measure(mode, nominal, batch, steps, profile=False):
    ids = [lib["prompt"](nominal, float(i), str(1301+i)) for i in range(batch)]
    tokens = len(ids[0])
    x = torch.tensor(ids,device="cuda")
    c = cache(mode,tokens+steps)
    fixed = lib["tok"].encode(" Reconcile the schedule with the current project record.",add_special_tokens=False)
    inputs = [torch.full((batch,1),v,device="cuda",dtype=torch.long) for v in fixed]
    torch.cuda.synchronize()
    start_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    lib["forward"](x,c,0)
    torch.cuda.synchronize()
    post_prefill = torch.cuda.memory_allocated()
    kv = c.nbytes() if isinstance(c,base.ChunkCache) else lib["bytes_cache"](c)
    if profile:
        original = c.update
        def marked(*args, **kwargs):
            with torch.profiler.record_function("KV.update"):
                return original(*args, **kwargs)
        c.update = marked
        pr=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
        pr.start()
    samples, outputs = [], []
    for i in range(steps):
        torch.cuda.synchronize()
        tick=time.perf_counter()
        r=lib["forward"](inputs[i%len(inputs)],c,tokens+i)
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-tick)*1000)
        if i in [0,7,15,31]:
            outputs.append(r.logits[:,-1].float().log_softmax(-1).cpu())
        del r
    peak = torch.cuda.max_memory_allocated()
    row={"mode":mode,"tokens":tokens,"batch":batch,"ms":samples,"kv_bytes":kv,"prefill_alloc_increment":post_prefill-start_alloc,"peak_alloc":peak}
    if profile:
        pr.stop()
        counts={}
        for e in pr.events():
            parent=e.cpu_parent
            while parent and parent.name!="KV.update":
                parent=parent.cpu_parent
            if parent and e.name in ["aten::cat","aten::index_copy_","aten::copy_"]:
                entry=counts.setdefault(e.name,{"calls":0,"self_cuda_us":0.0})
                entry["calls"]+=1
                entry["self_cuda_us"]+=e.self_device_time_total
        row["ops"]=counts
        row["update_calls"]=sum(e.name=="KV.update" and e.device_type==torch.autograd.DeviceType.CPU for e in pr.events())
        del c.update
    return row,torch.stack(outputs)

if __name__=="__main__":
    for mode in ["dynamic","static"]:
        measure(mode,4096,1,3)
        lib["release"]()
    for rep in range(4):
        for mode in (["dynamic","static"] if rep%2==0 else ["static","dynamic"]):
            r,_=measure(mode,4096,1,32)
            report["timings"].append(r)
            save()
            lib["release"]()
    for mode in ["dynamic","static"]:
        r,_=measure(mode,4096,1,8,True)
        report["profile"].append(r)
        save()
        lib["release"]()
    print("profile complete",flush=True)
    
    for n in [4096,8192]:
        for rep in range(2):
            order=["explicit","chunk8","chunk4"]
            random.Random(47+rep+n).shuffle(order)
            samples={}
            for mode in order:
                r,lp=measure(mode,n,2,32)
                samples[mode]=(r,lp)
                lib["release"]()
            ref=samples["explicit"][1]
            for mode,(r,lp) in samples.items():
                r["kl"]=(ref.exp()*(ref-lp)).sum(-1).tolist()
                r["top1_agreement"]=(ref.argmax(-1)==lp.argmax(-1)).tolist()
                report["capacity"].append(r)
            save()
            print("capacity complete",n,rep,flush=True)
