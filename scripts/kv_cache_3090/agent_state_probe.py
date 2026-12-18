"""Replay identical multi-turn tool transcripts; test eviction and structured state."""
import json
import os
import random
import runpy
import time
from pathlib import Path
import torch

lib = runpy.run_path(str(Path(__file__).with_name("storage_probe.py")), run_name="kv_library")
torch.cuda.set_per_process_memory_fraction(.80)
tok = lib["tok"]
output = Path(lib["a"].output)
late_update = os.environ.get("KV_PROBE_LATE_UPDATE") == "1"
report = {"late_update":late_update, "pid": os.getpid(), "start": time.time(), "rows":[]}

class PinnedCache(lib["ResearchCache"]):
    def __init__(self):
        super().__init__("pinned",256)

    def update(self,k,v,idx,kw=None):
        pos = kw["cache_position"]
        if idx in self.state:
            k=torch.cat((self.state[idx][0],k),-2)
            v=torch.cat((self.state[idx][1],v),-2)
            pos=torch.cat((self.positions[idx],pos))
        if len(pos)>256:
            # Keep initial system/turn and most recent context at a constant budget.
            self.state[idx]=tuple(torch.cat((x[...,:96,:],x[...,-160:,:]),-2) for x in (k,v))
            self.positions[idx]=torch.cat((pos[:96],pos[-160:]))
        else:
            self.state[idx]=(k,v)
            self.positions[idx]=pos
        return k,v

def state_from_events(events):
    state={}
    for raw in events:
        event=json.loads(raw)
        state[(event["project"],event["field"])]=event["value"]
    return state

def fixture(index):
    task,field=[("Slides","page count"),("Research","source ID"),("Finance","budget in EUR")][index//3]
    variant=index%3
    initial=str(317+index*37)
    updated=str(612+index*23)
    def event(project,value):
        return json.dumps({"project":project,"field":field,"value":value}, separators=(",",":"))
    first=event(task,initial)
    second=[event("Other",updated)] if variant!=1 else [event(task,updated)]
    if variant==2:second.append(event(task,updated))
    # Independent expected result based on the fixture type, never passed to state extraction.
    return task,field,[first]+second,initial if variant==0 else updated

@torch.inference_mode()
def evaluate(index, mode):
    task,field,events,expected=fixture(index)
    started=time.perf_counter()
    history=[{"role":"system","content":"Answer from the latest project record. Reply with the numeric value only."},
             {"role":"user","content":"Initial project event: "+events[0]},
             {"role":"assistant","content":"OK"},
             {"role":"user","content":("Audit checkpoint confirmed. "*64 if late_update else "")+"New project events: "+"\n".join(events[1:])+"\nAudit log:\n"+"Document checked. Existing numbers unchanged. "*160},
             {"role":"assistant","content":"OK"}]
    reminder=""
    if mode.endswith("+state"):
        state=state_from_events(events)
        reminder="Current project records: "+json.dumps([{"project":p,"field":f,"value":v} for (p,f),v in state.items()])+"\n"
    history.append({"role":"user","content":reminder+f"What is the current {field} for project {task}? Respond with its numeric value only."})
    ids=tok.apply_chat_template(history,tokenize=True,enable_thinking=False,add_generation_prompt=True)
    cache=PinnedCache() if mode.startswith("pin96") else lib["fresh"](mode.split("+")[0],len(ids)+24,256)
    for start in range(0,len(ids),128):
        r=lib["forward"](lib["tensor"](ids[start:start+128]),cache,start)
    generated=[]
    for i in range(24):
        token=int(r.logits[0,-1].argmax())
        if token in (tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")):break
        generated.append(token)
        r=lib["forward"](lib["tensor"]([token]),cache,len(ids)+i)
    answer=tok.decode(generated,skip_special_tokens=True).strip()
    torch.cuda.synchronize()
    return {"case":index,"task":task,"variant":index%3,"expected":expected,"events":events,
            "mode":mode,"answer":answer,"pass":answer==expected and len(generated)<24,
            "input_tokens":len(ids),"answer_tokens":len(generated),"ms":1000*(time.perf_counter()-started),
            "final_cache_bytes":lib["bytes_cache"](cache)}

if __name__ == "__main__":
    for index in range(9):
        modes=["dynamic","dynamic+state","recent","pin96","recent+state","pin96+state"]
        random.Random(97+index).shuffle(modes)
        for mode in modes:
            report["rows"].append(evaluate(index,mode))
            temp=output.with_suffix(".tmp")
            temp.write_text(json.dumps(report,indent=2))
            temp.replace(output)
            lib["release"]()
        print("completed fixture", index, flush=True)
