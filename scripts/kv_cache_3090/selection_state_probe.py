"""Compare selection before/after the final question, then test version-aware replay."""
import json
import os
import random
import time
from pathlib import Path

import torch
import agent_state_probe as base

lib, tok = base.lib, base.tok
report={"pid":os.getpid(),"start":time.time(),"selection":[],"state":[]}

def save():
    path=Path(lib["a"].output)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(path)

def encode(text):
    return tok.encode(text,add_special_tokens=False)

def answer(r,c,start):
    generated=[]
    for step in range(16):
        t=int(r.logits[0,-1].argmax())
        if t in (tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")):
            return tok.decode(generated).strip(),True
        generated.append(t)
        r=lib["forward"](lib["tensor"]([t]),c,start+step)
    return tok.decode(generated).strip(),False

def selection_case(index):
    project=["Cedar","Larch","Maple"]
    shift=index//2
    values=[str(5107+index*43+j*271) for j in range(3)]
    history=encode("<|im_start|>system\nUse the records. Return only the four digits requested.<|im_end|>\n<|im_start|>user\n")
    filler=encode("Routine audit complete. Documents were examined and filed. ")*37
    spans={}
    for j in range(3):
        k=(shift+j)%3
        history+=filler+encode("\nProject "+project[k]+" account reference is ")
        value=encode(values[k])
        spans[k]=list(range(len(history),len(history)+len(value)))
        history+=value+encode(".\n")
    history+=filler
    target=index%3
    question=encode("\nWhich account reference belongs to Project "+project[target]+"? Return digits only.")
    suffix=encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return history,question,suffix,spans[target],values[target]

@torch.inference_mode()
def selection(index,mode,fraction,aware):
    hist,q,tail,span,expected=selection_case(index)
    ids=hist+q+tail
    split=len(hist)+len(q) if aware else len(hist)
    budget=int(len(hist)*fraction)
    c=lib["fresh"](mode,len(ids)+16,budget)
    start=time.perf_counter()
    lib["forward"](lib["tensor"](ids[:split]),c,0)
    torch.cuda.synchronize()
    first_ms=(time.perf_counter()-start)*1000
    # Count retained evidence rows immediately after first eviction.
    retention=1.0
    if hasattr(c,"positions"):
        n=sum(torch.isin(torch.tensor(span,device="cuda"),pos).sum().item() for pos in c.positions.values())
        retention=n/(len(span)*len(c.positions))
    torch.cuda.synchronize()
    start=time.perf_counter()
    r=lib["forward"](lib["tensor"](ids[split:]),c,split)
    torch.cuda.synchronize()
    rest_ms=(time.perf_counter()-start)*1000
    text,eos=answer(r,c,len(ids))
    return dict(case=index,mode=mode,fraction=fraction,aware=aware,tokens=len(ids),budget=budget,
                evidence_retained=retention,first_ms=first_ms,rest_ms=rest_ms,expected=expected,answer=text,eos=eos,passed=text==expected and eos)

if __name__=="__main__":
    for index in range(6):
        settings=[(m,f,a) for a in (False,True) for m in ["snap","h2o","random","recent"] for f in (.25,.5)]
        settings += [("explicit",1,a) for a in (False,True)]
        random.Random(143+index).shuffle(settings)
        for mode,fraction,aware in settings:
            report["selection"].append(selection(index,mode,fraction,aware))
            lib["release"]()
        save()
        print("selection case",index,flush=True)

def events_for(index):
    variant=index%4
    task,field=[("Layout","page count"),("Survey","source ID"),("Forecast","budget")][index//4]
    def make(rev,value,field_name=field):
        return dict(project=task,field=field_name,revision=rev,value=value)
    initial=str(1100+index*13)
    new=str(4100+index*17)
    first=make(1,initial)
    update=make(3,new)
    stale=make(2,str(2180+index*21))
    deletion=make(4,None)
    later=[[update,stale],[deletion,update],[stale,update,update],[update,make(9,"9999","other field")]][variant]
    expected="NONE" if variant==1 else new
    return task,field,first,later,expected

def render_state(events,by_revision):
    records={}
    for event in events:
        key=(event["project"],event["field"])
        if not by_revision or key not in records or event["revision"]>=records[key]["revision"]:
            records[key]=event
    return json.dumps(list(records.values()),separators=(",",":"))

@torch.inference_mode()
def state_case(index,mode):
    task,field,first,later,expected=events_for(index)
    rule="Use the highest revision for each project and field. A null value means deleted; answer NONE. Otherwise reply only with the numeric value."
    reminder=""
    if "+" in mode:
        snapshot=render_state([first]+later,mode.endswith("+version"))
        reminder="Current records from the tool: "+snapshot+"\n"
    msgs=[{"role":"system","content":rule},{"role":"user","content":"Initial record: "+json.dumps(first)},
          {"role":"assistant","content":"OK"},{"role":"user","content":"Review complete. "*85+"\nEvents received: "+json.dumps(later)+"\nArchive checked. "*210},
          {"role":"assistant","content":"OK"},{"role":"user","content":reminder+f"What is the current {field} for {task}?"}]
    ids=tok.apply_chat_template(msgs,tokenize=True,enable_thinking=False,add_generation_prompt=True)
    c=base.PinnedCache() if mode.startswith("pin") else lib["fresh"](mode.split("+")[0],len(ids)+16,256)
    for start in range(0,len(ids),128):
        r=lib["forward"](lib["tensor"](ids[start:start+128]),c,start)
    text,eos=answer(r,c,len(ids))
    return dict(case=index,variant=index%4,mode=mode,task=task,events=[first]+later,input_tokens=len(ids),
                snapshot=reminder,answer=text,expected=expected,eos=eos,passed=text==expected and eos,final_bytes=lib["bytes_cache"](c))

if __name__=="__main__":
    for index in range(12):
        modes=["dynamic","pin","pin+arrival","pin+version","recent+version"]
        random.Random(245+index).shuffle(modes)
        for mode in modes:
            report["state"].append(state_case(index,mode))
            lib["release"]()
        save()
        print("state case",index,flush=True)
