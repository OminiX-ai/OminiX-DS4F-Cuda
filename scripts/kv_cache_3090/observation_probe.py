"""Hold all forward boundaries fixed; vary only the 16 query rows used for ranking."""
import json
import os
import time
from pathlib import Path

import torch
import selection_state_probe as shared

lib=shared.lib
class ObservationCache(lib["ResearchCache"]):
    def __init__(self,mode,budget,end):
        super().__init__(mode,budget)
        self.end=end
        self.query={}

    def update(self,k,v,idx,kw=None):
        if idx in self.state:
            return super().update(k,v,idx,kw)
        pos=kw["cache_position"]
        q=self.query.pop(idx)
        window=slice(self.end-16,self.end)
        cos=kw["cos"][:,window].unsqueeze(1)
        sin=kw["sin"][:,window].unsqueeze(1)
        q=q*cos+lib["rotate_half"](q)*sin
        scores=q.float()@k.repeat_interleave(q.shape[1]//k.shape[1],dim=1).float().transpose(-1,-2)
        scores/=k.shape[-1]**.5
        scores.masked_fill_(pos[None,:]>pos[window,None],float("-inf"))
        importance=scores.softmax(-1).mean((0,1,2))
        recent=32
        keep=torch.cat((importance[:-recent].topk(self.budget-recent).indices,pos[-recent:])).sort().values
        self.state[idx]=tuple(t.index_select(-2,keep) for t in (k,v))
        self.positions[idx]=pos[keep]
        if self.mode=="h2o":
            self.scores[idx]=importance[keep]
        return k,v

@torch.inference_mode()
def run(index,mode,aware):
    hist,q,tail,span,expected=shared.selection_case(index)
    end=len(hist)+len(q) if aware else len(hist)
    cache=ObservationCache(mode,len(hist)//4,end)
    hooks=[]
    for idx,layer in enumerate(lib["model"].model.layers):
        def capture(module,inputs,out,idx=idx):
            cache.query[idx]=out[:,end-16:end].transpose(1,2).clone()
        hooks.append(layer.self_attn.q_norm.register_forward_hook(capture))
    try:
        lib["forward"](lib["tensor"](hist+q),cache,0)
    finally:
        for hook in hooks:hook.remove()
    retained=sum(torch.isin(torch.tensor(span,device="cuda"),p).sum().item() for p in cache.positions.values())/(len(span)*len(cache.positions))
    r=lib["forward"](lib["tensor"](tail),cache,len(hist)+len(q))
    text,eos=shared.answer(r,cache,len(hist)+len(q)+len(tail))
    return dict(case=index,mode=mode,aware=aware,expected=expected,answer=text,eos=eos,passed=text==expected and eos,retention=retained)

out={"pid":os.getpid(),"start":time.time(),"rows":[]}
for index in range(6):
    for mode in ["snap","h2o"]:
        for aware in [False,True]:
            out["rows"].append(run(index,mode,aware))
            lib["release"]()
    Path(lib["a"].output).write_text(json.dumps(out,indent=2))
