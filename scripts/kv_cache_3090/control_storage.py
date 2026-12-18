#!/usr/bin/env python3
"""Same-mask exact cache controls and explicit-mask performance baseline."""
import runpy,json,hashlib,random
from pathlib import Path
import torch
g=runpy.run_path(str(Path(__file__).with_name('storage_probe.py')),run_name='cache_library')
a=g['a'];report={'controls':[],'performance':[],'qa':[],'cache_script_sha256':hashlib.sha256(Path(__file__).with_name('storage_probe.py').read_bytes()).hexdigest()}
def save():Path(a.output).write_text(json.dumps(report,indent=2)+'\n')
@torch.inference_mode()
def main():
    for n in [256,512,1024]:
        ids=g['prompt'](n);outs={}
        for m in ['dynamic','explicit','full']:
            outs[m]=g['trial'](ids,m,256,4)['log_probs']
        for m in ['dynamic','explicit']:
            p,q=outs[m],outs['full'];report['controls'].append({'length':n,'reference':m,'max_logprob_diff':float((p-q).abs().max()),'kl':float((p.exp()*(p-q)).sum()),'top1_equal':int(p.argmax())==int(q.argmax())})
        assert torch.equal(outs['explicit'],outs['full']), 'same explicit mask cache mismatch';save()
    for n in [512,1024]:
        ids=g['prompt'](n);g['trial'](ids,'explicit',256,2)
        for rep in range(5):
            r=g['trial'](ids,'explicit',256,32);r.pop('log_probs');r.update(nominal_length=n,repeat=rep);report['performance'].append(r);save()
        for ci,where in enumerate([0,.5,1]):
            code=['7319','4826','9053'][ci];r=g['trial'](g['prompt'](n,where,code),'explicit',256,24,qa=True);r.pop('log_probs');r.update(expected=code,position=where,passed=r['answer']==code and r['eos']);report['qa'].append(r);save()
main()
