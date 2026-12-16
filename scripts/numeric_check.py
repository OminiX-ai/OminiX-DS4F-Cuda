#!/usr/bin/env python3
"""Teacher-forced FP32 logits check; independent Transformers CUDA reference."""
import gzip, hashlib, json, os, pathlib, subprocess, time
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/numeric'; OUT.mkdir(parents=True,exist_ok=True)
MODEL=ROOT/'models/qwen3-0.6b'
# Recorded before computing any outputs. No tolerance tuning from measurements.
THRESHOLDS={'relative_l2_max':.02,'max_abs_max':1.0,'greedy_top1_equal':True}
import numpy as np
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
prompts=['What is 2+2?','Translate to Chinese: The database is ready.','Explain the difference between TCP and UDP.','System context. '+ 'Use evidence and keep separate records. '*70]
inputs=[]
for i,p in enumerate(prompts):
    ids=tok.apply_chat_template([{'role':'user','content':p}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    path=OUT/f'input-{i}.json'; path.write_text(json.dumps(ids)); inputs.append((ids,path))
manifest={'model_revision':'c1899de289a04d12100db370d81485cdf75e47ca','thresholds_predeclared':THRESHOLDS,'torch':torch.__version__,'transformers':transformers.__version__,'dtype':'float32','device':torch.cuda.get_device_name(0),'attention_implementation':'eager','samples':len(inputs),'created_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
for i,(ids,path) in enumerate(inputs):
    for chunk in [64,2048]:
        subprocess.run([str(ROOT/'target/release/ominix-ds4f-cuda'),'--model-dir',str(MODEL),'--probe-input',str(path),'--probe-output',str(OUT/f'rust-{i}-{chunk}.json'),'--chunk',str(chunk)],cwd=ROOT,check=True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').to('cuda').eval()
rows=[]
with torch.inference_mode():
    for i,(ids,_) in enumerate(inputs):
        ref=model(torch.tensor([ids],device='cuda')).logits[0,-1].float().cpu().numpy()
        np.savez_compressed(OUT/f'torch-{i}.npz',logits=ref)
        variants=[]
        for chunk in [64,2048]:
            path=OUT/f'rust-{i}-{chunk}.json'; data=json.loads(path.read_text()); actual=np.asarray(data['logits'],dtype=np.float32)
            diff=actual-ref; relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(ref)); max_abs=float(np.abs(diff).max())
            row={'chunk':chunk,'relative_l2':relative_l2,'max_abs':max_abs,'mean_abs':float(np.abs(diff).mean()),'rust_top1':int(actual.argmax()),'reference_top1':int(ref.argmax()),'greedy_equal':int(actual.argmax())==int(ref.argmax())}
            row['status']='pass' if relative_l2<=THRESHOLDS['relative_l2_max'] and max_abs<=THRESHOLDS['max_abs_max'] and row['greedy_equal'] else 'fail'
            variants.append(row)
            with gzip.open(str(path)+'.gz','wb') as f: f.write(path.read_bytes())
            path.unlink()
        rows.append({'sample':i,'input_tokens':len(ids),'input_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'variants':variants})
report={**manifest,'results':rows,'status':'pass' if all(v['status']=='pass' for r in rows for v in r['variants']) else 'fail','boundary':'Teacher-forced last-position logits on 4 fixed prompts; not a model-quality or long-context certificate.'}
(ROOT/'reports/numeric-check.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
