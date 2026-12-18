#!/usr/bin/env python3
"""Actual multi-turn chat transcript, retaining state across generated assistant replies."""
import runpy,sys,json,time,hashlib
from pathlib import Path
import torch
# Shared parser/model initialization, no main experiment executed on import.
g=runpy.run_path(str(Path(__file__).with_name('storage_probe.py')),run_name='cache_library')
tok,model,args=g['tok'],g['model'],g['a'];forward,tensor,fresh,release=g['forward'],g['tensor'],g['fresh'],g['release']
report={'kind':'multiturn_retained_cache','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cache_script_sha256':hashlib.sha256(Path(__file__).with_name('storage_probe.py').read_bytes()).hexdigest(),'rows':[],'limits':['Synthetic 3-turn tool-result proxy, no actual tool execution','Absolute RoPE positions retained, not full StreamingLLM','No summary arm; 3 code cases, small sample','First turn uses tokenizer template; subsequent Qwen chat turns append explicit role/EOS markers to preserve consumed token prefix. Re-rendering full history changed thinking tags in failed preliminary attempt.']}
@torch.inference_mode()
def run(mode,code):
    c=fresh(mode,4096,256);allids=[];answers=[];times=[];peakbytes=0
    messages=[{'role':'system','content':'Remember the project reference number. When asked for it return only its four digits. For other messages reply only OK.'}]
    for turn in range(3):
        content=('Project Cedar reference number is '+code+'. Remember it and reply OK.' if turn==0 else
                 ('Tool log: '+('Routine item completed; no change to project reference numbers. '*100)+' Reply OK.' if turn==1 else 'What is the Project Cedar reference number?'))
        messages.append({'role':'user','content':content})
        if turn==0:
            ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        else:
            suffix_text='<|im_end|>\n<|im_start|>user\n'+content+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            ids=allids+tok.encode(suffix_text,add_special_tokens=False)
        # Qwen chat rendering after generated text must match previous consumed IDs exactly.
        assert ids[:len(allids)]==allids, 'chat template changed consumed prefix'
        suffix=ids[len(allids):];start=len(allids);t=time.perf_counter()
        for offset in range(0,len(suffix),128):
            r=forward(tensor(suffix[offset:offset+128]),c,start+offset)
        allids=ids.copy();generated=[]
        for step in range(24):
            token=int(r.logits[0,-1].argmax());del r
            if token in [tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')]:break
            generated.append(token)
            r=forward(tensor([token]),c,len(allids));allids.append(token)
        else:del r
        answer=tok.decode(generated,skip_special_tokens=True).strip();answers.append(answer)
        messages.append({'role':'assistant','content':tok.decode(generated,skip_special_tokens=False)})
        # EOS was not consumed. The next suffix includes it and the new user message.
        torch.cuda.synchronize();times.append((time.perf_counter()-t)*1000);peakbytes=max(peakbytes,g['bytes_cache'](c))
    out={'mode':mode,'expected':code,'answers':answers,'passed':answers[-1]==code,'input_and_consumed_tokens':len(allids),'turn_ms':times,'final_cache_bytes':g['bytes_cache'](c),'max_retained_cache_bytes':peakbytes}
    del c;release();return out
for code in ['7319','4826','9053']:
    for mode in ['dynamic','recent','sink']:
        r=run(mode,code);report['rows'].append(r);Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(r),flush=True)
