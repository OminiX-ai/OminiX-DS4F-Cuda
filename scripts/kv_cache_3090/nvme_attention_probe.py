"""Pair actual per-layer Qwen KV read/write and CUDA attention on VRAM vs a direct-I/O file."""
import argparse
import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as hf_version
from transformers.models.qwen3.modeling_qwen3 import rotate_half

p=argparse.ArgumentParser()
p.add_argument("--model",required=True)
p.add_argument("--repeats",type=int,default=21)
a=p.parse_args()
N=4096
PAGE=4096
LAYER=17
clock=time.perf_counter_ns
def ms(start):
    return (clock()-start)/1e6
def sync():
    torch.cuda.synchronize()

@torch.inference_mode()
def extract():
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    pattern=tok.encode("Quarterly project review: check the latest budget, dated filing, source and page count. ",add_special_tokens=False)
    ids=torch.tensor((pattern*(N//len(pattern)+1))[:N],device="cuda")[None]
    capture=[]
    def save_q(module,args,result):
        capture.append(result[:,-1:].transpose(1,2).clone())
    hook=model.model.layers[LAYER].self_attn.q_norm.register_forward_hook(save_q)
    try:
        out=model(input_ids=ids,use_cache=True,logits_to_keep=1)
    finally:
        hook.remove()
    q=capture.pop()
    cos,sin=model.model.rotary_emb(q,torch.tensor([[N-1]],device="cuda"))
    q=q*cos[:,None]+rotate_half(q)*sin[:,None]
    layer=out.past_key_values.layers[LAYER]
    pages=torch.stack((layer.keys[0].transpose(0,1),layer.values[0].transpose(0,1)),dim=1).contiguous()
    assert pages.shape==(N,2,8,128) and pages[0].nbytes==PAGE
    return pages.cpu(),q.contiguous(),hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()

def proc_bytes(key):
    with open("/proc/self/io") as f:
        return int(dict(line.strip().split(": ") for line in f)[key])

def attention(q,x):
    k,v=x.unbind(1)
    return scaled_dot_product_attention(q,k.transpose(0,1)[None],v.transpose(0,1)[None],enable_gqa=True,is_causal=False)

@torch.inference_mode()
def main():
    start=time.time()
    cpu,q,token_sha=extract()
    gc.collect()
    torch.cuda.empty_cache()
    memory=torch.empty(N*PAGE+PAGE,dtype=torch.uint8,pin_memory=True)
    offset=(-memory.data_ptr())%PAGE
    host=memory[offset:offset+N*PAGE]
    assert host.data_ptr()%PAGE==0 and host.is_pinned()
    host_kv=host.view(torch.bfloat16).view_as(cpu)
    buf=memoryview(host.numpy())
    rng=random.Random(804)
    report=dict(pid=os.getpid(),start=start,token_sha256=token_sha,kv_sha256=hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
                model=Path(a.model).name,torch=torch.__version__,transformers=hf_version,q_heads=q.shape[1],
                layer_index=LAYER,tokens=N,page_bytes=PAGE,repeats=a.repeats,write=[],read=[])
    def save():
        temp=Path("result.tmp")
        temp.write_text(json.dumps(report))
        temp.replace("result.json")
    fd=os.open("kv.bin",os.O_RDWR|os.O_CREAT|os.O_EXCL|os.O_DIRECT,0o600)
    try:
        os.posix_fallocate(fd,0,N*PAGE)
        source=cpu.cuda()
        # Staging bandwidth and in-place GPU store, from identical GPU-resident input.
        for n in [16,256,1024,4096]:
            size=n*PAGE
            gpu_dst=torch.empty_like(source[:n])
            for rep in range(-2,a.repeats):
                names=["gpu","nvme"]
                rng.shuffle(names)
                for name in names:
                    sync()
                    begin=clock()
                    if name=="gpu":
                        gpu_dst.copy_(source[:n])
                        sync()
                        row=dict(total_ms=ms(begin))
                        assert torch.equal(gpu_dst,source[:n])
                    else:
                        host_kv[:n].copy_(source[:n],non_blocking=True)
                        sync()
                        d2h=ms(begin)
                        tick=clock()
                        assert os.pwritev(fd,[buf[:size]],0)==size
                        write=ms(tick)
                        tick=clock()
                        os.fdatasync(fd)
                        row=dict(total_ms=ms(begin),d2h_ms=d2h,pwrite_ms=write,sync_ms=ms(tick))
                    if rep>=0:report["write"].append(dict(n=n,rep=rep,path=name,**row))
            del gpu_dst
        del source
        sync()
        save()
        for n,layout in [(16,"contiguous"),(256,"contiguous"),(1024,"contiguous"),(4096,"contiguous"),(256,"scattered"),(1024,"scattered")]:
            restored=torch.empty_like(cpu[:n],device="cuda")
            for rep in range(-3,a.repeats):
                if layout=="contiguous":
                    runs=[(N-n,n)]
                else:
                    blocks=sorted(rng.sample(range(N//16-1),n//16-1)+[N//16-1])
                    runs=[(b*16,16) for b in blocks]
                ids=[i for first,count in runs for i in range(first,first+count)]
                idx=torch.tensor(ids,device="cuda")
                names=["gpu","nvme"]
                rng.shuffle(names)
                outputs={}
                for name in names:
                    # Separate source residency across arms; allocation and baseline materialization excluded.
                    if name=="gpu": resident=cpu.cuda()
                    sync()
                    before=proc_bytes("read_bytes")
                    begin=clock()
                    if name=="gpu":
                        if layout=="contiguous": x=resident[N-n:]
                        else: x=torch.index_select(resident,0,idx)
                        sync()
                        fetch=ms(begin)
                        row=dict(fetch_ms=fetch)
                    else:
                        dest=0
                        for first,count in runs:
                            length=count*PAGE
                            got=os.preadv(fd,[buf[dest:dest+length]],first*PAGE)
                            assert got==length
                            dest+=got
                        read=ms(begin)
                        tick=clock()
                        restored.copy_(host_kv[:n],non_blocking=True)
                        sync()
                        row=dict(read_ms=read,h2d_ms=ms(tick))
                        x=restored
                    tick=clock()
                    y=attention(q,x)
                    sync()
                    attn=ms(tick)
                    total=ms(begin)
                    diskbytes=proc_bytes("read_bytes")-before
                    outputs[name]=y.cpu()
                    if name=="nvme":
                        assert torch.equal(host_kv[:n],cpu[ids])
                        assert diskbytes>=n*PAGE,(diskbytes,n*PAGE)
                    else:
                        assert diskbytes==0
                        del resident
                    del x,y
                    if rep>=0:report["read"].append(dict(n=n,layout=layout,path=name,rep=rep,attn_ms=attn,total_ms=total,
                          io_bytes=diskbytes,offsets=[i for i,_ in runs],**row))
                assert torch.equal(outputs["gpu"],outputs["nvme"])
            save()
            print(n,layout,"complete",flush=True)
    finally:
        os.close(fd)
        os.unlink("kv.bin")
    report["payload_deleted"]=not Path("kv.bin").exists()
    save()
if __name__=="__main__":
    main()
