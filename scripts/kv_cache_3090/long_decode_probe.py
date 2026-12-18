"""Compare whole-history quantization and immutable quantized chunks during long decode."""
import json
import os
import random
import runpy
import statistics
import time
from pathlib import Path

import torch
from transformers import DynamicCache

lib = runpy.run_path(str(Path(__file__).with_name("storage_probe.py")), run_name="cache_library")
torch.cuda.set_per_process_memory_fraction(.80)
output = Path(lib["a"].output)
report = {"pid": os.getpid(), "start": time.time(), "environment": lib["report"]["gpu"],
          "torch": torch.__version__, "transformers": lib["report"]["transformers"], "runs": [], "qa": [], "checks": {}}

def save():
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(output)

class ChunkCache(DynamicCache):
    """Packed chunks remain immutable. Up to 63 trailing BF16 tokens remain unquantized."""
    force_explicit = True
    def __init__(self, bits):
        super().__init__()
        self.bits = bits
        self.chunks = {}
        self.tail = {}
        self.length = {}

    def get_seq_length(self, layer_idx=0):
        return self.length.get(layer_idx, 0)

    def update(self, k, v, layer_idx, cache_kwargs=None):
        chunks = self.chunks.setdefault(layer_idx, [])
        previous = self.tail.get(layer_idx)
        current = (k, v) if previous is None else tuple(torch.cat((a,b),-2) for a,b in zip(previous,(k,v)))
        if chunks:
            complete = tuple(torch.cat([lib["unpack"](*chunk[index], self.bits) for chunk in chunks] + [current[index]], -2) for index in (0,1))
        else:
            complete = current
        # Coalesce initial prefill into one allocation. Subsequent commits contain 64 tokens.
        cut = current[0].shape[-2] // 64 * 64
        if cut:
            chunks.append(tuple(lib["pack"](x[..., :cut, :], self.bits) for x in current))
            self.tail[layer_idx] = tuple(x[..., cut:, :].clone() for x in current)
        else:
            self.tail[layer_idx] = current
        self.length[layer_idx] = self.get_seq_length(layer_idx) + k.shape[-2]
        return complete

    def nbytes(self):
        tensors = [t for chunks in self.chunks.values() for chunk in chunks for pair in chunk for t in pair]
        tensors.extend(t for pair in self.tail.values() for t in pair)
        return sum(t.numel()*t.element_size() for t in tensors)

def new_cache(mode):
    if mode.startswith("chunk"):
        return ChunkCache(int(mode[5:]))
    return lib["fresh"](mode, 5000, 2048)

@torch.inference_mode()
def check_chunks():
    for bits in [4,8]:
        cache = ChunkCache(bits)
        k,v = (torch.randn(1,8,137,128,device="cuda",dtype=torch.bfloat16) for _ in range(2))
        first = cache.update(k[...,:70,:], v[...,:70,:], 0)
        assert torch.equal(first[0], k[...,:70,:])
        packed = cache.chunks[0][0]
        for end in [127,128,137]:
            start = cache.get_seq_length()
            result = cache.update(k[...,start:end,:], v[...,start:end,:],0)
            for i,x in enumerate([k,v]):
                expected = torch.cat([lib["unpack"](*lib["pack"](x[...,j:j+64,:],bits),bits) for j in range(0,start//64*64,64)] + [x[...,start//64*64:end,:]],-2)
                assert torch.equal(expected,result[i])
            assert cache.get_seq_length()==end and cache.chunks[0][0] is packed
        report["checks"][str(bits)] = "64-token boundaries and both K/V exact against quantized-reference reconstruction"

@torch.inference_mode()
def decode(mode, steps):
    ids = lib["prompt"](4096)
    cache = new_cache(mode)
    x = lib["tensor"](ids)
    fixed = lib["tok"].encode(" Keep checking the source records.",add_special_tokens=False)
    inputs = [lib["tensor"]([v]) for v in fixed]
    torch.cuda.reset_peak_memory_stats()
    lib["forward"](x,cache,0)
    torch.cuda.synchronize()
    timings, sizes = [], {}
    for step in range(steps):
        start = time.perf_counter()
        lib["forward"](inputs[step%len(inputs)],cache,len(ids)+step)
        torch.cuda.synchronize()
        timings.append((time.perf_counter()-start)*1000)
        if step+1 in (128,512):
            sizes[step+1] = cache.nbytes() if isinstance(cache,ChunkCache) else lib["bytes_cache"](cache)
    return {"mode":mode,"input":len(ids),"steps_ms":timings,"bytes":sizes,"peak":torch.cuda.max_memory_allocated()}

@torch.inference_mode()
def query(mode, where, code):
    ids = lib["prompt"](4096,where,code)
    cache = new_cache(mode)
    split = len(ids)-48
    lib["forward"](lib["tensor"](ids[:split]),cache,0)
    r = lib["forward"](lib["tensor"](ids[split:]),cache,split)
    generated = []
    for i in range(24):
        token = int(r.logits[0,-1].argmax())
        if token in (lib["tok"].eos_token_id,lib["tok"].convert_tokens_to_ids("<|im_end|>")):break
        generated.append(token)
        r=lib["forward"](lib["tensor"]([token]),cache,len(ids)+i)
    answer=lib["tok"].decode(generated,skip_special_tokens=True).strip()
    return {"mode":mode,"position":where,"expected":code,"answer":answer,"pass":answer==code and len(generated)<24}

if __name__ == "__main__":
    check_chunks()
    modes=["dynamic","explicit","int8","chunk8","int4","chunk4"]
    for mode in modes:
        decode(mode,3)
        lib["release"]()
    for repeat in range(2):
        order=modes.copy()
        random.Random(909+repeat).shuffle(order)
        for mode in order:
            row=decode(mode,512)
            row["repeat"]=repeat
            report["runs"].append(row)
            save()
            print(mode,repeat,round(statistics.mean(row["steps_ms"]),2),flush=True)
            lib["release"]()
    for mode in modes:
        for where,code in [(0,"7319"),(.5,"4826"),(1,"9053")]:
            report["qa"].append(query(mode,where,code))
            save()
            lib["release"]()
