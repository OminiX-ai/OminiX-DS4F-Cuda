"""Measure demand fetch versus early SSD fetch during a real Qwen decode-layer replay."""
import gc
import hashlib
import json
import os
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import rotate_half

from nvme_attention_probe import N, PAGE, LAYER, a, attention, proc_bytes

WINDOWS = (0, 1, 2, 4)
# (number of tokens, number of tokens in each read call)
READS = ((256, 256), (1024, 1024), (4096, 4096), (64, 1))


def elapsed(start, end):
    return (end - start) / 1e6


@torch.inference_mode()
def load_replay(target_layer=LAYER, max_window=max(WINDOWS), history_tokens=N):
    model = AutoModelForCausalLM.from_pretrained(
        a.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    pattern = tokenizer.encode(
        "Quarterly project review: check the latest budget, dated filing, source and page count. ",
        add_special_tokens=False,
    )
    tokens = torch.tensor((pattern * (history_tokens // len(pattern) + 1))[:history_tokens], device="cuda")[None]
    indices = range(target_layer - max_window, target_layer + 1)
    layers = {i: model.model.layers[i] for i in indices}
    inputs = {}

    def hook(i):
        def capture(module, args):
            inputs[i] = args[0][:, -1:].clone()
        return capture

    hooks = [layers[i].register_forward_pre_hook(hook(i)) for i in indices]
    try:
        output = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
    finally:
        for handle in hooks:
            handle.remove()
    caches = {}
    for i in indices:
        layer_cache = output.past_key_values.layers[i]
        caches[i] = torch.stack(
            (layer_cache.keys[0].transpose(0, 1), layer_cache.values[0].transpose(0, 1)), dim=1
        ).contiguous()
    cos, sin = model.model.rotary_emb(inputs[target_layer], torch.tensor([[history_tokens - 1]], device="cuda"))
    return layers, inputs, caches, (cos[:, None], sin[:, None])


def query(layer, hidden, rotation):
    module = layer.self_attn
    x = layer.input_layernorm(hidden)
    projected = module.q_proj(x).view(1, 1, -1, module.head_dim)
    q = module.q_norm(projected).transpose(1, 2)
    cos, sin = rotation
    return q * cos + rotate_half(q) * sin


def run_window(count, layers, inputs, caches, rotation):
    return replay_span(LAYER - count, LAYER, inputs[LAYER - count], layers, caches, rotation)


def replay_span(start, stop, hidden, layers, caches, rotation):
    for i in range(start, stop):
        layer = layers[i]
        q = query(layer, hidden, rotation)
        out = attention(q, caches[i]).transpose(1, 2).flatten(2)
        hidden = hidden + layer.self_attn.o_proj(out)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden


@torch.inference_mode()
def main():
    layers, inputs, caches, rotation = load_replay()
    source = caches.pop(LAYER).cpu()
    digest = hashlib.sha256(source.view(torch.uint8).numpy().tobytes()).hexdigest()
    gc.collect()
    torch.cuda.empty_cache()
    storage = torch.empty(N * PAGE + PAGE, dtype=torch.uint8, pin_memory=True)
    offset = -storage.data_ptr() % PAGE
    host = storage[offset:offset + N * PAGE]
    assert host.is_pinned() and host.data_ptr() % PAGE == 0
    host_kv = host.view(torch.bfloat16).reshape_as(source)
    host_kv.copy_(source)
    view = memoryview(host.numpy())
    device_kv = torch.empty_like(source, device="cuda")
    copy_stream = torch.cuda.Stream()
    foreground = torch.cuda.current_stream()
    rng = random.Random(807)
    rows = []
    cases = [(window, count, run) for window in WINDOWS for count, run in READS]

    with tempfile.TemporaryDirectory(dir=".") as folder:
        fd = os.open(Path(folder) / "kv.bin", os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_DIRECT, 0o600)
        try:
            size = len(view)
            os.posix_fallocate(fd, 0, size)
            if os.pwritev(fd, [view], 0) != size:
                raise OSError("Incomplete cache write")
            os.fdatasync(fd)

            @torch.inference_mode()
            def fetch(starts, run, count):
                start = perf_counter_ns()
                length = run * PAGE
                for j, first in enumerate(starts):
                    dest = view[j * length:(j + 1) * length]
                    if os.preadv(fd, [dest], first * PAGE) != length:
                        raise OSError("Incomplete direct read")
                read_end = perf_counter_ns()
                with torch.cuda.stream(copy_stream):
                    device_kv[:count].copy_(host_kv[:count], non_blocking=True)
                copy_stream.synchronize()
                finish = perf_counter_ns()
                return dict(read_ms=elapsed(start, read_end), h2d_ms=elapsed(read_end, finish),
                            fetch_ms=elapsed(start, finish))

            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(lambda: None).result()
                for rep in range(-3, a.repeats):
                    rng.shuffle(cases)
                    for window, count, run in cases:
                        if count == run:
                            starts = [N - count]
                        else:
                            starts = sorted(rng.sample(range(N - 1), count - 1) + [N - 1])
                        ids = [j for first in starts for j in range(first, first + run)]
                        # Identical resident payload serves as the reference; SSD arms consume only device_kv.
                        resident = source[ids].cuda()
                        modes = ["resident", "demand", "early"]
                        rng.shuffle(modes)
                        outputs = {}
                        for mode in modes:
                            torch.cuda.synchronize()
                            before = proc_bytes("read_bytes")
                            begin = perf_counter_ns()
                            future = worker.submit(fetch, starts, run, count) if mode == "early" else None
                            hidden = run_window(window, layers, inputs, caches, rotation)
                            foreground.synchronize()
                            need = perf_counter_ns()
                            if mode == "demand":
                                future = worker.submit(fetch, starts, run, count)
                            io = future.result() if future is not None else {}
                            ready = perf_counter_ns()
                            selected = resident if mode == "resident" else device_kv[:count]
                            output = attention(query(layers[LAYER], hidden, rotation), selected)
                            foreground.synchronize()
                            finish = perf_counter_ns()
                            disk_bytes = proc_bytes("read_bytes") - before
                            expected = 0 if mode == "resident" else count * PAGE
                            assert disk_bytes == expected, (disk_bytes, expected)
                            assert torch.equal(selected, resident)
                            outputs[mode] = output.cpu()
                            if rep >= 0:
                                rows.append(dict(rep=rep, mode=mode, window=window, tokens=count, run=run,
                                                 disk_bytes=disk_bytes, offsets=starts, **io,
                                                 window_ms=elapsed(begin, need), wait_ms=elapsed(need, ready),
                                                 consume_ms=elapsed(ready, finish), total_ms=elapsed(begin, finish)))
                        assert all(torch.equal(outputs["resident"], x) for x in outputs.values())
        finally:
            os.close(fd)
    result = dict(model=Path(a.model).name, kv_sha256=digest, torch=torch.__version__,
                  pid=os.getpid(), repeats=a.repeats, warmup=3, seed=807, payload_removed=not Path(folder).exists(),
                  target_layer_index=LAYER, rows=rows)
    Path("prefetch.json").write_text(json.dumps(result))
    print(f"{len(rows)} formal measurements completed", flush=True)


if __name__ == "__main__":
    main()
