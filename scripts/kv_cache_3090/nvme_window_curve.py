"""Find the shortest prefetch lead for a fixed full layer replay and actual SSD misses."""
import gc
import hashlib
import json
import os
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import quantiles
from time import perf_counter_ns

import torch

from nvme_attention_probe import N, PAGE, a, attention, proc_bytes
from nvme_prefetch_probe import elapsed, load_replay, query, replay_span

TARGET = 35
SCAN_REPS = 9
# One contiguous read or independent 4 KiB calls, at matching byte counts.
READS = [(count, count) for count in (64, 128, 256, 512, 1024, 2048, 3072, 4096)]
READS += [(count, 1) for count in (64, 256, 1024)]


def confirmation_cases(rows, reads):
    ratios = {}
    for row in rows:
        key = (row["tokens"], row["run"], row["window"])
        ratios.setdefault(key, []).append(row["early"]["wait_ms"] / row["demand"]["wait_ms"])
    cases = []
    for count, run in reads:
        passing = [w for w in range(TARGET + 1)
                   if quantiles(ratios[count, run, w], n=10, method="inclusive")[8] <= 0.10]
        first = min(passing, default=TARGET)
        # Retest the transition with a different random order and independent sparse addresses.
        cases.extend((count, run, w) for w in range(max(0, first - 3), min(TARGET, first + 5) + 1))
    return cases


@torch.inference_mode()
def main():
    # The extended arm keeps a separate 8K history and includes a 16 MiB bridge.
    history_tokens = int(os.environ.get("KV_CURVE_CONTEXT", N))
    if history_tokens not in (4096, 8192):
        raise ValueError("Supported KV_CURVE_CONTEXT values: 4096, 8192")
    reads = READS if history_tokens == 4096 else [(n, n) for n in (4096, 5120, 6144, 8192)]
    layers, inputs, caches, rotation = load_replay(TARGET, TARGET, history_tokens)
    source = caches.pop(TARGET).cpu()
    gc.collect()
    torch.cuda.empty_cache()
    memory = torch.empty(history_tokens * PAGE + PAGE, dtype=torch.uint8, pin_memory=True)
    offset = -memory.data_ptr() % PAGE
    host = memory[offset:offset + history_tokens * PAGE]
    assert host.is_pinned() and host.data_ptr() % PAGE == 0
    host_kv = host.view(torch.bfloat16).reshape_as(source)
    host_kv.copy_(source)
    buf = memoryview(host.numpy())
    dest = torch.empty_like(source, device="cuda")
    stream = torch.cuda.Stream()
    fg = torch.cuda.current_stream()
    rows = []

    with tempfile.TemporaryDirectory(dir=".") as folder:
        fd = os.open(Path(folder) / "kv.bin", os.O_CREAT | os.O_RDWR | os.O_EXCL | os.O_DIRECT, 0o600)
        try:
            os.posix_fallocate(fd, 0, len(buf))
            if os.pwritev(fd, [buf], 0) != len(buf):
                raise IOError("Incomplete cache write")
            os.fdatasync(fd)

            @torch.inference_mode()
            def fetch(starts, run, count):
                begin = perf_counter_ns()
                length = run * PAGE
                for j, first in enumerate(starts):
                    if os.preadv(fd, [buf[j * length:(j + 1) * length]], first * PAGE) != length:
                        raise IOError("Incomplete cache read")
                read_end = perf_counter_ns()
                with torch.cuda.stream(stream):
                    dest[:count].copy_(host_kv[:count], non_blocking=True)
                stream.synchronize()
                return dict(read_ms=elapsed(begin, read_end), fetch_ms=elapsed(begin, perf_counter_ns()))

            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(lambda: None).result()
                for phase, repeats, seed in (("scan", SCAN_REPS, 811), ("confirm", a.repeats, 817)):
                    rng = random.Random(seed)
                    cases = ([(n, run, w) for n, run in reads for w in range(TARGET + 1)]
                             if phase == "scan" else confirmation_cases(rows, reads))
                    print(phase, len(cases), "cells", flush=True)
                    for rep in range(-1, repeats):
                        rng.shuffle(cases)
                        for count, run, window in cases:
                            if count == run:
                                starts = [history_tokens - count]
                            else:
                                starts = sorted(rng.sample(range(history_tokens - 1), count - 1) + [history_tokens - 1])
                            indices = [i for first in starts for i in range(first, first + run)]
                            resident = source[indices].cuda()
                            arms = ["resident", "early", "demand"]
                            rng.shuffle(arms)
                            outputs = {}
                            row = dict(phase=phase, rep=rep, tokens=count, run=run, window=window)
                            boundary = TARGET - window
                            for arm in arms:
                                torch.cuda.synchronize()
                                before = proc_bytes("read_bytes")
                                begin = perf_counter_ns()
                                h = replay_span(0, boundary, inputs[0], layers, caches, rotation)
                                fg.synchronize()
                                issue = perf_counter_ns()
                                job = worker.submit(fetch, starts, run, count) if arm == "early" else None
                                h = replay_span(boundary, TARGET, h, layers, caches, rotation)
                                fg.synchronize()
                                need = perf_counter_ns()
                                if arm == "demand":
                                    job = worker.submit(fetch, starts, run, count)
                                io = job.result() if job is not None else {}
                                ready = perf_counter_ns()
                                selected = resident if arm == "resident" else dest[:count]
                                output = attention(query(layers[TARGET], h, rotation), selected)
                                fg.synchronize()
                                finish = perf_counter_ns()
                                disk_bytes = proc_bytes("read_bytes") - before
                                assert disk_bytes == (0 if arm == "resident" else count * PAGE)
                                assert torch.equal(selected, resident)
                                outputs[arm] = output.cpu()
                                row[arm] = dict(total_ms=elapsed(begin, finish), wait_ms=elapsed(need, ready),
                                                window_ms=elapsed(issue, need), disk_bytes=disk_bytes, **io)
                            assert all(torch.equal(x, outputs["resident"]) for x in outputs.values())
                            if rep >= 0:
                                rows.append(row)
                        print(phase, rep, "done", flush=True)
        finally:
            os.close(fd)
    report = dict(pid=os.getpid(), history_tokens=history_tokens, target_layer=TARGET, model=Path(a.model).name, torch=torch.__version__,
                  kv_sha256=hashlib.sha256(source.view(torch.uint8).numpy().tobytes()).hexdigest(),
                  scan_reps=SCAN_REPS, confirm_reps=a.repeats, payload_removed=not Path(folder).exists(), rows=rows)
    Path("curve.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
