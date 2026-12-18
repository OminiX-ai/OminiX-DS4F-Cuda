"""Measure one complete store, read-back, and attention transaction on identical KV."""
import hashlib
import json
import os
import random
from pathlib import Path

import torch

from nvme_attention_probe import N, PAGE, a, attention, clock, extract, ms, sync


@torch.inference_mode()
def run():
    reference, query, token_hash = extract()
    allocation = torch.empty(N * PAGE + PAGE, dtype=torch.uint8, pin_memory=True)
    offset = -allocation.data_ptr() % PAGE
    staging = allocation[offset:offset + N * PAGE]
    assert staging.is_pinned() and staging.data_ptr() % PAGE == 0
    host = staging.view(torch.bfloat16).reshape_as(reference)
    buffer = memoryview(staging.numpy())
    rng = random.Random(805)
    rows = []
    path = Path("cycle.bin")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o600)
    try:
        os.posix_fallocate(fd, 0, N * PAGE)
        for count in (16, 256, 1024, 4096):
            length = count * PAGE
            source = reference[-count:].cuda()
            cache = torch.empty_like(source)
            restored = torch.empty_like(source)
            for repetition in range(-3, a.repeats):
                arms = ["gpu", "nvme"]
                rng.shuffle(arms)
                outputs = {}
                for arm in arms:
                    sync()
                    begin = clock()
                    if arm == "gpu":
                        cache.copy_(source)
                        sync()
                        selected = cache
                    else:
                        host[:count].copy_(source, non_blocking=True)
                        sync()
                        written = os.pwritev(fd, [buffer[:length]], 0)
                        os.fdatasync(fd)
                        read = os.preadv(fd, [buffer[:length]], 0)
                        if written != length or read != length:
                            raise IOError("Incomplete direct I/O")
                        restored.copy_(host[:count], non_blocking=True)
                        sync()
                        selected = restored
                    output = attention(query, selected)
                    sync()
                    elapsed = ms(begin)
                    outputs[arm] = output.cpu()
                    assert torch.equal(selected, source)
                    if repetition >= 0:
                        rows.append(dict(n=count, rep=repetition, path=arm, total_ms=elapsed))
                assert torch.equal(outputs["gpu"], outputs["nvme"])
    finally:
        os.close(fd)
        path.unlink()
    report = dict(pid=os.getpid(), token_sha256=token_hash, payload_deleted=not path.exists(),
                  kv_sha256=hashlib.sha256(reference.view(torch.uint8).numpy().tobytes()).hexdigest(),
                  rows=rows)
    Path("cycle.json").write_text(json.dumps(report))


if __name__ == "__main__":
    run()
