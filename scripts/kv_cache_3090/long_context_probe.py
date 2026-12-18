"""Repeat the round-five warmup and compare retained KV on longer prompts."""
import json
import os
import random
import runpy
import time
from pathlib import Path

import torch

library = runpy.run_path(str(Path(__file__).with_name("storage_probe.py")), run_name="kv_library")
args = library["a"]
trial = library["trial"]
prompt = library["prompt"]
output = Path(args.output)
modes = ["dynamic", "static", "static2x", "explicit", "int8", "int4", "recent", "random", "snap", "h2o", "sink"]
report = {
    "environment": {key: library["report"][key] for key in ("gpu", "torch", "transformers", "config_sha256", "tokenizer_sha256")},
    "pid": os.getpid(), "start_time": time.time(), "cap_control": [], "rows": []
}

def save():
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(output)

def measure(length, mode, steps, kind, repeat=0, position=0, expected="7319"):
    ids = prompt(length, position, expected)
    result = trial(ids, mode, len(ids) // 2, steps, qa=(kind == "qa"))
    result.pop("log_probs")
    result.update(kind=kind, nominal_length=length, repeat=repeat)
    if kind == "qa":
        result.update(position=position, expected=expected,
                      passed=result["answer"] == expected and result["eos"])
    return result

# Same order, cap and warmup shape as the interrupted round-five 2K sweep.
for mode in ["dynamic","static","static2x","int8","int4","recent","random","snap","h2o","sink"]:
    try:
        row = measure(2048, mode, 2, "cap_control")
    except torch.OutOfMemoryError as error:
        row = {"mode": mode, "oom": str(error)}
    report["cap_control"].append(row)
    save()
    library["release"]()

torch.cuda.set_per_process_memory_fraction(.80)
for length in [2048, 4096]:
    for mode in modes:
        measure(length, mode, 2, "warmup")
    for repeat in range(3):
        order = modes.copy()
        random.Random(431 + length + repeat).shuffle(order)
        for mode in order:
            report["rows"].append(measure(length, mode, 32, "performance", repeat))
            save()
        print("completed performance", length, repeat, flush=True)
    for pos, code in [(0,"7319"), (.5,"4826"), (1,"9053")]:
        for mode in ["dynamic", "int8", "int4", "recent", "random", "snap", "h2o", "sink"]:
            report["rows"].append(measure(length, mode, 24, "qa", position=pos, expected=code))
            save()
    print("completed QA", length, flush=True)
