#!/usr/bin/env python3
"""Read-only host/model inventory. It never loads weights or initializes CUDA.

Output is JSON on stdout. Missing tools and errors are recorded, not treated as
successful CUDA validation. No installation, service mutation, or shell commands.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess


def dense_kv_bytes(layers, kv_heads, head_dim, element_bytes, tokens, sessions):
    """Capacity estimate only: dense K+V, no quantization or prefix sharing."""
    values = (layers, kv_heads, head_dim, element_bytes, tokens, sessions)
    if any(not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("KV dimensions must be positive integers")
    result = 2
    for value in values:
        result *= value
    return result


def parse_gpus(text):
    rows = []
    for cells in csv.reader(io.StringIO(text)):
        if not cells or not any(cell.strip() for cell in cells):
            continue
        if len(cells) != 6:
            raise ValueError("unexpected nvidia-smi CSV columns")
        index, name, total, free, driver, capability = [cell.strip() for cell in cells]
        rows.append({
            "index": int(index), "name": name,
            "memory_total_mib": int(total), "memory_free_mib": int(free),
            "driver": driver, "compute_capability": capability,
        })
    return rows


def parse_meminfo(text):
    wanted = {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
    result = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        if key in wanted:
            fields = raw.split()
            if len(fields) != 2 or fields[1] != "kB":
                raise ValueError("unsupported meminfo unit")
            result[key + "_bytes"] = int(fields[0]) * 1024
    return result


def existing_parent(path):
    path = Path(path).expanduser().absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def executable(name):
    candidate = shutil.which(name)
    if candidate:
        return candidate
    if name in ("rustc", "cargo"):
        candidate = Path.home() / ".cargo" / "bin" / name
        if candidate.is_file():
            return str(candidate)
    return None


def command(name, args):
    path = executable(name)
    record = {"argv": [name] + args, "resolved_executable": path}
    if not path:
        return {**record, "status": "missing"}
    try:
        result = subprocess.run([path] + args, capture_output=True, text=True, timeout=15)
        return {**record, "status": "ok" if result.returncode == 0 else "error",
                "returncode": result.returncode, "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {**record, "status": "error", "error": str(error)}


def model_inventory(path):
    directory = Path(path).expanduser()
    record = {"path": str(directory), "exists": directory.is_dir(), "weights_loaded": False}
    if not directory.is_dir():
        return record
    config = directory / "config.json"
    if config.is_file():
        try:
            data = config.read_bytes()
            parsed = json.loads(data)
            keys = ["model_type", "architectures", "num_hidden_layers", "num_key_value_heads",
                    "head_dim", "hidden_size", "num_attention_heads", "torch_dtype", "dtype",
                    "max_position_embeddings", "quantization_config"]
            record["config"] = {key: parsed[key] for key in keys if key in parsed}
            record["config_sha256"] = hashlib.sha256(data).hexdigest()
        except (OSError, ValueError) as error:
            record["config_error"] = str(error)
    weights = [{"file": file.name, "bytes": file.stat().st_size}
               for file in sorted(directory.glob("*.safetensors")) if file.is_file()]
    record["safetensors_files"] = weights
    record["safetensors_total_bytes"] = sum(file["bytes"] for file in weights)
    record["weight_hashes_computed"] = False
    return record


def compiler_guard():
    for path in (Path("/usr/include/crt/host_config.h"),
                 Path("/usr/local/cuda/include/crt/host_config.h"),
                 Path("/usr/lib/cuda/include/crt/host_config.h")):
        if path.is_file():
            try:
                lines = path.read_text().splitlines()
                for index, line in enumerate(lines):
                    if "unsupported GNU version" in line:
                        return {"path": str(path), "excerpt": "\n".join(lines[max(0,index-2):index+2])}
            except OSError as error:
                return {"path": str(path), "error": str(error)}
    return None


def collect(project_dir, model_dir=None):
    project = Path(project_dir).expanduser()
    tools = {name: command(name, args) for name, args in [
        ("nvidia-smi", ["--query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap", "--format=csv,noheader,nounits"]),
        ("rustc", ["--version"]), ("cargo", ["--version"]), ("nvcc", ["--version"]),
        ("gcc", ["--version"]), ("g++", ["--version"]),
        ("gcc-12", ["--version"]), ("g++-12", ["--version"]), ("cmake", ["--version"]),
    ]}
    result = {
        "schema_version": "1", "recorded_at_host_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "read-only inventory; no installation, compiler test, GPU allocation, model loading or service changes",
        "platform": platform.platform(), "cpu_logical_threads": os.cpu_count(),
        "project_dir": str(project), "project_dir_exists": project.is_dir(),
        "tools": tools, "gpu_execution_performed": False, "gpus": [],
        "cuda_host_compiler_guard": compiler_guard(),
    }
    gpu = tools["nvidia-smi"]
    if gpu["status"] == "ok":
        try:
            result["gpus"] = parse_gpus(gpu["stdout"])
        except ValueError as error:
            result["gpu_parse_error"] = str(error)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        result["memory"] = parse_meminfo(meminfo.read_text())
    probe = existing_parent(project)
    usage = shutil.disk_usage(probe)
    result["filesystem"] = {"probed_path": str(probe), "total_bytes": usage.total,
                            "used_bytes": usage.used, "free_bytes": usage.free,
                            "project_quota_verified": False, "storage_bandwidth_measured": False}
    if model_dir:
        result["model"] = model_inventory(model_dir)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    print(json.dumps(collect(args.project_dir, args.model_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
