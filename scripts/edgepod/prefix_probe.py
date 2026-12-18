#!/usr/bin/env python3
"""Compare two equal-length SGLang /generate requests on one dedicated worker."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen


def post(base, route, payload, timeout):
    body = json.dumps(payload).encode()
    request = Request(base.rstrip("/") + route, body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="URL of one engine, bypassing the router")
    parser.add_argument("--corpus", type=Path, required=True, help="short, non-sensitive UTF-8 text")
    parser.add_argument("--output", type=Path, required=True, help="new JSONL path")
    parser.add_argument("--seed", required=True, help="use a new seed for each cold pair on this worker")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--prefix", type=int, default=131072)
    parser.add_argument("--suffix", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if min(args.prefix, args.suffix, args.timeout) < 1:
        parser.error("lengths and timeout must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        def record(row):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()

        try:
            def encode(text):
                result = post(args.base, "/tokenize", {"model": args.model, "prompt": text,
                              "add_special_tokens": False}, args.timeout)
                return result["tokens"]

            data = args.corpus.read_bytes()
            record({"type": "config", "model": args.model, "worker": args.base,
                    "prefix": args.prefix, "suffix": args.suffix, "seed": args.seed,
                    "corpus_sha256": hashlib.sha256(data).hexdigest()})
            words = encode(data.decode("utf-8"))
            alphabet = list(dict.fromkeys(words))
            if len(alphabet) < 2:
                raise ValueError("corpus must encode to at least two distinct tokens")
            salt = encode(hashlib.sha256(args.seed.encode()).hexdigest())
            prefix = (salt + words * math.ceil(args.prefix / len(words)))[:args.prefix]
            tail = (words * math.ceil(args.suffix / len(words)))[:args.suffix]
            valid = True
            for i, phase in enumerate(("cold", "hot")):
                ids = prefix + [alphabet[i]] + tail[1:]
                params = {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}
                start = time.perf_counter()
                result = post(args.base, "/generate", {"input_ids": ids, "sampling_params": params},
                              args.timeout)
                latency_ms = (time.perf_counter() - start) * 1000
                meta = result["meta_info"]
                cached = meta["cached_tokens"]
                cache_ok = (0 <= cached <= 0.01 * args.prefix if phase == "cold"
                            else 0.95 * args.prefix <= cached <= args.prefix)
                finish = meta["finish_reason"]
                reason = finish.get("type") if isinstance(finish, dict) else finish
                ok = (cache_ok and reason in ("stop", "length")
                      and meta["prompt_tokens"] == len(ids) and meta["completion_tokens"] == 1)
                record({"phase": phase, "prompt_tokens": meta["prompt_tokens"],
                        "output_tokens": meta["completion_tokens"], "cached_tokens": cached,
                        "input_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        "one_token_e2e_ms": round(latency_ms, 3), "finish_reason": reason, "pass": ok})
                valid = valid and ok
            return 0 if valid else 1
        except (OSError, KeyError, TypeError, ValueError) as exc:
            record({"error": str(exc)})
            return 1


if __name__ == "__main__":
    sys.exit(main())
