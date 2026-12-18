#!/usr/bin/env python3
"""Small cold/warm-prefix probe of an existing local OpenAI-compatible service.

Does not reset shared caches, stop services, or claim an APC on/off comparison.
"""
import argparse
import json
import time
import uuid
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:18080')
    p.add_argument('--model', default='gaac-qwen3-4b')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    rows = []
    for pair in range(5):
        # Unique at the beginning: old caches cannot contain this full prefix.
        prefix = 'Experiment ' + uuid.uuid4().hex + '\n'
        prefix += ('The company records revenue, cost and profit each quarter. '
                   'The following document is a synthetic cache test. ') * 80
        for phase in ['cold', 'warm']:
            prompt = prefix + '\nWrite one sentence about ' + (
                'revenue.' if phase == 'cold' else 'profit.')
            body = {'model': args.model, 'prompt': prompt, 'temperature': 0,
                    'max_tokens': 32, 'stream': True,
                    'stream_options': {'include_usage': True}}
            request = urllib.request.Request(args.url.rstrip('/')+'/v1/completions',
                data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
            start = time.perf_counter()
            first = None
            usage = None
            chunks = 0
            with urllib.request.urlopen(request, timeout=120) as response:
                for raw in response:
                    if not raw.startswith(b'data: '):
                        continue
                    data = raw[6:].strip()
                    if data == b'[DONE]':
                        break
                    event = json.loads(data)
                    if event.get('usage'):
                        usage = event['usage']
                    if any(choice.get('text') for choice in event.get('choices', [])):
                        if first is None:
                            first = time.perf_counter()-start
                        chunks += 1
            elapsed = time.perf_counter()-start
            if first is None or usage is None:
                raise RuntimeError('Missing content or usage; cannot calculate valid metrics')
            row = {'pair':pair, 'phase':phase, 'ttft_ms':first*1000,
                   'e2e_ms':elapsed*1000, 'content_chunks':chunks, 'usage':usage}
            n=usage.get('completion_tokens',0)
            row['estimated_tpot_ms']=(elapsed-first)*1000/(n-1) if n>1 else None
            rows.append(row)
            print(json.dumps(row), flush=True)
    result = {'kind':'shared_service_prefix_probe', 'model':args.model,
        'records':rows, 'limitations':['five paired requests only; not p99/SLA benchmark',
            'APC enabled in all requests; no cache-off comparison',
            'different suffixes and generated content; inspect token counts',
            'cold means unique prefix, not a restarted/cold engine']}
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
