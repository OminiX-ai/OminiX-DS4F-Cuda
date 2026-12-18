#!/usr/bin/env python3
"""Validate measured artifacts and generate a portable result table (stdlib only)."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    src,out=Path(args.input),Path(args.output)
    probe=json.loads((src/'probe.json').read_text())
    service=json.loads((src/'service.json').read_text())
    require('3090' in probe['gpu'],'GPU identity mismatch')
    rows=probe['experiments']
    require(len(rows)==11,'Missing experiments for default configuration')
    for row in rows:
        require(len(row['ms_samples'])==probe['settings']['repeats'],'Timing count mismatch')
        require(all(math.isfinite(x) and x>0 for x in row['ms_samples']),'Invalid time')
        require(0<=row['top1_agreement']<=1,'Invalid agreement')
        require(math.isfinite(row['kl_ref_to_test_mean']),'Invalid KL')
        require(len(row['block_kv_error'])==36,'Unexpected layer count for Qwen3-4B')
    full=next(r for r in rows if r['experiment']=='boundary_replay' and
              r['replay_tokens']==probe['settings']['block'])
    require(full['matched_control_error']['logit_max_abs']==0,'Full replay control failed')
    growth=probe['cache_growth']
    require(len({r['kv_tensor_bytes']/r['tokens'] for r in growth})==1,'KV growth not linear')
    require(len(service['records'])==10,'Missing service requests')
    for r in service['records']:
        require(r['usage']['completion_tokens']==32,'Output lengths differ')
        require(0<r['ttft_ms']<r['e2e_ms'],'Invalid stream timing')
        if r['phase']=='warm':
            require(r['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)>0,
                    'Warm cache hit not observed')
    compact={k:v for k,v in probe.items() if k not in ['token_ids','experiments']}
    compact['experiments']=[{k:v for k,v in r.items() if k!='block_kv_error'} for r in rows]
    compact['source_sha256']={name:hashlib.sha256((src/name).read_bytes()).hexdigest()
                             for name in ['probe.json','service.json']}
    compact['service']=service
    compact['validation']='PASS: completeness, finite timings, full replay control, KV scaling, cache hits'
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2)+'\n')
    lines=['# 实测数值表','',
           '由 `scripts/kv_cache_3090/analyze.py` 从真实 GPU 原始记录生成。解释与限制见 REPORT.md。','',
           '| 实验 | 重放 token | 中位耗时 ms | 对整段前向的 KL | 对整段前向 top-1 一致率 | 匹配分段对照 KL |',
           '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        matched=r.get('matched_control_error',{}).get('kl_ref_to_test_mean')
        lines.append(f"| {r['experiment']} | {r['replay_tokens']} | {r['median_ms']:.3f} | "
                     f"{r['kl_ref_to_test_mean']:.6f} | {r['top1_agreement']:.2%} | "
                     +(f'{matched:.6f}' if matched is not None else '—')+' |')
    lines+=['','same_context_reuse 的参考为 A+B+Q；其余为 C+B+Q。各自不应混作一个质量排名。','',
            '| 服务状态 | 请求数 | TTFT 中位 ms | 端到端中位 ms | 估算 TPOT 中位 ms |',
            '|---|---:|---:|---:|---:|']
    for phase in ['cold','warm']:
        group=[r for r in service['records'] if r['phase']==phase]
        vals=[statistics.median(r[k] for r in group) for k in ['ttft_ms','e2e_ms','estimated_tpot_ms']]
        lines.append(f'| {phase} | {len(group)} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} |')
    lines+=['','校验结果：'+compact['validation'],'']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    print(compact['validation'])


if __name__=='__main__':
    main()
