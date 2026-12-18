#!/usr/bin/env python3
"""Validate advanced diagnostic experiments and aggregate without hiding cases."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def check(condition,message):
    if not condition: raise ValueError(message)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    src,out=Path(args.input),Path(args.output)
    data=json.loads(src.read_text())
    check(len(data['cases'])==6,'Expected six cases')
    strategies=[r['strategy'] for r in data['cases'][0]['rows']]
    check(len(strategies)==len(set(strategies))==15,'Expected 15 distinct strategies')
    aggregate={}
    for case in data['cases']:
        check([r['strategy'] for r in case['rows']]==strategies,'Missing or reordered strategy')
        for row in case['rows']:
            check(math.isfinite(row['kl']) and row['kl']>=-1e-6,'Invalid KL')
            check(0<=row['top1_agreement']<=1,'Invalid top1 agreement')
            check(len(row['ms_samples'])==data['settings']['repeats'],'Missing timing samples')
            check(all(math.isfinite(x) and x>0 for x in row['ms_samples']),'Invalid timing')
        exact=case['rows'][0]
        check(exact['strategy']=='exact_cache' and exact['max_abs']==0,'Exact cache control failed')
    for name in strategies:
        rows=[next(r for r in c['rows'] if r['strategy']==name) for c in data['cases']]
        aggregate[name]={'mean_kl':statistics.mean(r['kl'] for r in rows),
            'min_kl':min(r['kl'] for r in rows),'max_kl':max(r['kl'] for r in rows),
            'top1_matches':sum(round(r['top1_agreement']*24) for r in rows),
            'positions':144,'median_of_case_medians_ms':statistics.median(r['median_ms'] for r in rows),
            'packed_storage_bytes':rows[0]['packed_storage_bytes'],
            'diagnostic_oracle':rows[0]['diagnostic_oracle']}
    compact={k:v for k,v in data.items() if k!='cases'}
    compact['cases']=[{k:v for k,v in c.items() if k!='token_ids'} for c in data['cases']]
    compact['aggregate']=aggregate
    compact['raw_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
    compact['validation']='PASS: 6 cases x 15 strategies, finite measurements, exact-cache zero difference'
    out.mkdir(parents=True,exist_ok=True)
    (out/'ADVANCED_summary.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2)+'\n')
    lines=['# 第二轮实测数值','',
        '6 个合成场景，每项计时 3 次；每场景 24 个固定预测位置。原始记录哈希与逐案例结果见 ADVANCED_summary.json。',
        '', '**Oracle 为已知正确缓存的诊断替换，未包含取得该缓存和排序的成本，不能解释为可部署加速。**', '',
        '| 策略 | 平均 KL | KL 范围 | top-1 一致位置 | 场景中位耗时的中位数 ms |',
        '|---|---:|---:|---:|---:|']
    for name,row in aggregate.items():
        lines.append(f"| {name} | {row['mean_kl']:.6f} | {row['min_kl']:.6f}–{row['max_kl']:.6f} | "
            f"{row['top1_matches']}/144 | {row['median_of_case_medians_ms']:.3f} |")
    lines+=['','144 个预测位置并非 144 个独立任务；不据此计算 Agent 成功率。', '',
            '计时包含构建/还原缓存、克隆和 Q 前向，排除旧/新完整缓存预计算；INT8/INT4 为打包再还原 BF16，不是原生低位 attention。','']
    (out/'ADVANCED_RESULTS.md').write_text('\n'.join(lines))
    print(compact['validation'])
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__': main()
