#!/usr/bin/env python3
"""Validate actual sparse-forward measurements; retain every answer and failure."""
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
    check(len(data['cases'])==18,'Expected all 18 QA cases')
    check(data['controls']['full_selection_kv_max_abs']==0,'Full-selection control failed')
    check(data['controls']['future_mask_poison_max_abs']==0,'Future leakage control failed')
    names=[r['method'] for r in data['cases'][0]['rows']]
    check(len(names)==len(set(names))==9,'Expected nine methods')
    for c in data['cases']:
        check([r['method'] for r in c['rows']]==names,'Missing method')
        for r in c['rows']:
            check(math.isfinite(r['first_answer_token_kl']),'Invalid KL')
            check(len(r['prefill_ms_samples'])==data['repeats'],'Missing repeats')
            check(all(math.isfinite(x) and x>0 for x in r['prefill_ms_samples']),'Invalid timing')
            check(r['pass']==(r['exact_match'] and r['stopped_eos']),'Inconsistent score')
            positions=r['selected_positions']
            check(positions==sorted(set(positions)),'Duplicate or unsorted selected positions')
            check(all(0<=x<c['block_tokens'] for x in positions),'Out-of-bounds selection')
            if r['method'].startswith('sparse_'):
                budget=c['block_tokens'] if r['method']=='sparse_all' else 256 if r['method']=='sparse_lexical256' else 128
                check(len(positions)==budget,'Sparse budget mismatch')
                check(r['actual_body_rows_all_layers']==budget*36,'Sparse forward row count mismatch')
    agg={}
    for name in names:
        rows=[next(r for r in c['rows'] if r['method']==name) for c in data['cases']]
        baselines=[next(r for r in c['rows'] if r['method']=='exact') for c in data['cases']]
        per_family={}
        for family in ['source_qa','fictional_override']:
            rs=[r for c,r in zip(data['cases'],rows) if c['family']==family]
            per_family[family]={'pass':sum(r['pass'] for r in rs),'total':len(rs)}
        agg[name]={'pass':sum(r['pass'] for r in rows),'total':len(rows),
            'families':per_family,'prefill_median_ms':statistics.median(r['prefill_median_ms'] for r in rows),
            'median_paired_prefill_speedup':statistics.median(b['prefill_median_ms']/r['prefill_median_ms'] for b,r in zip(baselines,rows)),
            'e2e_single_median_ms':statistics.median(r['e2e_single_ms'] for r in rows),
            'mean_first_token_kl':statistics.mean(r['first_answer_token_kl'] for r in rows),
            'generated_tokens_range':[min(r['generated_tokens'] for r in rows),max(r['generated_tokens'] for r in rows)],
            'failed_case_ids':[c['id'] for c,r in zip(data['cases'],rows) if not r['pass']]}
    compact={k:v for k,v in data.items() if k!='cases'}
    compact['cases']=[{k:v for k,v in c.items() if k!='token_ids'} for c in data['cases']]
    compact['aggregate']=agg
    compact['raw_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
    compact['validation']='PASS: 18x9 complete, full-selection/future-mask controls, actual sparse row counts'
    out.mkdir(parents=True,exist_ok=True)
    (out/'SPARSE_QA_summary.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2)+'\n')
    lines=['# 第三轮：实际稀疏重算与可评分问答','',
        '18 个小样本问答，每种方法真实生成答案；质量分母为 18 个问题。性能不包含新前缀 C 和旧缓存的构建。', '',
        '| 方法 | 正确/总数 | 资料问答 | 虚构覆盖 | Prefill 中位 ms | 配对加速比中位数 | 首答案 token 平均 KL |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in agg.items():
        lines.append(f"| {name} | {r['pass']}/18 | {r['families']['source_qa']['pass']}/12 | "
            f"{r['families']['fictional_override']['pass']}/6 | {r['prefill_median_ms']:.3f} | "
            f"{r['median_paired_prefill_speedup']:.3f} | {r['mean_first_token_kl']:.6f} |")
    lines+=['','## 全部失败答案','','| 案例 | 方法 | 标准答案 | 实际答案 | EOS |','|---|---|---|---|---|']
    for c in data['cases']:
        for r in c['rows']:
            if not r['pass']:
                answer=r['answer'].replace('|','\\|').replace('\n',' / ')
                lines.append(f"| {c['id']} | {r['method']} | {c['expected']} | {answer} | {r['stopped_eos']} |")
    lines+=['',compact['validation'],'']
    (out/'SPARSE_QA_RESULTS.md').write_text('\n'.join(lines))
    print(compact['validation'])
    print(json.dumps(agg,indent=2))


if __name__=='__main__': main()
