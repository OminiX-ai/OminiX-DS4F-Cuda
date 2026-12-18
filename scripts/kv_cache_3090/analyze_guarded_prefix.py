#!/usr/bin/env python3
"""Validate exact-prefix decisions and report quality alongside cost."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from cache_policy import plan_reuse
from sparse_qa_probe import normalize


def check(ok,message):
    if not ok: raise ValueError(message)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--service',help='Optional isolated service result JSON')
    args=p.parse_args(); src,out=Path(args.input),Path(args.output)
    data=json.loads(src.read_text())
    check(len(data['cases'])==27,'Expected 27 cases')
    names=['task_first_full','task_first_guarded','documents_first_full','documents_first_guarded']
    for c in data['cases']:
        check([r['method'] for r in c['rows']]==names,'Missing method')
        for layout,details in c['layouts'].items():
            plan=plan_reuse(details['old_token_ids'],details['new_token_ids'],c['old_identity'],c['new_identity'],
                data['block_size'],data['min_reuse_tokens'])
            check(plan==details['plan'],'Plan does not match token/identity evidence')
        for r in c['rows']:
            accepted=[c['expected']]
            if c['field']=='vehicle' and c['target']=='Hubble':
                accepted+=['Space Shuttle Discovery','Shuttle Discovery']
            check(r['pass']==(r['stopped_eos'] and normalize(r['answer']) in [normalize(a) for a in accepted]),
                'Answer score mismatch')
            check(len(r['prefill_ms_samples'])==data['repeats'],'Timing sample count mismatch')
            check(all(math.isfinite(t) and t>0 for t in r['prefill_ms_samples']),'Invalid timing')
            check(math.isfinite(r['first_token_kl_vs_same_layout_full']),'Invalid KL')
            layout,mode=r['method'].rsplit('_',1)
            expected=c['layouts'][layout]['plan']['reuse_tokens'] if mode=='guarded' else 0
            check(r['reuse_tokens']==expected,'Unsafe or incorrectly reported reuse')
            check(r['reuse_tokens']<r['input_tokens'],'No suffix available for next-token logits')
            if c['family']=='identity_guard': check(r['reuse_tokens']==0,'Identity guard failed')
    agg={}
    families=sorted({c['family'] for c in data['cases']})
    for name in names:
        layout,mode=name.rsplit('_',1)
        rows=[next(r for r in c['rows'] if r['method']==name) for c in data['cases']]
        full=[next(r for r in c['rows'] if r['method']==layout+'_full') for c in data['cases']]
        family={}
        for f in families:
            indices=[i for i,c in enumerate(data['cases']) if c['family']==f]
            rs=[rows[i] for i in indices]
            family[f]={'pass':sum(r['pass'] for r in rs),'total':len(rs),
                'prefill_median_ms':statistics.median(r['prefill_median_ms'] for r in rs),
                'reuse_tokens':[r['reuse_tokens'] for r in rs],
                'paired_speedup_median':statistics.median(full[i]['prefill_median_ms']/rows[i]['prefill_median_ms'] for i in indices)}
        agg[name]={'pass':sum(r['pass'] for r in rows),'total':27,'families':family,
            'prefill_median_ms':statistics.median(r['prefill_median_ms'] for r in rows),
            'paired_speedup_median':statistics.median(f['prefill_median_ms']/r['prefill_median_ms'] for f,r in zip(full,rows)),
            'e2e_single_median_ms':statistics.median(r['e2e_single_ms'] for r in rows),
            'mean_first_token_kl':statistics.mean(r['first_token_kl_vs_same_layout_full'] for r in rows),
            'failure_ids':[c['id'] for c,r in zip(data['cases'],rows) if not r['pass']]}
    compact={k:v for k,v in data.items() if k!='cases'}
    compact['cases']=[{**{k:v for k,v in c.items() if k!='layouts'},'layouts':{
        layout:{k:v for k,v in details.items() if not k.endswith('token_ids')}
        for layout,details in c['layouts'].items()}} for c in data['cases']]
    compact['aggregate']=agg; compact['raw_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
    compact['validation']='PASS: 27x4 complete; token/identity decisions independently recomputed'
    out.mkdir(parents=True,exist_ok=True)
    (out/'GUARDED_PREFIX_summary.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2)+'\n')
    lines=['# 第四轮：前缀组织与保守回退实测','',
        '加速比为各题相对同提示词顺序的完整重算比值再取中位数。保留所有失败，首次旧缓存构建另计。','',
        '| 方法 | 正确/总数 | Prefill 中位 ms | 同顺序配对加速比 | 生成总时间中位 ms（单次） |',
        '|---|---:|---:|---:|---:|']
    for name,r in agg.items():
        lines.append(f"| {name} | {r['pass']}/27 | {r['prefill_median_ms']:.3f} | {r['paired_speedup_median']:.3f} | {r['e2e_single_median_ms']:.3f} |")
    lines+=['','| 分组 | 方法 | 正确/总数 | Prefill 中位 ms | 配对加速比 | 复用 token |','|---|---|---:|---:|---:|---|']
    for f in families:
        for name,r in agg.items():
            s=r['families'][f]
            lines.append(f"| {f} | {name} | {s['pass']}/{s['total']} | {s['prefill_median_ms']:.3f} | {s['paired_speedup_median']:.3f} | {s['reuse_tokens']} |")
    lines+=['','## 失败记录','']
    for c in data['cases']:
        for r in c['rows']:
            if not r['pass']: lines.append(f"- 案例 {c['id']}，{r['method']}：期望 `{c['expected']}`，实际 `{r['answer']}`。")
    if all(r['pass']==27 for r in agg.values()): lines.append('本轮所测答案全部通过；小样本通过不代表生产质量认证。')
    lines+=['',compact['validation'],'']
    (out/'GUARDED_PREFIX_RESULTS.md').write_text('\n'.join(lines))
    if args.service:
        service_path=Path(args.service)
        service=json.loads(service_path.read_text())
        check(service.get('pair_isolation') is True,'Service test must use isolated pairs')
        records=service['records']
        check(len(records)==24,'Expected 24 service requests')
        pairs={}
        for r in records:
            pairs.setdefault(r['pair_id'],[]).append(r)
            check(0<r['ttft_ms']<r['e2e_ms'],'Invalid service timing')
            check(r['usage']['completion_tokens']>0,'Missing completion usage')
            if r['phase']=='current':
                check(r['pass']==(normalize(r['answer'])==normalize(r['expected']) and r['finish_reason']=='stop'),
                    'Service answer score mismatch')
        check(len(pairs)==12,'Expected 12 unique request pairs')
        for pair in pairs.values():
            check([r['phase'] for r in pair]==['old','current'],'Invalid pair order')
            check(pair[0]['case_id']==pair[1]['case_id'] and pair[0]['layout']==pair[1]['layout'],'Mismatched pair')
        service['raw_sha256']=hashlib.sha256(service_path.read_bytes()).hexdigest()
        service['runner_sha256']=hashlib.sha256(Path(__file__).with_name('probe_guarded_service.py').read_bytes()).hexdigest()
        service['aggregate']={}
        lines=['# vLLM 服务隔离复测','',
            '每对请求有独立 system 标识，先旧请求，再当前请求。共享缓存未清空；APC 一直开启。', '',
            '| 分组 | 顺序 | 当前请求正确数 | TTFT 中位 ms | 总耗时中位 ms | 命中 token |','|---|---|---:|---:|---:|---|']
        for family in ['source_qa','document_edit']:
            for layout in ['task_first','documents_first']:
                rs=[r for r in records if r['phase']=='current' and r['family']==family and r['layout']==layout]
                check(len(rs)==3,'Missing service subgroup')
                summary={'pass':sum(r['pass'] for r in rs),'total':len(rs),
                    'ttft_median_ms':statistics.median(r['ttft_ms'] for r in rs),
                    'e2e_median_ms':statistics.median(r['e2e_ms'] for r in rs),
                    'cached_tokens':[r['usage'].get('prompt_tokens_details',{}).get('cached_tokens') for r in rs]}
                service['aggregate'][family+':'+layout]=summary
                lines.append(f"| {family} | {layout} | {summary['pass']}/{len(rs)} | {summary['ttft_median_ms']:.3f} | "
                    f"{summary['e2e_median_ms']:.3f} | {summary['cached_tokens']} |")
        (out/'GUARDED_SERVICE_summary.json').write_text(json.dumps(service,ensure_ascii=False,indent=2)+'\n')
        (out/'GUARDED_SERVICE_RESULTS.md').write_text('\n'.join(lines)+'\n')
        print('PASS: 12 isolated service pairs; usage and timing complete')
        print(json.dumps(service['aggregate'],ensure_ascii=False,indent=2))
    print(compact['validation']); print(json.dumps(agg,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
