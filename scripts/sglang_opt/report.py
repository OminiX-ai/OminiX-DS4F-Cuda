#!/usr/bin/env python3
"""Regenerate the campaign progress report (Markdown) from the trial results. Called after every trial."""
import json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DOCS, OUT, now, read_json  # noqa: E402

REPORT = DOCS / 'README_SGLang_RTX6000自动优化进展_20261124.md'
KEYS = ['mt_c1.interactivity_p90', 'mt_c16.interactivity_p90', 'mt_c16.out_tok_s', 'sharegpt_c128.out_tok_s',
        'agentx_c4.interactivity_p90']


def fmt(v, nd=3):
    if v is None:
        return '-'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def write_report():
    import controller as c  # late import (circular)
    st = read_json(OUT / 'state.json') or {}
    status = read_json(OUT / 'status.json') or {}
    base = read_json(OUT / 'baseline.json') or {}
    lb = c.leaderboard()
    rs = sorted(c.results(), key=lambda r: r.get('finished') or r.get('started') or '')
    L = ['# SGLang RTX PRO 6000 自动优化进展（自动生成）', '',
         f'更新：{now()}（UTC）。本页由 `scripts/sglang_opt/report.py` 在每个试验后重写，不要手工编辑；设计与口径见 '
         '[README_SGLang_RTX6000自动优化设计_20261124.md](README_SGLang_RTX6000自动优化设计_20261124.md)。', '',
         f"- 阶段：**{st.get('phase')}**；状态：{status.get('message')}",
         f"- 目标：fast 套件综合分（5 项指标对基线比值的几何平均）≥ **{st.get('target')}**，且质量门全部通过",
         f"- 已完成试验 {len(st.get('done', []))} 个，Agent 轮次 {st.get('round', 0)}，队列：{', '.join(status.get('queue') or []) or '空'}"]
    best = c.best_trial()
    if best:
        L.append(f"- 当前最佳（≥2 次复测确认）：**{best['id']}**，综合分 **{fmt(best['confirmed_score'])}**（各次 {best['scores']}）")
    L += ['', '## 基线 B000（官方 cookbook 配置，3 次复测中位数）', '']
    bc = base.get('cells') or {}
    if bc:
        L += ['| 单元 | 交互性 P90 (tok/s/用户) | 输出 tok/s | TTFT p50 (s) | TTFT p90 (s) | TPOT p50 (ms) | 缓存命中 | 接受长度 |',
              '|---|---|---|---|---|---|---|---|']
        for cell in ['mt_c1', 'mt_c16', 'sharegpt_c128', 'agentx_c4']:
            v = bc.get(cell) or {}
            tp = v.get('tpot_p50')
            L.append(f"| {cell} | {fmt(v.get('interactivity_p90'), 1)} | {fmt(v.get('out_tok_s'), 1)} | {fmt(v.get('ttft_p50'))} | "
                     f"{fmt(v.get('ttft_p90'))} | {fmt(tp * 1000 if tp else None, 2)} | {fmt(v.get('cache_hit'))} | "
                     f"{fmt(v.get('spec_accept_len_gauge'), 2)} |")
        g, n = bc.get('gsm8k_dev') or {}, bc.get('needle') or {}
        L.append('')
        L.append(f"质量门基线：GSM8K train-dev 200 题准确率 {g.get('accuracy')}，长上下文 passkey {n.get('found')}/{n.get('n')}。")
    else:
        L.append('基线尚未完成。')
    L += ['', '## 排行榜（按确认分排序）', '',
          '| 配置 | 综合分 | 复测次数 | ' + ' | '.join(KEYS) + ' | 改动 |', '|---|---|---|' + '---|' * len(KEYS) + '---|']
    for r in lb[:25]:
        d = r.get('score_detail') or {}
        sp = r['spec']
        change = json.dumps({k: v for k, v in {'src': sp.get('src'), 'commit': (sp.get('commit') or '')[:10] or None,
                                               'args': sp.get('args') or None, 'env': sp.get('env') or None}.items() if v},
                            ensure_ascii=False)
        L.append(f"| {r['id']} | {fmt(r['confirmed_score']) if r['confirmed_score'] is not None else '初筛 ' + fmt(r.get('screen_score'))} | {r['n_reps']}{'，有失败' if r['any_failed'] else ''} | "
                 + ' | '.join(fmt(d.get(k)) for k in KEYS) + f' | `{change[:180]}` |')
    L += ['', '## 全部试验（时间顺序）', '', '| 试验 | 状态 | 分数 | 启动 (s) | 门禁 | 假设 |', '|---|---|---|---|---|---|']
    for r in rs:
        g = r.get('gates') or {}
        gd = '; '.join(x for x in [g.get('gsm8k_dev_detail'), g.get('needle_detail'), '; '.join(g.get('perf_errors') or [])] if x)
        L.append(f"| {r['id']} | {r.get('status')} | {fmt(r.get('score'))} | {fmt(r.get('startup_s'), 0)} | {gd[:120]} | "
                 f"{(r['spec'].get('hypothesis') or '')[:120]} |")
    rounds = sorted((OUT / 'rounds').glob('R*/summary.md'))
    if rounds:
        L += ['', '## Agent 轮次摘要（最近 8 轮）', '']
        for p in rounds[-8:]:
            L += [f'### {p.parent.name}', '', p.read_text()[:2500].strip(), '']
    L += ['', f'原始结果：`{OUT}`（trials/<id>/result.json、engine.log、各单元请求明细；rounds/<R>/ 为 Agent 记录）。', '']
    DOCS.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('\n'.join(L))


if __name__ == '__main__':
    write_report()
    print(REPORT)
