"""Aggregate independent repetitions, never medians of trial-level summaries."""
import math
import statistics

SCORE_METRICS = [
    ('mt_c1', 'interactivity_p90', +1),
    ('mt_c16', 'interactivity_p90', +1),
    ('mt_c16', 'out_tok_s', +1),
    ('sharegpt_c128', 'out_tok_s', +1),
    ('agentx_c4', 'interactivity_p90', +1),
]
SCREEN_METRICS = [m for m in SCORE_METRICS if m[0] != 'agentx_c4']


def score(cells, base_cells, metrics=None):
    """Geometric mean of per-metric ratios vs baseline; returns (score, detail)."""
    metrics = metrics or SCORE_METRICS
    detail, logs = {}, []
    for cell, m, d in metrics:
        v = (cells.get(cell) or {}).get(m)
        b = (base_cells.get(cell) or {}).get(m)
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in (v, b)):
            detail[f'{cell}.{m}'] = None
            continue
        r = (v / b) if d > 0 else (b / v)
        detail[f'{cell}.{m}'] = round(r, 4)
        logs.append(math.log(r))
    if len(logs) != len(metrics):
        return None, detail
    return round(math.exp(sum(logs) / len(logs)), 4), detail



def repetition_summary(records, base_cells, score_fn):
    scores, errors = [], []
    for record in records:
        repetitions = record.get('reps_raw')
        if not isinstance(repetitions, list) or not repetitions:
            errors.append(f"{record.get('id')}: missing independent repetitions")
            continue
        for index, cells in enumerate(repetitions):
            try:
                value, _ = score_fn(cells, base_cells)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError('invalid score')
                scores.append(value)
            except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
                errors.append(f"{record.get('id')}: invalid repetition {index}")
    return {
        'scores': sorted(scores),
        'n_reps': len(scores),
        # An incomplete record must not silently improve the leaderboard.
        'confirmed_score': statistics.median(scores) if scores and not errors else None,
        'aggregation_errors': errors,
    }
