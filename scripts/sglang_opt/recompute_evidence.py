#!/usr/bin/env python3
"""Read sanitized historical evidence and recompute independent repetition medians."""
import argparse
import json
from pathlib import Path
from repetition_score import repetition_summary, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parents[2] / 'docs/release/numeric-evidence.json')
    args = parser.parse_args()
    evidence = json.loads(args.input.read_text())
    groups = {}
    excluded = []
    for trial in evidence['trials']:
        if trial['status'] != 'OK' or trial['tier'] == 'screen' or trial['id'].startswith('B') or trial['id'].endswith('_full'):
            excluded.append(trial['id'])
            continue
        groups.setdefault(trial['confirms'] or trial['id'], []).append(trial)
    results = {key: repetition_summary(records, evidence['baseline']['cells'], score) for key, records in groups.items()}
    print(json.dumps({'notice': 'Historical recalculation, not a new benchmark. Check quality, failures and metadata before selecting a candidate.',
                      'excluded_records': excluded, 'groups': results}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
