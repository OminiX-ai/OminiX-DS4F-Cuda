"""Extra 1214 probes, never part of benchmark timing or a substitute for bench.check."""
import math

import bench


def capture(checks):
    """Replay the same full prompts. Compare scores only along the common output prefix."""
    rows = []
    for case in checks:
        row = {"id": case["id"]}
        rows.append(row)
        try:
            answer = bench.api("generate", dict(
                input_ids=case["prompt_ids"],
                sampling_params={"temperature": 0, "max_new_tokens": 16},
                return_logprob=True, top_logprobs_num=5, return_text_in_logprobs=False,
            ))
            meta = answer["meta_info"]
            ids = answer["output_ids"]
            if meta["prompt_tokens"] != len(case["prompt_ids"]) or not ids:
                raise ValueError("unexpected input or empty output")
            # Save only IDs and finite scores, never arbitrary server responses.
            top = [[[int(x[1]), float(x[0])] for x in step[:5]
                    if x[0] is not None and math.isfinite(float(x[0]))]
                   for step in meta["output_top_logprobs"]]
            if len(top) != len(ids):
                raise ValueError("unaligned token scores")
            row.update(tokens=ids, top=top, reproduced=ids == case["tokens"])
        except (OSError, KeyError, TypeError, IndexError, ValueError) as exc:
            row["unavailable"] = type(exc).__name__
    return rows


def split_point(left, right):
    return next((i for i, (a,b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


def gap(trace, case, position, a, b):
    """Log P(a)-log P(b) on the same history. This is not an absolute logit."""
    entry = next((x for x in trace if x["id"] == case["id"]), {})
    tokens = entry.get("tokens", [])
    if (len(tokens) <= position or tokens[:position+1] != case["tokens"][:position+1]
            or len(entry.get("top", [])) <= position):
        return None
    scores = dict(entry["top"][position])
    if a not in scores or b not in scores:
        return None
    return scores[a] - scores[b]


def compare(left, right):
    rows = []
    if len(left["checks"]) != 5 or len(right["checks"]) != 5:
        raise ValueError("incomplete 1214 comparison")
    for x, y in zip(left["checks"], right["checks"]):
        if x["id"] != y["id"] or not x["prompt_ids"] or x["prompt_ids"] != y["prompt_ids"]:
            raise ValueError("input IDs differ")
        a, b = x["tokens"], y["tokens"]
        if not a or not b:
            raise ValueError("missing output")
        if a == b:
            continue
        i = split_point(a,b)
        u = a[i] if i < len(a) else None
        v = b[i] if i < len(b) else None
        rows.append(dict(case=x["id"], position=i+1, a=u, b=v,
                         gap_a=gap(left.get("trace", []), x, i, u, v),
                         gap_b=gap(right.get("trace", []), y, i, u, v)))
    return dict(left=left["id"], right=right["id"], equal=5-len(rows), differences=rows)
