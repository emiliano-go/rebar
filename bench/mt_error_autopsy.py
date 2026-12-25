#!/usr/bin/env python3
"""Bucket BFCL multi-turn failures by the first bad turn's call pattern."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

_CALL = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\(")


def _names(seq):
    out = []
    for item in seq or ():
        text = str(item)
        match = _CALL.match(text)
        out.append(match.group(1) if match else text.split("(")[0].strip())
    return out


def _flatten(steps):
    out = []
    for step in steps or ():
        if isinstance(step, (list, tuple)):
            out.extend(str(x) for x in step)
        else:
            out.append(str(step))
    return out


def classify(row):
    marks = row.get("turn_marks") or []
    first = None
    for mark in marks:
        if not mark.get("exact"):
            first = mark
            break
    if first is None:
        return "no_turn_mark"
    want = [str(x) for x in (first.get("want") or ())]
    steps = first.get("steps") or []
    got = _flatten(steps)
    if not got:
        return "empty_turn"
    if got == want:
        return "step_split_or_state"
    wn, gn = _names(want), _names(got)
    if wn == gn:
        return "wrong_args"
    if sorted(wn) == sorted(gn):
        return "wrong_order"
    wset, gset = set(wn), set(gn)
    if gset < wset:
        return "missing_call"
    if wset < gset:
        return "extra_call"
    if wset != gset and len(wn) == len(gn):
        return "wrong_method"
    if wset != gset:
        return "wrong_method_or_mix"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()
    data = json.load(open(args.json))
    rows = data.get("rows") or {}
    counts = Counter()
    by_error = defaultdict(Counter)
    examples = defaultdict(list)
    total = 0
    for category, items in rows.items():
        if not str(category).startswith("multi_turn"):
            continue
        for row in items:
            if row.get("valid"):
                continue
            total += 1
            err = str(row.get("error_type") or "unknown").split(":")[-1]
            bucket = classify(row)
            counts[bucket] += 1
            by_error[err][bucket] += 1
            if len(examples[bucket]) < args.examples:
                first = next((m for m in row.get("turn_marks", [])
                              if not m.get("exact")), {})
                examples[bucket].append({
                    "id": row.get("id"), "error": err,
                    "want": first.get("want"), "steps": first.get("steps")})
    out = {"json": args.json, "failed": total,
           "buckets": counts.most_common(),
           "by_error": {k: v.most_common() for k, v in by_error.items()},
           "examples": dict(examples)}
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
