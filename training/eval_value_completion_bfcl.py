#!/usr/bin/env python3
"""Compare two BFCL official runs at argument granularity.

The official checker reports one bit per row.  A value-completion change
usually fixes or breaks a single argument, so the row score hides both the
gain and the damage.  This script reads two summary JSONs written by
``tool_system/bfcl_official.py`` (same data, same harness) and reports, per
category:

* exact-match before/after and the row delta,
* argument accuracy against the official ``possible_answer`` alternatives
  (type-aware equality: numbers compare numerically, lists element-wise,
  dicts key-wise),
* how many arguments were fixed, broken or left neutral by the change.

It is a measurement tool: it reads eval answers to score a run, never to
train anything.

Usage:
    python training/eval_value_completion_bfcl.py \
        --before /data/agent-work/tmp/value-before-full.json \
        --after /data/agent-work/tmp/value-after-full.json \
        --data /data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def values_equal(got, gold) -> bool:
    """The BFCL alternative comparison, tolerant of JSON scalar drift."""
    if isinstance(gold, bool):
        return isinstance(got, bool) and got == gold
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        try:
            return abs(float(got) - float(gold)) < 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(gold, list):
        return isinstance(got, list) and len(got) == len(gold) and all(
            values_equal(a, b) for a, b in zip(got, gold))
    if isinstance(gold, dict):
        return isinstance(got, dict) and set(got) == set(gold) and all(
            values_equal(got[k], gold[k]) for k in gold)
    if gold is None:
        return got is None
    return str(got).strip().lower() == str(gold).strip().lower()


def accepted(value, alternatives) -> bool:
    alts = alternatives if isinstance(alternatives, list) else [alternatives]
    return any(values_equal(value, alt) for alt in alts)


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def possible_answers(data_dir, category):
    path = os.path.join(data_dir, "possible_answer",
                        "BFCL_v3_%s.json" % category)
    if not os.path.exists(path):
        return {}
    return {row["id"]: row["ground_truth"] for row in load_jsonl(path)}


def score_args(rows, possible):
    """(correct, total, fixed, broken) over the gold argument slots."""
    correct = total = fixed = broken = 0
    for row in rows:
        gold_calls = possible.get(row["id"], [])
        calls = row.get("calls") or []
        for ci, gold_call in enumerate(gold_calls):
            if not isinstance(gold_call, dict):
                continue
            call = calls[ci] if ci < len(calls) else {}
            for name, gold_args in gold_call.items():
                args = call.get(name, {}) if isinstance(call, dict) else {}
                for arg, alternatives in gold_args.items():
                    total += 1
                    ok = arg in args and accepted(args[arg], alternatives)
                    correct += 1 if ok else 0
    return correct, total


def compare(before_rows, after_rows, possible):
    """Per-argument transitions between two runs of the same rows."""
    after = {row["id"]: row for row in after_rows}
    fixed = broken = neutral = 0
    for row in before_rows:
        new = after.get(row["id"])
        if new is None:
            continue
        gold_calls = possible.get(row["id"], [])
        old_calls = row.get("calls") or []
        new_calls = new.get("calls") or []
        for ci, gold_call in enumerate(gold_calls):
            if not isinstance(gold_call, dict):
                continue
            old_call = old_calls[ci] if ci < len(old_calls) else {}
            new_call = new_calls[ci] if ci < len(new_calls) else {}
            for name, gold_args in gold_call.items():
                old_args = old_call.get(name, {}) if isinstance(old_call,
                                                                dict) else {}
                new_args = new_call.get(name, {}) if isinstance(new_call,
                                                                dict) else {}
                for arg, alternatives in gold_args.items():
                    was = arg in old_args and accepted(old_args[arg],
                                                      alternatives)
                    now = arg in new_args and accepted(new_args[arg],
                                                       alternatives)
                    if was and not now:
                        broken += 1
                    elif now and not was:
                        fixed += 1
                    elif was and now:
                        neutral += 1
    return fixed, broken, neutral


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--data", default=os.environ.get(
        "BFCL_OFFICIAL_DATA",
        "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/"
        "bfcl_eval/data"))
    ap.add_argument("--categories", nargs="*", default=None)
    args = ap.parse_args()

    before = json.load(open(args.before, encoding="utf-8"))
    after = json.load(open(args.after, encoding="utf-8"))
    cats = args.categories or list(before["rows"])
    print("%-16s %7s %7s %5s | %9s %9s %7s | %s" % (
        "category", "bef", "aft", "rows", "arg-bef", "arg-aft", "args",
        "arg fixed/broken"))
    for cat in cats:
        if cat not in before["rows"] or cat not in after["rows"]:
            continue
        possible = possible_answers(args.data, cat)
        b_rows, a_rows = before["rows"][cat], after["rows"][cat]
        b_correct, b_total = score_args(b_rows, possible)
        a_correct, a_total = score_args(a_rows, possible)
        fixed, broken, _neutral = compare(b_rows, a_rows, possible)
        b_exact = sum(1 for row in b_rows if row.get("valid"))
        a_exact = sum(1 for row in a_rows if row.get("valid"))
        print("%-16s %4d/%-3d %4d/%-3d %+5d | %5.3f %5.3f %7d | %+d/%+d" % (
            cat, b_exact, len(b_rows), a_exact, len(a_rows),
            a_exact - b_exact, b_correct / max(1, b_total),
            a_correct / max(1, a_total), b_total, fixed, broken))
    return 0


if __name__ == "__main__":
    sys.exit(main())
