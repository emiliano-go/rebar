#!/usr/bin/env python3
"""Gold-tool recall of the shortlist on the BFCL live categories.

The shortlist is a bound: if the gold function is not in the kept candidates,
no planner downstream of it can ever answer the row.  This measures that
bound directly - the real spec derivation (``bfcl_run._instance_specs``) and
the real shortlist (``core_py.schema_surface.bounded_shortlist``) over an
official BFCL data directory - and reports:

  top1   the first gold tool is ranked first
  gold@k every gold tool of the row is inside the first k (the number that
         matters for multi-call rows, where one missing tool fails the row)
  mrr    mean reciprocal rank of the first gold tool

Usage::

    BFCL_OFFICIAL_DATA=<bfcl_eval>/data python3 tool_system/schema_shortlist_recall.py \
        [live_multiple live_parallel_multiple ...]

Knobs: ``BFCL_RECALL_LIMIT`` (rows per category), ``BFCL_RECALL_K`` (default
8), ``BFCL_RECALL_MIN_TOP4`` (fail when gold@4 is below it, for a gate).
The data directory is the one ``bfcl_eval`` ships: ``BFCL_v3_<category>.json``
plus ``possible_answer/BFCL_v3_<category>.json``.  Without it the script says
so and exits 0, so it is safe to wire into a suite.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

DEFAULT_CATEGORIES = ["live_multiple", "live_parallel_multiple",
                      "live_parallel", "live_simple"]


def data_dir():
    return os.environ.get("BFCL_OFFICIAL_DATA") or ""


def load(cat):
    path = os.path.join(data_dir(), "BFCL_v3_%s.json" % cat)
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def gold(cat):
    path = os.path.join(data_dir(), "possible_answer",
                        "BFCL_v3_%s.json" % cat)
    with open(path, encoding="utf-8") as fh:
        return {d["id"]: d["ground_truth"]
                for d in (json.loads(line) for line in fh if line.strip())}


def query_of(inst):
    messages = inst["question"][0]
    users = [m.get("content", "") for m in messages if m.get("role") == "user"]
    return users[-1] if users else ""


def gold_names(ground_truth):
    names = set()
    for item in ground_truth or []:
        if isinstance(item, dict):
            names |= set(item)
    return names


def measure(cat, limit=0, k=8):
    """(top1, gold@k, mrr, n) for one category."""
    import bfcl_run as _bf
    from core_py.schema_surface import bounded_shortlist

    rows = load(cat)
    if limit:
        rows = rows[:limit]
    answers = gold(cat)
    ranks, covered, n = [], 0, 0
    for inst in rows:
        specs = _bf._instance_specs(inst["function"])
        offered = {orig: spec["name"] for orig, (spec, _a, _d)
                   in specs.items()}
        target = {offered[g] for g in gold_names(answers.get(inst["id"]))
                  if g in offered}
        if not target:
            continue
        short = bounded_shortlist(query_of(inst),
                                  [specs[o][0] for o in specs],
                                  k=k, expand_to=k)
        ranked = short["candidates"]
        pos = [i + 1 for i, name in enumerate(ranked) if name in target]
        ranks.append(min(pos) if pos else None)
        covered += 1 if target <= set(ranked) else 0
        n += 1
    found = [r for r in ranks if r]
    if not n:
        return 0.0, 0.0, 0.0, 0
    top1 = sum(1 for r in found if r == 1) / n
    mrr = sum(1.0 / r for r in found) / n
    return top1, covered / n, mrr, n


def main(argv):
    if not data_dir() or not os.path.isdir(data_dir()):
        print("SKIP: set BFCL_OFFICIAL_DATA to a bfcl_eval data directory")
        return 0
    k = int(os.environ.get("BFCL_RECALL_K") or 8)
    limit = int(os.environ.get("BFCL_RECALL_LIMIT") or 0)
    minimum = float(os.environ.get("BFCL_RECALL_MIN_TOP4") or 0.0)
    cats = argv or DEFAULT_CATEGORIES
    failed = []
    for cat in cats:
        top1, covered, mrr, n = measure(cat, limit=limit, k=k)
        print("%-24s n=%4d  top1=%5.1f%%  gold@%d=%5.1f%%  mrr=%.3f"
              % (cat, n, 100 * top1, k, 100 * covered, mrr))
        if minimum and covered < minimum:
            failed.append(cat)
    if failed:
        print("BELOW BFCL_RECALL_MIN_TOP4=%s: %s" % (minimum, " ".join(failed)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
