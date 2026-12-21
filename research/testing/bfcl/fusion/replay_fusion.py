#!/usr/bin/env python3
"""Replay call-fusion rules on stored baseline calls with the official checker.

No model runs: the baseline rows already hold the rendered calls, so a rule
can be scored by re-checking its output with the same ``ast_checker`` the
official runner uses.  This is a design instrument for choosing a general
fusion guard; the real before/after numbers come from ``bfcl_official.py``.

Usage:
  /data/agent-work/bfcl-venv/bin/python replay_fusion.py \
      --baseline <baseline.json> [--rules merge,merge_guard_ground,...]
"""
import argparse
import json
import os
import sys
import types

DATA = os.environ.get(
    "BFCL_OFFICIAL_DATA",
    "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

CATEGORIES = ["simple", "multiple", "parallel", "parallel_multiple",
              "java", "javascript", "live_simple", "live_multiple",
              "live_parallel", "live_parallel_multiple"]


def _load_checker():
    sys.path.insert(0, os.path.join(ROOT, "tool_system"))
    import bfcl_eval  # noqa: F401
    if "bfcl_eval.constants.model_config" not in sys.modules:
        stub = types.ModuleType("bfcl_eval.constants.model_config")

        class _Config:
            underscore_to_dot = False
        stub.MODEL_CONFIG_MAPPING = {"rebar": _Config()}
        sys.modules["bfcl_eval.constants.model_config"] = stub
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    return ast_checker


def _rows(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _key(v):
    return json.dumps(v, sort_keys=True, default=str)


def _grounded(value, low):
    text = value if isinstance(value, str) else _key(value)
    text = str(text).lower().strip()
    return bool(text) and text in low


def _nonempty(v):
    return v not in (None, "", [], {})


def _compatible_conflict(cur, value, args, low):
    """Whether a conflicting binding is explainable as a fragment artifact.

    A conflict is compatible when one side is not grounded in the turn (the
    other side is evidence), when one value contains the other (a spill of
    the same mention), or when the new value repeats another argument of the
    same call (a re-read of one clause, not a second request).
    """
    g_cur, g_new = _grounded(cur, low), _grounded(value, low)
    if g_cur != g_new:
        return True
    a, b = str(cur).lower().strip(), str(value).lower().strip()
    if a and b and (a in b or b in a):
        return True
    if g_new and any(_key(v) == _key(value) for k, v in args.items()):
        return True
    return False


def _merge(calls, query, guard):
    """Fuse calls of one function into one, under a structural guard.

    Returns ``(calls, fused)``.  ``guard`` is one of:
      none   union every same-name group (the measured prototype)
      ground only fuse when every conflicting argument keeps at most one
             value grounded in the turn
      near   only fuse calls that agree on all but at most one argument
      both   ground and near
    """
    low = (query or "").lower()
    by_name = {}
    for call in calls:
        for name, args in call.items():
            by_name.setdefault(name, []).append(args)
    out = list(calls)
    fused = 0
    for name, argsets in by_name.items():
        if len(argsets) < 2:
            continue
        if guard in ("near", "both"):
            # pairwise: the argument-name sets may differ, but no pair may
            # disagree on two arguments with different non-empty values
            ok_near = True
            for i in range(len(argsets)):
                for j in range(i + 1, len(argsets)):
                    a, b = argsets[i], argsets[j]
                    conflicts = 0
                    for arg in set(a) & set(b):
                        if _nonempty(a[arg]) and _nonempty(b[arg]) \
                                and _key(a[arg]) != _key(b[arg]):
                            conflicts += 1
                    if conflicts > 1:
                        ok_near = False
                        break
                if not ok_near:
                    break
            if not ok_near:
                continue
        merged, unresolved = {}, False
        for args in argsets:
            for arg, value in args.items():
                if not _nonempty(value):
                    continue
                cur = merged.get(arg)
                if cur is None:
                    merged[arg] = value
                    continue
                if _key(cur) == _key(value):
                    continue
                g_cur, g_new = _grounded(cur, low), _grounded(value, low)
                if guard == "compat":
                    if _compatible_conflict(cur, value, args, low):
                        if g_new and not g_cur:
                            merged[arg] = value
                        continue
                    unresolved = True
                    continue
                if g_new and not g_cur:
                    merged[arg] = value
                elif g_cur and not g_new:
                    pass
                elif g_cur and g_new:
                    unresolved = True
                # neither grounded: keep the first reading
        if guard in ("ground", "both", "compat") and unresolved:
            continue
        kept = [c for c in out if set(c) != {name}]
        out = [{name: merged}] + kept
        fused += 1
    return out, fused


RULES = {
    "merge": "none",
    "merge_guard_ground": "ground",
    "merge_guard_near": "near",
    "merge_guard_both": "both",
    "merge_guard_compat": "compat",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ast_checker = _load_checker()
    base = json.load(open(args.baseline, encoding="utf-8"))
    rules = [r for r in args.rules.split(",") if r]
    report = {}
    for category in CATEGORIES:
        rows = base.get("rows", {}).get(category)
        if not rows:
            continue
        instances = {i["id"]: i for i in _rows(
            os.path.join(DATA, "BFCL_v3_%s.json" % category))}
        possible = {}
        ppath = os.path.join(DATA, "possible_answer",
                             "BFCL_v3_%s.json" % category)
        if os.path.exists(ppath):
            possible = {d["id"]: d["ground_truth"] for d in _rows(ppath)}
        language = ("Java" if category == "java" else
                    "JavaScript" if category == "javascript" else "Python")
        base_ok = sum(1 for r in rows if r["valid"])
        entry = {"n": len(rows), "baseline": base_ok}
        for rule in rules:
            ok = 0
            gained, lost, changed = [], [], 0
            for row in rows:
                inst = instances[row["id"]]
                query = inst["question"][0][-1]["content"]
                calls, fused = _merge(row["calls"], query, RULES[rule])
                changed += 1 if fused else 0
                if fused:
                    check = ast_checker(inst["function"], calls,
                                        possible.get(row["id"], []), language,
                                        category, "rebar")
                    valid = bool(check.get("valid"))
                else:
                    valid = row["valid"]
                ok += 1 if valid else 0
                if valid and not row["valid"]:
                    gained.append(row["id"])
                if row["valid"] and not valid:
                    lost.append(row["id"])
            entry[rule] = {"correct": ok, "accuracy": ok / max(1, len(rows)),
                           "fused_rows": changed,
                           "gained": gained, "lost": lost}
        report[category] = entry
        print("%-22s n=%4d base=%4d" % (category, entry["n"], entry["baseline"]),
              end="")
        for rule in rules:
            e = entry[rule]
            print("  %s=%d(%+d/-%d,%d)" % (
                rule, e["correct"], len(e["gained"]), len(e["lost"]),
                e["fused_rows"]), end="")
        print()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
