"""Shared arithmetic for benchmark reports.

One place for rates, Wilson intervals, conditional rungs and provenance
counting so every runner reports the same shape.
"""
import math
from collections import Counter


def ratio(k, n):
    return (float(k) / n) if n else None


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k/n; (None, None) when n is zero."""
    if not n:
        return (None, None)
    p = float(k) / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def score(k, n):
    lo, hi = wilson(k, n)
    return {"hits": k, "n": n, "rate": ratio(k, n), "wilson": [lo, hi]}


def ladder(route_ok, action_ok, args_ok, total,
           ir_pass=None, ir_total=None):
    return {
        "total": total,
        "route": score(route_ok, total),
        "action": score(action_ok, total),
        "args": score(args_ok, total),
        "conditional": {
            "action_given_route": ratio(action_ok, route_ok),
            "args_given_action": ratio(args_ok, action_ok),
            "args_given_route": ratio(args_ok, route_ok),
        },
        "irrelevance": (score(ir_pass or 0, ir_total)
                        if ir_total is not None else None),
    }


def make_provenance():
    return {k: Counter() for k in ("route", "action", "fields", "gate")}


def add_provenance(counts, result):
    if not isinstance(result, dict):
        return
    prov = result.get("provenance")
    if not isinstance(prov, dict):
        return
    for key in counts:
        counts[key][str(prov.get(key, "unknown"))] += 1


def provenance_summary(counts):
    return {k: dict(v) for k, v in counts.items() if v}
