#!/usr/bin/env python3
"""The gate: one command, five checks, and the 0/1/2 contract.

    python training/loop_gate.py --metrics m.json --baseline b.json

Exit 0 means every clause held, 1 means one did not, 2 means the inputs could
not be read. That is ``stage_gate.py``'s contract, kept exactly, so a scheduler
treats a loop gate and a stage gate the same way.

The five clauses are the ones an offline self-improvement candidate must pass
before a human may look at it:

  target      Wilson lower bound of the held-out repair rate beats the pinned
              baseline; the point estimate may not regress either
  regression  no new red suite, and the canary subset is not below its pin
  leakage     zero source rows (text or skeleton) in the evaluation split
  cost        p50 latency under the serving budget
  determinism two runs with the same inputs produced the same metric digest

A missing number is not a zero. Anything absent, non-numeric or internally
inconsistent is exit 2 with the field named, never a quiet pass.
"""

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from loop_schema import (  # noqa: E402
    EXIT_NAMES,
    EXIT_PASS,
    EXIT_UNREADABLE,
    EXIT_VETO,
    SCHEMA_VERSION,
    digest,
    now_iso,
    read_json,
    validate_gate,
    write_json,
)

DEFAULT_CONFIG = {
    "target": {"min_n": 20, "require_improvement": True},
    "regression": {"max_new_red": 0, "min_canary_pass_rate": None},
    "leakage": {"max": 0},
    "cost": {"max_p50_ms": 5.0},
    "determinism": {"required": True},
}


def wilson_lower(successes, n, z=1.96):
    """Lower bound of a binomial rate: the honest number for a small sample."""
    if n <= 0:
        return 0.0
    p = max(0.0, min(1.0, successes / float(n)))
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0.0, (centre - spread) / denom)


def _number(container, field, reasons, prefix, minimum=None):
    value = (container or {}).get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        reasons.append("unreadable: %s.%s is %r, expected a number"
                       % (prefix, field, value))
        return None
    if minimum is not None and value < minimum:
        reasons.append("unreadable: %s.%s is %r, expected >= %r"
                       % (prefix, field, value, minimum))
        return None
    return float(value)


def merge_config(config):
    merged = json.loads(json.dumps(DEFAULT_CONFIG))
    for section, values in (config or {}).items():
        if isinstance(values, dict) and isinstance(merged.get(section), dict):
            merged[section].update(values)
        else:
            merged[section] = values
    return merged


def evaluate(metrics, baseline, config=None, now=None):
    """Return a gate record: schema, exit, verdict, reasons, checks."""
    config = merge_config(config)
    reasons = []          # vetoes
    unreadable = []       # exit 2
    checks = {}

    target = (metrics or {}).get("target")
    if not isinstance(target, dict):
        unreadable.append("unreadable: metrics.target is missing")
        target = {}
    n = _number(target, "n", unreadable, "metrics.target", minimum=1)
    before = _number(target, "before", unreadable, "metrics.target")
    after = _number(target, "after", unreadable, "metrics.target")
    base_rate = _number(baseline or {}, "target_rate", unreadable, "baseline")
    if n is not None and after is not None and n < config["target"]["min_n"]:
        unreadable.append("unreadable: target.n %d is below min_n %d"
                          % (n, config["target"]["min_n"]))
    if n and after is not None and base_rate is not None and before is not None:
        successes = int(round(after * n))
        lower = wilson_lower(successes, n)
        improved = lower > base_rate
        regressed = after < before
        checks["target"] = {"n": int(n), "before": before, "after": after,
                            "wilson_lower": round(lower, 4),
                            "baseline_rate": base_rate,
                            "improved": improved, "regressed": regressed}
        if config["target"]["require_improvement"] and not improved:
            reasons.append(
                "target: wilson lower bound %.4f does not beat baseline %.4f "
                "(%d/%d)" % (lower, base_rate, successes, int(n)))
        if regressed:
            reasons.append("target: after %.4f is below before %.4f"
                           % (after, before))

    suites = (metrics or {}).get("suites")
    if not isinstance(suites, dict):
        unreadable.append("unreadable: metrics.suites is missing")
        suites = {}
    new_red = _number(suites, "new_red", unreadable, "metrics.suites",
                      minimum=0)
    canary = _number(suites, "canary_pass_rate", unreadable, "metrics.suites",
                     minimum=0)
    pin = (baseline or {}).get("canary_pass_rate")
    if pin is not None and not isinstance(pin, (int, float)):
        unreadable.append("unreadable: baseline.canary_pass_rate is %r"
                          % (pin,))
        pin = None
    if new_red is not None:
        if new_red > config["regression"]["max_new_red"]:
            reasons.append("regression: %d new red suites (max %d): %s"
                           % (new_red, config["regression"]["max_new_red"],
                              ",".join(suites.get("red") or [])[:200]))
        floor = config["regression"].get("min_canary_pass_rate")
        if pin is not None:
            floor = max(floor or 0.0, pin)
        if canary is not None and floor is not None and canary < floor:
            reasons.append("regression: canary pass rate %.4f below pin %.4f"
                           % (canary, floor))
        checks["regression"] = {"new_red": int(new_red), "canary_pass_rate": canary,
                                "canary_pin": pin,
                                "max_new_red": config["regression"]["max_new_red"]}

    leakage = _number(metrics or {}, "leakage", unreadable, "metrics",
                      minimum=0)
    if leakage is not None:
        checks["leakage"] = {"overlap": int(leakage),
                             "max": config["leakage"]["max"]}
        if leakage > config["leakage"]["max"]:
            reasons.append("leakage: %d source rows in the eval split (max %d)"
                           % (leakage, config["leakage"]["max"]))

    cost = _number(metrics or {}, "cost_ms_p50", unreadable, "metrics",
                   minimum=0)
    if cost is not None:
        checks["cost"] = {"p50_ms": cost, "max_p50_ms": config["cost"]["max_p50_ms"]}
        if cost > config["cost"]["max_p50_ms"]:
            reasons.append("cost: p50 %.3f ms exceeds budget %.3f ms"
                           % (cost, config["cost"]["max_p50_ms"]))

    runs = (metrics or {}).get("runs")
    if not isinstance(runs, list) or len(runs) < 2:
        if config["determinism"]["required"]:
            unreadable.append("unreadable: metrics.runs needs two run digests")
    else:
        same = len(set(map(str, runs))) == 1
        checks["determinism"] = {"runs": [str(r) for r in runs], "same": same}
        if not same:
            reasons.append("determinism: two runs disagree (%s)"
                           % ", ".join(str(r)[:12] for r in runs))

    if unreadable:
        code = EXIT_UNREADABLE
        all_reasons = unreadable + reasons
    elif reasons:
        code = EXIT_VETO
        all_reasons = reasons
    else:
        code = EXIT_PASS
        all_reasons = []
    record = {
        "schema": SCHEMA_VERSION,
        "at": now_iso(now),
        "exit": code,
        "verdict": EXIT_NAMES[code],
        "reasons": all_reasons,
        "checks": checks,
        "metrics_digest": digest(metrics or {}),
        "baseline_digest": digest(baseline or {}),
        "config_digest": digest(config),
    }
    return validate_gate(record)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--out", default="", help="write the gate record here")
    args = ap.parse_args(argv)

    try:
        metrics = read_json(args.metrics)
        baseline = read_json(args.baseline)
        config = read_json(args.config) if args.config else None
    except (OSError, ValueError) as exc:
        record = {"schema": SCHEMA_VERSION, "exit": EXIT_UNREADABLE,
                  "verdict": EXIT_NAMES[EXIT_UNREADABLE],
                  "reasons": ["unreadable: %s" % exc], "checks": {}}
        print(json.dumps(record, indent=1, sort_keys=True))
        return EXIT_UNREADABLE
    record = evaluate(metrics, baseline, config)
    if args.out:
        write_json(args.out, record)
    print(json.dumps(record, indent=1, sort_keys=True))
    return record["exit"]


if __name__ == "__main__":
    sys.exit(main())
