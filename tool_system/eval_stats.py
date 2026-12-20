#!/usr/bin/env python3
"""Repeated-evaluation statistics: noise, confidence and power awareness.

One BFCL run is a sample: at n=20 a two-point difference is noise.  This
module turns repeated runs into an interval and says what effect the sample
could detect at all, so a report never claims a move the design cannot see.

Usage::

    python tool_system/eval_stats.py run1.json run2.json run3.json
    python tool_system/eval_stats.py --base base-*.json --after after-*.json

Each file is a summary written by ``bfcl_official.py`` (``sections`` and
``categories``).  With two groups the per-category delta is printed and marked
``noise`` when it is inside the minimum detectable effect of the sample.
"""
import argparse
import glob
import json
import math
import os
import statistics
import sys

CONF_Z = 1.96


def load_summary(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def values(summary, key=None):
    """The named metrics of one summary: sections first, then categories."""
    out = {}
    for name, value in (summary.get("sections") or {}).items():
        out[name] = float(value)
    for name, got in (summary.get("categories") or {}).items():
        if isinstance(got, dict) and "accuracy" in got:
            out[name] = float(got["accuracy"])
    return out if key is None else {key: out[key]} if key in out else {}


def mean_ci(samples, z=CONF_Z):
    """Mean and 95% normal interval of repeated runs.

    Returns ``{"n", "mean", "sd", "se", "lo", "hi"}``; a single run has no
    interval (lo = hi = mean) rather than a fake one.
    """
    xs = [float(x) for x in samples]
    n = len(xs)
    mean = statistics.fmean(xs) if xs else 0.0
    if n < 2:
        return {"n": n, "mean": mean, "sd": 0.0, "se": 0.0,
                "lo": mean, "hi": mean}
    sd = statistics.stdev(xs)
    se = sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "se": se,
            "lo": max(0.0, mean - z * se), "hi": min(1.0, mean + z * se)}


def mde(p, n, repeats=1, z_alpha=CONF_Z, power=0.84):
    """Smallest effect detectable at ``power`` (80% by default).

    The standard two-sided approximation ``(z_alpha + z_power) * se`` for a
    proportion ``p`` measured on ``n`` instances, ``repeats`` times.  Use it
    to label a difference as noise before believing it.
    """
    if n <= 0:
        return 1.0
    se = math.sqrt(max(p * (1.0 - p), 1e-9) / (n * max(1, repeats)))
    return (z_alpha + power) * se


def _metric_n(summary, key):
    """Instances behind one metric in a summary (for the power estimate)."""
    got = (summary.get("categories") or {}).get(key)
    if isinstance(got, dict) and got.get("total_count"):
        return int(got["total_count"])
    return 20


def compare(base, after, z=CONF_Z):
    """Per-metric delta between two repeated groups, with a noise verdict.

    ``base``/``after`` are lists of summaries.  A metric is compared only
    when both groups ran it.  The verdict uses the pooled standard error and
    the minimum detectable effect at the base rate, so ``noise`` is an honest
    "this sample cannot tell" rather than a claim of no effect.
    """
    bvals, avals = {}, {}
    for summary in base:
        for k, v in values(summary).items():
            bvals.setdefault(k, []).append(v)
    for summary in after:
        for k, v in values(summary).items():
            avals.setdefault(k, []).append(v)
    rows = []
    for key in sorted(set(bvals) & set(avals)):
        b = mean_ci(bvals[key], z)
        a = mean_ci(avals[key], z)
        delta = a["mean"] - b["mean"]
        se = math.sqrt(b["se"] ** 2 + a["se"] ** 2) or 1e-12
        need = mde(b["mean"], _metric_n(base[0], key), len(bvals[key]))
        verdict = ("noise" if abs(delta) < need
                   else ("up" if delta > 0 else "down"))
        rows.append({"metric": key, "base": b["mean"], "after": a["mean"],
                     "delta": delta, "se": se, "mde": need,
                     "verdict": verdict, "base_n": len(bvals[key]),
                     "after_n": len(avals[key])})
    return rows


def _expand(patterns):
    out = []
    for pat in patterns or []:
        hits = sorted(glob.glob(pat))
        out.extend(hits or ([pat] if os.path.exists(pat) else []))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="*", help="summary JSON files")
    ap.add_argument("--base", nargs="*", default=[],
                    help="baseline summaries (globs ok)")
    ap.add_argument("--after", nargs="*", default=[],
                    help="after summaries (globs ok)")
    ap.add_argument("--z", type=float, default=CONF_Z)
    args = ap.parse_args(argv)
    if args.base or args.after:
        base = [load_summary(p) for p in _expand(args.base)]
        after = [load_summary(p) for p in _expand(args.after)]
        if not base or not after:
            raise SystemExit("both --base and --after need at least one run")
        print("%-24s %7s %7s %7s %7s %6s" %
              ("metric", "base", "after", "delta", "mde", "verdict"))
        for row in compare(base, after, args.z):
            print("%-24s %6.2f%% %6.2f%% %+6.2f %6.2f %6s" %
                  (row["metric"], 100 * row["base"], 100 * row["after"],
                   100 * row["delta"], 100 * row["mde"], row["verdict"]))
        return 0
    runs = _expand(args.runs)
    if not runs:
        raise SystemExit("give at least one summary JSON")
    groups = {}
    for path in runs:
        for k, v in values(load_summary(path)).items():
            groups.setdefault(k, []).append(v)
    print("%-24s %7s %7s %7s %6s" % ("metric", "mean", "lo", "hi", "n"))
    for key in sorted(groups):
        ci = mean_ci(groups[key], args.z)
        print("%-24s %6.2f%% %6.2f%% %6.2f%% %6d" %
              (key, 100 * ci["mean"], 100 * ci["lo"], 100 * ci["hi"], ci["n"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
