#!/usr/bin/env python3
"""Shared helpers for the IIMT benchmarks."""
import json
import math
import random


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=12345):
    """Percentile bootstrap CI for the mean of paired differences."""
    values = list(values)
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def paired_diffs(a, b):
    return [x - y for x, y in zip(a, b)]


def ratio_reduction(base, arm):
    return 1.0 - (arm / base) if base > 0 else 0.0


def fmt_pct(x):
    return "%.1f%%" % (100.0 * x)


def fmt_ci(ci):
    return "[%+.3f, %+.3f]" % ci


def dump_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


def parse_question_date(s):
    """'2023/04/10 (Mon) 23:07' -> epoch seconds (float)."""
    import datetime as dt
    date_part, time_part = s.split(" (")[0], s.split(") ")[1]
    d = dt.datetime.strptime(date_part + " " + time_part, "%Y/%m/%d %H:%M")
    return d.replace(tzinfo=dt.timezone.utc).timestamp()


def norm_answer_tokens(answer):
    import re
    return [t for t in re.findall(r"[a-z0-9]+", str(answer).lower()) if len(t) > 2]


def token_coverage(text, tokens):
    if not tokens:
        return 0.0
    low = text.lower()
    return sum(1 for t in tokens if t in low) / len(tokens)


def geometric_mean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0
