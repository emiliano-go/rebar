#!/usr/bin/env python3
"""Queue simulation for finding 17, driven by the measured step curve.

The finding quotes `prototypes/super-decode/decode-model/serving_queue.py`,
which is not in the repository, so this file re-derives it and runs it over
the T(n) measured on the real decoder by `servegate` instead of a fitted
constant.

Model: Poisson arrivals of single rows (one row = one session's next token),
FIFO queue, one server. A step takes up to `cap` rows at once and costs
T(rows) from the measured curve; all rows in the step finish together. Rows
arriving during a step wait for the next one. Latency = wait + service.

T(n) is interpolated linearly between measured points and capped at the
largest measured n (the decoder refuses more than one band, so cap 64 is the
real maximum for a single weight pass).

Usage:
  serving_queue.py --curve t1 [--offered 1000,3000,5000] [--seconds 60]
"""
import argparse
import bisect
import heapq
import json
import random
import statistics

# Measured band-major step WALL time in milliseconds (servegate, real
# checkpoint, 3 reps).  n -> ms.  Wall, not CPU: a queue cares when the step
# finishes, not how much work it did.  n = 96/128 are band-chunked because one
# call cannot cross a band edge.  Caps below 16 are not simulated: the
# serialized path is measured for real by serving_bench.py.
CURVES = {
    "t1": {16: 3.847, 32: 5.852, 64: 9.346, 96: 17.183, 128: 21.626},
    "t8": {16: 2.498, 32: 2.551, 64: 3.874, 96: 6.825, 128: 7.404},
    "f16-t1": {16: 3.114, 32: 6.212, 64: 13.110, 96: 19.645, 128: 25.272},
    "f16-t8": {16: 3.440, 32: 6.053, 64: 12.842, 96: 19.138, 128: 25.024},
}


def interp(curve, n):
    keys = sorted(curve)
    n = max(1, min(n, keys[-1]))
    if n <= keys[0]:
        # Below the smallest measured row count the curve is not measured; the
        # cost of k < 16 rows cannot exceed T(16), so T(16) is the honest
        # upper bound rather than an extrapolation towards zero.
        return curve[keys[0]]
    if n in curve:
        return curve[n]
    hi = bisect.bisect_left(keys, n)
    lo = keys[hi - 1]
    hi_k = keys[hi]
    frac = (n - lo) / (hi_k - lo)
    return curve[lo] + frac * (curve[hi_k] - curve[lo])


def simulate_exact(cap, offered, curve, seconds=60.0, seed=17):
    """Event simulation keeping each row's arrival time for exact latency."""
    rng = random.Random(seed)
    end = seconds * 1000.0
    arrivals = []             # arrival times (ms) in FIFO order
    lat = []
    t = 0.0
    step_end = 0.0
    pending = 0
    next_arrival = rng.expovariate(offered / 1000.0)
    max_q = 0
    busy = 0.0
    while t < end:
        if arrivals and step_end <= t:
            k = min(cap, len(arrivals))
            batch = arrivals[:k]
            del arrivals[:k]
            service = interp(curve, k)
            step_end = t + service
            pending = k
            busy += service
            for a in batch:
                lat.append(step_end - a)
        nxt = min(next_arrival, step_end if pending else float("inf"))
        if nxt > end:
            break
        t = nxt
        if t == next_arrival:
            arrivals.append(t)
            max_q = max(max_q, len(arrivals))
            next_arrival = t + rng.expovariate(offered / 1000.0)
        else:
            pending = 0
    return lat, max_q, busy


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100.0 * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", default="t1")
    ap.add_argument("--offered", default="1000,3000,5000")
    ap.add_argument("--caps", default="16,32,64")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    curve = CURVES[args.curve]
    offered = [float(x) for x in args.offered.split(",")]
    caps = [int(x) for x in args.caps.split(",")]
    out = {"curve": args.curve, "T": curve, "rows": []}
    print(f"# curve {args.curve} T(n) ms {curve}")
    print(f"{'offered':>8} {'cap':>4} {'served rows/s':>14} {'p50 ms':>9} "
          f"{'p99 ms':>10} {'max q':>6} {'busy':>6}")
    for rate in offered:
        for cap in caps:
            lat, max_q, busy = simulate_exact(cap, rate, curve,
                                              seconds=args.seconds)
            served = len(lat) / args.seconds
            row = {
                "offered": rate, "cap": cap, "served": round(served, 1),
                "p50_ms": round(pct(lat, 50), 2), "p99_ms": round(pct(lat, 99), 2),
                "max_q": max_q, "busy": round(busy / (args.seconds * 1000), 3),
            }
            out["rows"].append(row)
            print(f"{rate:>8.0f} {cap:>4} {served:>14.1f} {row['p50_ms']:>9.2f} "
                  f"{row['p99_ms']:>10.2f} {max_q:>6} {row['busy']:>6.2f}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
