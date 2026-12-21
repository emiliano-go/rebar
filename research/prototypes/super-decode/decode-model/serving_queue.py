#!/usr/bin/env python3
"""Serving projection from the measured row-cost curve.

T(n) points measured on the real decoder (specgate cost, 1 thread):
  n: 1     2     4     8     9     16    32    64
  ms:1.53  3.04  4.56  5.99  5.72  7.36  11.58 17.65
Fit T(n)=a+c*n over n>=8: a=4.70 ms, c=0.185 ms/row (ridge ~25 rows).
Policies: serialized (one row at a time), continuous batching cap 64,
and f16 batching (halve the row term; f16 is 2.45x at n=1 measured).
Poisson arrivals, per-row service, FIFO; a batch serves up to cap rows and
returns one token to each. Metrics: throughput, mean and p99 per-token latency.
"""
import random, statistics, math, json

PTS = {1:1.53,2:3.04,4:4.56,8:5.99,9:5.72,16:7.36,32:11.58,64:17.65}
A, C = 4.70, 0.185

def T(n, f16=False):
    if n <= 0: return 0.0
    if n in PTS and not f16: return PTS[n]
    c = C * (0.5 if f16 else 1.0)
    return A + c * n

def sim(lam_rows_per_s, cap, f16=False, horizon=20.0, seed=1):
    rnd = random.Random(seed)
    t = 0.0; arr = []; busy_until = 0.0; lat = []; served = 0
    # generate arrivals until horizon
    while t < horizon:
        t += rnd.expovariate(lam_rows_per_s)
        arr.append(t)
    i = 0
    while i < len(arr):
        start = max(arr[i], busy_until)
        j = i
        while j < len(arr) and arr[j] <= start and (j - i) < cap: j += 1
        n = j - i
        serv = T(n, f16) / 1000.0
        for k in range(i, j): lat.append(start + serv - arr[k])
        served += n; i = j; busy_until = start + serv
    if not lat: return None
    lat.sort()
    return {"lambda": lam_rows_per_s, "cap": cap, "f16": f16,
            "throughput": round(served / busy_until, 0),
            "mean_ms": round(statistics.mean(lat) * 1e3, 1),
            "p99_ms": round(lat[int(0.99 * (len(lat) - 1))] * 1e3, 1),
            "served": served}

if __name__ == "__main__":
    out = []
    for lam in (500, 1000, 3000, 5000):
        out.append(sim(lam, 1))
        out.append(sim(lam, 64))
        out.append(sim(lam, 64, f16=True))
        out.append(sim(lam, 16))
    for o in out: print(json.dumps(o))
