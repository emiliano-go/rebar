#!/usr/bin/env python3
"""Deadline-class admission with a decode floor, targeting J2/p99.

Two classes: interactive (short prompt, short output, tight tail) and background
(long prompt, long output). Policies:
  fifo   one cap, arrival order
  floor  interactive decode always keeps F rows; background prefill uses the rest
Measured step cost T(n): 16:4.18, 32:5.96, 64:10.10, 128:22.32 ms.
Metrics: interactive p99 per-token latency, background p99, rows/s, rows/step.
"""
import random, statistics, json

DEC = [(16, 4.18), (32, 5.96), (64, 10.10), (128, 22.32)]
def T(n):
    if n <= 0: return 0.0
    if n <= 16: return 4.18 * n / 16
    for (n0, t0), (n1, t1) in zip(DEC, DEC[1:]):
        if n <= n1: return t0 + (t1 - t0) * (n - n0) / (n1 - n0)
    return DEC[-1][1] * n / DEC[-1][0]

def sim(policy, cap=64, floor=8, n_int=300, n_bg=60, seed=4, bg_cap=10**9):
    rnd = random.Random(seed)
    reqs = []
    for i in range(n_int):
        reqs.append([rnd.uniform(0, 20000), "int", rnd.randint(24, 64), rnd.randint(2, 6), 0, None])
    for i in range(n_bg):
        reqs.append([rnd.uniform(0, 20000), "bg", rnd.randint(128, 256), rnd.randint(8, 24), 0, None])
    reqs.sort(key=lambda r: r[0])
    i = 0; clock = 0.0; waiting = []; dec = []; rows = steps = 0
    lat = {"int": [], "bg": []}; e2e = {"int": [], "bg": []}
    while i < len(reqs) or waiting or dec:
        if not waiting and not dec and i < len(reqs):
            clock = max(clock, reqs[i][0])
        while i < len(reqs) and reqs[i][0] <= clock:
            waiting.append(reqs[i]); i += 1
        # admission: prefilled requests move to decode; prefill budget is rows
        admitted = 0
        if policy == "floor":
            int_dec = sum(1 for p in dec if p[1] == "int")
            reserved = max(0, floor - int_dec)
        else:
            reserved = 0
        # interactive first
        waiting.sort(key=lambda p: (0 if p[1] == "int" else 1, p[0]))
        pf = 0
        budget = max(0, cap - len(dec) - reserved)
        bg_sys = sum(1 for p in waiting + dec if p[1] == "bg")
        for p in list(waiting):
            if pf >= budget: break
            if p[1] == "bg" and bg_sys >= bg_cap: continue
            k = min(budget - pf, p[3])
            p[3] -= k; pf += k
            if p[3] == 0:
                waiting.remove(p); p[4] = clock; dec.append(p)
                if p[1] == "bg": bg_sys += 1
        n = len(dec) + pf
        if n == 0:
            if waiting:   # force one prefill token so the clock advances
                p = waiting[0]; p[3] -= 1; pf = 1; n = 1
            else: continue
        dt = T(n); clock += dt; steps += 1; rows += n
        for p in list(dec):
            p[5] = (p[5] or 0) + 1; p[2] -= 1
            lat[p[1]].append(dt)   # one token per step per row
            if p[2] <= 0:
                dec.remove(p); e2e[p[1]].append(clock - p[0])
    def p99(xs): return round(sorted(xs)[int(.99 * (len(xs) - 1))], 2) if xs else 0
    return {"policy": policy, "floor": floor, "bg_cap": bg_cap, "rows_per_step": round(rows / steps, 1),
            "rows_per_s": round(rows / (clock / 1000.0), 0),
            "int_p99_ms": p99(lat["int"]), "bg_p99_ms": p99(lat["bg"]),
            "int_mean_ms": round(statistics.mean(lat["int"]), 2), "bg_mean_ms": round(statistics.mean(lat["bg"]), 2),
            "int_e2e_p99_ms": p99(e2e["int"]), "bg_e2e_p99_ms": p99(e2e["bg"]),
            "int_e2e_p50_ms": round(statistics.median(e2e["int"]), 1) if e2e["int"] else 0}

if __name__ == "__main__":
    for pol, fl in (("fifo", 0), ("floor", 8), ("floor", 16), ("floor", 32)):
        print(json.dumps(sim(pol, 64, fl)))
