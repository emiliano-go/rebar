#!/usr/bin/env python3
"""Idle-time prefix speculation: prefill the predicted next prefix during idle
cycles, verify on arrival, reuse the KV if it matches.

Costs (measured/reported): prefill 0.0483 ms per byte-token; decode T(n) from the
measured curve (16:4.18, 32:5.96, 64:10.10 ms). Workload: Poisson sessions with
prompt P ~ U[24,256] bytes and a predictable prefix fraction q (system prompt,
tool schema, prior turns, template). Speculative prefill runs only when no
request is waiting; on arrival the predicted prefix is reused with probability
a (prediction accuracy), otherwise the speculative KV is discarded.
Policies: nospec, spec (always when idle), spec-gated (only if idle queue empty
and resident speculative pages under cap).
Metrics: TTFT p50/p99, hit rate, wasted prefill ms, throughput.
"""
import random, statistics, json

PF_MS = 0.0483
DEC = [(16, 4.18), (32, 5.96), (64, 10.10), (128, 22.32)]

def T(n):
    if n <= 16: return 4.18 * n / 16
    for (n0, t0), (n1, t1) in zip(DEC, DEC[1:]):
        if n <= n1: return t0 + (t1 - t0) * (n - n0) / (n1 - n0)
    return DEC[-1][1] * n / DEC[-1][0]

def sim(policy="spec", q=0.85, acc=0.6, lam=20.0, horizon=60000.0, cap=64, seed=5):
    rnd = random.Random(seed)
    t = 0.0; arr = []
    while t < horizon:
        t += rnd.expovariate(lam) * 1000.0
        arr.append([t, rnd.randint(24, 256), rnd.randint(4, 32), None])
    clock = 0.0; i = 0; pending = []; inflight = []
    spec_ready = 0.0      # bytes of predicted prefix prefilled and resident
    ttft = []; e2e = []; wasted = 0.0; hits = 0; misses = 0; tokens = 0
    while i < len(arr) or pending or inflight:
        if not pending and not inflight and i < len(arr):
            # idle gap until the next arrival: spend it on speculative prefill
            gap = arr[i][0] - clock
            if policy != "nospec" and gap > 0 and spec_ready == 0:
                p = arr[i]
                need = q * p[1] * PF_MS
                if need <= gap:
                    clock += need; spec_ready = q * p[1]
                else:
                    clock += gap; spec_ready = gap / PF_MS
            clock = max(clock, arr[i][0])
        while i < len(arr) and arr[i][0] <= clock:
            pending.append(arr[i]); i += 1
        # prefill waiting requests (speculative prefix reused if the prediction matched)
        while pending and len(inflight) < cap:
            p = pending.pop(0)
            reuse = 0.0
            if spec_ready > 0:
                if rnd.random() < acc:
                    reuse = min(spec_ready, q * p[1]); hits += 1
                else:
                    wasted += spec_ready * PF_MS; misses += 1
                spec_ready = 0.0
            clock += (p[1] - reuse) * PF_MS
            p[3] = clock; inflight.append(p)
        n = len(inflight)
        if n == 0: continue
        dt = T(n); clock += dt; tokens += n
        for p in inflight: p[2] -= 1
        for p in [x for x in inflight if x[2] <= 0]:
            inflight.remove(p); ttft.append(p[3] - p[0]); e2e.append(clock - p[0])
    q2 = sorted(e2e)
    if not ttft: return {"policy": policy, "q": q, "acc": acc, "lam": lam, "ttft_p50": 0, "ttft_p99": 0, "hit": 0, "wasted_ms": round(wasted, 1)}
    return {"policy": policy, "q": q, "acc": acc, "lam": lam,
            "ttft_p50": round(statistics.median(ttft), 1),
            "ttft_p99": round(sorted(ttft)[int(.99 * (len(ttft) - 1))], 1),
            "hit_rate": round(hits / max(1, hits + misses), 2),
            "wasted_ms": round(wasted, 1), "tokens_per_s": round(tokens / (clock / 1000.0), 1)}

if __name__ == "__main__":
    out = []
    for lam in (10.0, 20.0):
        for pol, q, a in (("nospec", 0, 0), ("spec", .85, .3), ("spec", .85, .6), ("spec", .85, .9), ("spec", .95, .6)):
            out.append(sim(pol, q, a, lam))
    for o in out: print(json.dumps(o))
