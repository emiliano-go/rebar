#!/usr/bin/env python3
"""Serving scheduler simulation on measured Rebar costs.

Decode rows per step, measured on the real decoder (1 thread, f32, band-chunked):
  n=16 4.18 ms, n=32 5.96, n=64 10.10, n=128 22.32   (cost-f32-t1.txt)
Prefill: 20.7k token/s reported -> 0.0483 ms per prefill token; a prefill token is
charged as one row (conservative: prefill rows are cheaper per row than decode).
Workload: Poisson sessions, prompt 24-256 bytes, output 4-32 bytes.
Policies:
  serial   one request at a time: prefill then decode to completion
  phase    prefill the whole prompt in one step (rows = decode + prompt)
  unified  prefill fills spare rows each step (budget = cap - decode rows)
Metrics: rows/s, TTFT p50/p99, end-to-end p99.
"""
import random, statistics, json

DEC = [(16, 4.18), (32, 5.96), (64, 10.10), (128, 22.32)]
PF_MS = 0.0483

def T(n):
    if n <= 16: return 4.18 * n / 16
    for (n0, t0), (n1, t1) in zip(DEC, DEC[1:]):
        if n <= n1: return t0 + (t1 - t0) * (n - n0) / (n1 - n0)
    return DEC[-1][1] * n / DEC[-1][0]

def sim(policy, lam=50.0, cap=64, chunk=8, horizon=60000.0, seed=3):
    rnd = random.Random(seed)
    t = 0.0; arr = []
    while t < horizon:
        t += rnd.expovariate(lam) * 1000.0
        arr.append([t, rnd.randint(24, 256), rnd.randint(4, 32), None])
    i = 0; clock = 0.0; pending = []; inflight = []
    done = 0; rows = 0; ttft = []; e2e = []; steps = 0
    while i < len(arr) or pending or inflight:
        if not pending and not inflight and i < len(arr):
            clock = max(clock, arr[i][0])
        while i < len(arr) and arr[i][0] <= clock:
            pending.append(arr[i]); i += 1
        prefill_rows = 0
        if policy == "serial":
            if not inflight and pending:
                p = pending.pop(0); clock += p[1] * PF_MS; p[3] = clock; inflight.append(p)
            n = 1 if inflight else 0
        else:
            dec = len(inflight)
            if pending and dec < cap:
                if policy == "phase":
                    p = pending.pop(0); prefill_rows = p[1]
                else:
                    budget = min(chunk, cap - dec)
                    while pending and budget > 0:
                        p = pending[0]; k = min(budget, p[1]); p[1] -= k; budget -= k; prefill_rows += k
                        if p[1] == 0: pending.pop(0); p[3] = clock; inflight.append(p)
                        else: break
            n = dec + prefill_rows
        if n == 0: continue
        dt = T(n); clock += dt; steps += 1; rows += n
        for p in inflight: p[2] -= 1
        for p in [q for q in inflight if q[2] <= 0]:
            inflight.remove(p); done += 1
            ttft.append(p[3] - p[0]); e2e.append(clock - p[0])
    q = sorted(e2e)
    if not ttft or not q: return {"policy": policy, "cap": cap, "lambda": lam, "done": done, "rows_per_s": 0,
                                 "ttft_p50_ms": 0, "ttft_p99_ms": 0, "e2e_p99_ms": 0, "steps": steps}
    return {"policy": policy, "cap": cap, "chunk": chunk if policy == "unified" else 0,
            "lambda": lam, "done": done, "rows_per_s": round(rows / (clock / 1000.0), 1),
            "ttft_p50_ms": round(statistics.median(ttft), 1),
            "ttft_p99_ms": round(sorted(ttft)[int(.99 * (len(ttft) - 1))], 1),
            "e2e_p99_ms": round(q[int(.99 * (len(q) - 1))], 1), "steps": steps}

if __name__ == "__main__":
    for lam in (25.0, 50.0, 100.0):
        for pol, cap, ch in (("serial", 1, 0), ("phase", 64, 0), ("unified", 64, 8), ("unified", 64, 32), ("unified", 128, 8)):
            print(json.dumps(sim(pol, lam, cap, ch)))
