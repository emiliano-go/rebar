#!/usr/bin/env python3
"""Band-major mixed prefill/decode row packer + J1-J3 acceptance test.

Rows per step are counted exactly (decode rows + prefill tokens actually packed).
Step cost = measured multi-row cost T(n) (1 thread, f32):
  n=16 4.18, 32 5.96, 64 10.10, 128 22.32 ms.
Policies:
  serial      one request at a time
  decodeonly  multi-row decode, whole-prompt prefill blocks
  mixed       multi-row decode + prefill fills spare rows (budget per step)
J1-J3 at >=16 in-flight sessions: rows/step >= 16, p99 token <= 5 step times,
rows/s >= 3000.
"""
import random, statistics, json

DEC = [(16, 4.18), (32, 5.96), (64, 10.10), (128, 22.32)]
def T(n):
    if n <= 0: return 0.0
    if n <= 16: return 4.18 * n / 16
    for (n0, t0), (n1, t1) in zip(DEC, DEC[1:]):
        if n <= n1: return t0 + (t1 - t0) * (n - n0) / (n1 - n0)
    return DEC[-1][1] * n / DEC[-1][0]

def sim(policy, lam=20.0, cap=64, budget=8, horizon=8000.0, seed=11):
    rnd = random.Random(seed)
    t = 0.0; arr = []
    while t < horizon:
        t += rnd.expovariate(lam) * 1000.0
        arr.append([t, rnd.randint(24, 128), rnd.randint(2, 8), 0, 0, None])  # arrival, pl, ol, done, first
    i = 0; clock = 0.0; pending = []; dec = []; pre = []
    rows = steps = done = 0; tok_lat = []; ttft = []
    while i < len(arr) or pending or dec or pre:
        if not pending and not dec and not pre and i < len(arr):
            clock = max(clock, arr[i][0])
        while i < len(arr) and arr[i][0] <= clock:
            pending.append(arr[i]); i += 1
        pf_rows = 0
        if policy == "serial":
            if not dec and not pre and pending:
                p = pending.pop(0); clock += p[1] * 0.0483; p[5] = clock; pre.append(p)
            n = len(pre) + len(dec)
        else:
            while pending and len(dec) + len(pre) < cap:
                p = pending.pop(0); pre.append(p)
            if policy == "mixed":
                budget = min(budget, max(0, cap - len(dec)))
                while pre and budget > 0:
                    p = pre[0]; k = min(budget, p[1]); p[1] -= k; pf_rows += k; budget -= k
                    if p[1] == 0:
                        pre.pop(0); p[5] = clock; dec.append(p)
                    else: break
            elif policy == "decodeonly" and pre:
                # whole-prompt prefill as rows for the first one
                p = pre[0]; pf_rows = p[1]
            n = len(dec) + (pf_rows if policy == "decodeonly" else len(dec) + pf_rows - len(dec)) if False else len(dec) + pf_rows
            if policy == "decodeonly" and pre and pf_rows == pre[0][1]:
                p = pre.pop(0); p[1] = 0; p[5] = clock; dec.append(p)
        if n == 0: continue
        if steps > 200000: break
        clock += T(n); steps += 1; rows += n
        for p in list(dec):
            p[2] -= 1; p[4] += 1
            tok_lat.append((clock - p[5]) / max(1, p[4]))
            if p[2] <= 0:
                dec.remove(p); done += 1
                ttft.append(p[5] - p[0])
    if not tok_lat: return {"policy": policy, "cap": cap, "budget": budget, "rows_per_step": 0}
    q = sorted(tok_lat)
    step_ms = clock / steps
    return {"policy": policy, "cap": cap, "budget": budget, "done": done,
            "rows_per_step": round(rows / steps, 1), "occupancy": round(rows / steps / cap, 3),
            "rows_per_s": round(rows / (clock / 1000.0), 0),
            "p99_token_ms": round(q[int(.99 * (len(q) - 1))], 1),
            "p99_over_step": round(q[int(.99 * (len(q) - 1))] / step_ms, 1),
            "ttft_p99_ms": round(sorted(ttft)[int(.99 * (len(ttft) - 1))], 1),
            "J1": rows / steps >= 16, "J2": q[int(.99 * (len(q) - 1))] <= 5 * step_ms,
            "J3": rows / (clock / 1000.0) >= 3000}

if __name__ == "__main__":
    for pol, cap, b in (("serial", 1, 0), ("decodeonly", 64, 0), ("mixed", 64, 8), ("mixed", 64, 32)):
        print(json.dumps(sim(pol, 100.0, cap, b)))
