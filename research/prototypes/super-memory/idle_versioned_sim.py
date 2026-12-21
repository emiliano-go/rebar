#!/usr/bin/env python3
"""Idle-time versioned prefix speculation (candidate 19, version-validity part).

Extends the idle-prefill simulation with a version check on arrival:
- predicted prefix carries a version; with probability vmatch it is still valid;
- `spec` (unversioned) reuses on content match and can restore a stale version;
- `spec_versioned` discards on version mismatch and never restores stale pages.

PRE-REGISTERED (before the run):
  survive if p50 TTFT at acc=.9, vmatch=.95 is >= 2x lower than nospec
          AND stale restores = 0 for spec_versioned
  kill    if < 1.3x lower OR any stale restore in spec_versioned

Costs from the super-decode idle-prefill sim: prefill .0483 ms/byte, decode
T(n) curve. CPU-only, stdlib, no model. Writes idle-versioned-sim.json.
"""
import json, random, statistics
from pathlib import Path

PF_MS = 0.0483
DEC = [(16, 4.18), (32, 5.96), (64, 10.10), (128, 22.32)]
OUT = Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/idle-versioned-sim.json')


def T(n):
    if n <= 16:
        return 4.18 * n / 16
    for (n0, t0), (n1, t1) in zip(DEC, DEC[1:]):
        if n <= n1:
            return t0 + (t1 - t0) * (n - n0) / (n1 - n0)
    return DEC[-1][1] * n / DEC[-1][0]


def sim(policy="spec_versioned", q=.85, acc=.6, vmatch=.95, lam=20.0, horizon=60000.0, cap=64, seed=5):
    rnd = random.Random(seed)
    t = 0.0; arr = []
    while t < horizon:
        t += rnd.expovariate(lam) * 1000.0
        arr.append([t, rnd.randint(24, 256), rnd.randint(4, 32), None])
    clock = 0.0; i = 0; pending = []; inflight = []
    spec_ready = 0.0; spec_version_ok = False
    ttft = []; wasted = 0.0; hits = 0; misses = 0; tokens = 0; stale = 0
    while i < len(arr) or pending or inflight:
        if not pending and not inflight and i < len(arr):
            gap = arr[i][0] - clock
            if policy != "nospec" and gap > 0 and spec_ready == 0:
                p = arr[i]
                need = q * p[1] * PF_MS
                if need <= gap:
                    clock += need; spec_ready = q * p[1]
                    spec_version_ok = rnd.random() < vmatch
                else:
                    clock += gap; spec_ready = gap / PF_MS
                    spec_version_ok = rnd.random() < vmatch
            clock = max(clock, arr[i][0])
        while i < len(arr) and arr[i][0] <= clock:
            pending.append(arr[i]); i += 1
        while pending and len(inflight) < cap:
            p = pending.pop(0)
            reuse = 0.0
            if spec_ready > 0:
                if policy == "spec_versioned":
                    ok = spec_version_ok
                else:
                    # unversioned: reuses on content match even if version changed
                    ok = True
                    if not spec_version_ok:
                        stale += 1
                if ok and rnd.random() < acc:
                    reuse = min(spec_ready, q * p[1]); hits += 1
                else:
                    wasted += spec_ready * PF_MS; misses += 1
                spec_ready = 0.0
            clock += (p[1] - reuse) * PF_MS
            p[3] = clock; inflight.append(p)
        n = len(inflight)
        if n == 0:
            continue
        clock += T(n); tokens += n
        for p in inflight:
            p[2] -= 1
        for p in [x for x in inflight if x[2] <= 0]:
            inflight.remove(p); ttft.append(p[3] - p[0])
    return {"policy": policy, "acc": acc, "vmatch": vmatch, "lam": lam,
            "ttft_p50": round(statistics.median(ttft), 1) if ttft else 0,
            "ttft_p99": round(sorted(ttft)[int(.99 * (len(ttft) - 1))], 1) if ttft else 0,
            "hit_rate": round(hits / max(1, hits + misses), 2),
            "wasted_ms": round(wasted, 1), "stale_restores": stale,
            "tokens_per_s": round(tokens / (clock / 1000.0), 1)}


def main():
    rows = []
    for lam in (10.0, 20.0):
        for pol in ("nospec", "spec", "spec_versioned"):
            for acc in (.6, .9):
                for vm in (.8, .95):
                    rows.append(sim(pol, acc=acc, vmatch=vm, lam=lam))
    base = {(r["lam"]): r for r in rows if r["policy"] == "nospec"}
    for r in rows:
        r["p50_vs_nospec"] = round(base[r["lam"]]["ttft_p50"] / r["ttft_p50"], 2) if r["ttft_p50"] else None
    key = [r for r in rows if r["policy"] == "spec_versioned" and r["acc"] == .9 and r["vmatch"] == .95]
    survive = all(r["p50_vs_nospec"] and r["p50_vs_nospec"] >= 2.0 and r["stale_restores"] == 0 for r in key)
    kill = all((not r["p50_vs_nospec"] or r["p50_vs_nospec"] < 1.3) or r["stale_restores"] > 0 for r in key)
    res = {"survive": survive, "kill": kill, "rows": rows}
    OUT.write_text(json.dumps(res, indent=1))
    for r in rows:
        if r["lam"] == 20.0:
            print(json.dumps(r))


if __name__ == "__main__":
    main()
