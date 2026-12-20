#!/usr/bin/env python3
"""Prefix-cache admission vs decode-batch target for a CPU byte-level decoder.

Memory is one pool: resident prefix pages + KV pages of active rows.
Step time T(n) = T0 + c*n, calibrated to 22.9 ms at n=128 rows.
Prefill cost per missed page = PAGE_TOK tokens * prefill cost/token
(49.5 ms / 1024 tokens). Policies:
  hit-max    : LRU over the whole prefix pool, rows get their KV first
  tenant-cap : prefix split evenly across tenants, LRU inside a tenant
  rows-first : reserve KV for a batch target n*, prefix gets the remainder
  no-cache   : every turn re-prefills
Workload: 8 tenants x 25 sessions, shared per-tenant system prefix, per-turn
growth, Zipf popularity inside a tenant.
"""
import random

T0, C = 0.005, (0.0229 - 0.005) / 128        # s per decode step + s per row
PREFILL_MS_PER_TOKEN = 49.5 / 20700           # ms per prefill token (20.7k tok/s)
PAGE_TOK = 16
MEM_PAGES = 6000  # overridden by the sweep
KV_PAGES_PER_ROW = 64
TENANTS, SESS_PER_TENANT, TURNS = 8, 25, 12
S_PREFIX, G = 64, 4

def step_time(n): return T0 + C * max(1, n)

def run(policy, seed=7, batch_target=24, mem_pages=MEM_PAGES):
    rnd = random.Random(seed)
    resident = {}                      # page -> last use tick
    tenant_of = {}
    tick = 0
    hits = misses = evictions = 0
    decode_s = prefill_s = 0.0
    served = 0
    for t in range(TURNS):
        active = []
        for ten in range(TENANTS):
            w = [1.0 / (i + 1) ** 0.9 for i in range(SESS_PER_TENANT)]
            s = rnd.choices(range(SESS_PER_TENANT), weights=w, k=3)
            active += [(ten, x) for x in s]
        n = len(active)
        # KV for active rows is charged first; the rest is prefix capacity
        kv_pages = n * KV_PAGES_PER_ROW
        cap = max(0, mem_pages - kv_pages)
        if policy == "rows-first":
            cap = max(0, mem_pages - batch_target * KV_PAGES_PER_ROW)
        for (ten, s) in active:
            tick += 1
            need = S_PREFIX + G * t
            miss = 0
            for p in range(need):
                page = ("shared", ten, p) if p < S_PREFIX else (ten, s, p)
                if page in resident:
                    hits += 1
                else:
                    miss += 1; misses += 1
                resident[page] = tick; tenant_of[page] = ten
            prefill_s += miss * PAGE_TOK * PREFILL_MS_PER_TOKEN / 1000
            # evict
            while len(resident) > cap:
                if policy == "tenant-cap":
                    counts = {}
                    for q, u in resident.items():
                        counts[tenant_of[q]] = counts.get(tenant_of[q], 0) + 1
                    over = max(counts, key=lambda k: counts[k])
                    victim = min((q for q in resident if tenant_of[q] == over), key=lambda q: resident[q])
                else:
                    victim = min(resident, key=resident.get)
                del resident[victim]; evictions += 1
        decode_s += step_time(n); served += n
    total = decode_s + prefill_s
    return {"policy": policy, "hit_rate": round(hits / max(1, hits + misses), 3),
            "evictions": evictions, "prefix_pages_end": len(resident),
            "decode_ms": round(decode_s * 1e3, 1), "prefill_ms": round(prefill_s * 1e3, 1),
            "tokens_per_s": round(served / total, 1)}

if __name__ == "__main__":
    print("mem_pages policy        target hit_rate evictions tokens/s")
    for mem in (2000, 3000, 6000):
        for pol, target in (("hit-max", 24), ("tenant-cap", 24), ("rows-first", 24), ("rows-first", 64)):
            r = run(pol, batch_target=target, mem_pages=mem)
            print(f"{mem:9d} {r['policy']:11s} {target:6d} {r['hit_rate']:8.3f} {r['evictions']:9d} {r['tokens_per_s']:8.1f}")
    # no-cache reference
    decode_s = prefill_s = 0.0; served = 0
    for t in range(TURNS):
        n = TENANTS * 3
        prefill_s += n * (S_PREFIX + G * t) * PAGE_TOK * PREFILL_MS_PER_TOKEN / 1000
        decode_s += step_time(n); served += n
    print(f"no-cache reference: tokens/s {served/(decode_s+prefill_s):.1f} (decode {decode_s*1e3:.1f} ms, prefill {prefill_s*1e3:.1f} ms)")
