#!/usr/bin/env python3
"""Env-gated per-step counters for the unified-row serving loop (finding 36).

Not product code. The test agent imports this in the serving loop:

    from step_counters import StepTimer
    with StepTimer(rows_dec=n_dec, rows_pf=n_pf) as st:
        with st.seg("kernel"):   ...
        with st.seg("py"):       ...
        with st.seg("kv"):       ...
        with st.seg("queue"):    ...
    # writes one JSON line per step when RB_STEP_COUNTERS=1

then aggregates with:  python step_counters.py steps.jsonl
Decision rules are the pre-registered ones from finding 36.
"""
import json, os, sys, time, collections, statistics

ENABLED = os.environ.get("RB_STEP_COUNTERS") == "1"
OUT = os.environ.get("RB_STEP_COUNTERS_OUT", "steps.jsonl")

class _Seg:
    def __init__(self, st, name): self.st, self.name = st, name
    def __enter__(self): self.t = time.thread_time_ns(); return self
    def __exit__(self, *a): self.st.segments[self.name] = self.st.segments.get(self.name, 0.0) + (time.thread_time_ns() - self.t) / 1e6

class StepTimer:
    def __init__(self, rows_dec=0, rows_pf=0, step=None):
        self.rows_dec, self.rows_pf = rows_dec, rows_pf
        self.step = step
        self.segments = {}
    def seg(self, name): return _Seg(self, name)
    def __enter__(self):
        self.t0 = time.perf_counter_ns(); self.c0 = time.thread_time_ns(); return self
    def __exit__(self, *a):
        if not ENABLED: return
        wall = (time.perf_counter_ns() - self.t0) / 1e6
        cpu = (time.thread_time_ns() - self.c0) / 1e6
        rec = {"step": self.step, "rows_dec": self.rows_dec, "rows_pf": self.rows_pf,
               "wall_ms": round(wall, 3), "cpu_ms": round(cpu, 3),
               "segments": {k: round(v, 3) for k, v in self.segments.items()},
               "unattributed_ms": round(cpu - sum(self.segments.values()), 3)}
        with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")

def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * (len(xs) - 1)))]

def summarize(path):
    recs = [json.loads(l) for l in open(path)]
    if not recs: print("no steps"); return
    segs = collections.defaultdict(list)
    for r in recs:
        for k, v in r["segments"].items(): segs[k].append(v)
        segs["unattributed"].append(max(0.0, r["unattributed_ms"]))
        segs["step"].append(r["cpu_ms"])
    print(f"steps {len(recs)}  rows/step {statistics.mean(r['rows_dec'] + r['rows_pf'] for r in recs):.1f}")
    print(f"{'segment':<14}{'p50':>8}{'p95':>8}{'p99':>8}{'share_p50':>10}")
    for k in ["kernel", "py", "kv", "queue", "unattributed", "step"]:
        if k not in segs: continue
        xs = segs[k]; share = statistics.median(xs) / statistics.median(segs["step"]) if k != "step" else 1.0
        print(f"{k:<14}{pct(xs,.5):8.2f}{pct(xs,.95):8.2f}{pct(xs,.99):8.2f}{share:10.1%}")
    med = {k: statistics.median(v) for k, v in segs.items()}
    total = med["step"]
    if med.get("kernel", 0) / total >= .70: print("RULE: kernel-bound -> attention batching + integer-dot only")
    elif med.get("py", 0) / total >= .20: print("RULE: Python-bound -> cache masks, batch sampling, move hook")
    elif med.get("kv", 0) / total >= .20: print("RULE: KV-bound -> zero-copy slices, layout, prefix audit")
    elif med.get("unattributed", 0) / total >= .20: print("RULE: unattributed -> add band-boundary timers before optimizing")
    else: print("RULE: mixed/other -> inspect the largest segment")

if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else OUT)
