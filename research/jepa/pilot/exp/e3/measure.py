"""Arm E3: latency breakdown of the hardened semantic router.

Runs with taskset -c 9, OMP_NUM_THREADS=1. Prints JSON.
"""
import json, os, resource, statistics, subprocess, sys, time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
sys.path.insert(0, REPO)
os.environ.setdefault("OMP_NUM_THREADS", "1")

def rss_mb():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    return 0.0

def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]

out = {"host_load": open("/proc/loadavg").read().split()[:3]}
# import cost + torch-free check, in a fresh subprocess
code = (
    "import time,sys;sys.path.insert(0,%r);"
    "t=time.perf_counter();import organ.semantic_route as r;dt=time.perf_counter()-t;"
    "print(dt, 'torch' in sys.modules, 'numpy' in sys.modules)" % REPO
)
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
out["import"] = {"seconds": round(float(r.stdout.split()[0]), 6),
                 "torch_imported": r.stdout.split()[1], "numpy_imported": r.stdout.split()[2]}

import organ.semantic_route as sr
out["rss_before_mb"] = rss_mb()
t0 = time.perf_counter(); av = sr.available(); t_av = time.perf_counter() - t0
out["first_available"] = {"ok": av, "seconds": round(t_av, 4), "rss_after_mb": rss_mb()}

texts = [json.loads(l)["text"] for l in open(os.path.join(REPO, "research/jepa/data/val.jsonl")) if l.strip()][:100]
t0 = time.perf_counter(); res0 = sr.route(texts[0]); t_first_route = time.perf_counter() - t0
out["first_route"] = {"seconds": round(t_first_route, 4), "result": res0}

# steady state, cold cache per text
sr.reset_cache()
sr.available()
body = texts[1:]  # 99 distinct queries
lat = []
for t in body:
    t0 = time.perf_counter(); sr.route(t); lat.append((time.perf_counter() - t0) * 1000)
out["route_cold_ms"] = {"n": len(lat), "p50": round(pct(lat, 0.5), 2), "p90": round(pct(lat, 0.9), 2),
                        "mean": round(statistics.mean(lat), 2)}
hit = []
for t in body:
    t0 = time.perf_counter(); sr.route(t); hit.append((time.perf_counter() - t0) * 1000)
out["route_cache_hit_ms"] = {"n": len(hit), "p50": round(pct(hit, 0.5), 3), "p90": round(pct(hit, 0.9), 3)}

# raw argmax precision without thresholds? informational: count routed
out["routed"] = sum(1 for t in body if sr.route(t) is not None)

# sha256 of checkpoint cost
t0 = time.perf_counter(); sr.sha256_file(os.path.join(REPO, "models/rebar-intent-v3d.pt")); t_sha = time.perf_counter() - t0
out["sha256_ckpt_ms"] = round(t_sha * 1000, 2)

# dense_route comparison
sys.path.insert(0, os.path.join(REPO, "tool_system"))
try:
    from rebartools import tool_ctl
    import tempfile
    from organ import dense_route as dr
    ctl = tool_ctl.ToolCtl(user="e3", data=tempfile.mkdtemp(prefix="e3_"))
    idx = dr.build_index(ctl.tools)
    dl = []
    for t in body:
        t0 = time.perf_counter(); dr.route(t.lower(), idx); dl.append((time.perf_counter() - t0) * 1000)
    out["dense_route_ms"] = {"p50": round(pct(dl, 0.5), 3), "p90": round(pct(dl, 0.9), 3)}
    out["dense_index_bytes"] = sum(sys.getsizeof(v) for v in idx.values())
except Exception as e:
    out["dense_route_ms"] = {"error": repr(e)[:120]}

import torch
out["torch_threads"] = torch.get_num_threads()
out["rss_final_mb"] = rss_mb()
print(json.dumps(out, indent=1))
