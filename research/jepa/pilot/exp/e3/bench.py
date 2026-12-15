import json, os, statistics, sys, time
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch
from fast_route import FastRouter
import organ.semantic_route as sr

def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs)-1, max(0, int(round(q*(len(xs)-1)))))]

rows = [json.loads(l) for l in open(os.path.join(REPO, "research/jepa/data/val.jsonl")) if l.strip()]
texts = [r["text"] for r in rows][:200]
out = {}

# 1) parity check vs production module on a sample
fr = FastRouter()
sr.reset_cache(); sr.available()
sample = texts[:40]
prod = [sr.route(t) for t in sample]
fast = fr.route_many(sample, batch_size=8, inference_mode=True)
mism = 0; maxdiff = 0.0
for a, b in zip(prod, fast):
    if (a is None) != (b is None):
        mism += 1; continue
    if a is not None:
        if a["tool"] != b["tool"] or a["action"] != b["action"]:
            mism += 1
        maxdiff = max(maxdiff, abs(a["confidence"] - b["confidence"]))
out["parity"] = {"n": len(sample), "mismatch": mism, "max_conf_diff": round(maxdiff, 6)}

# 2) batch throughput on 200 texts (warm)
for bs in (1, 4, 8, 16, 32, 64):
    t0 = time.perf_counter()
    res = fr.route_many(texts, batch_size=bs, inference_mode=True)
    dt = time.perf_counter() - t0
    out.setdefault("batch", {})[str(bs)] = {"total_ms": round(dt*1000, 1), "per_query_ms": round(dt*1000/len(texts), 2), "routed": sum(x is not None for x in res)}

# 3) inference_mode vs no_grad on batch 16
for im in (True, False):
    t0 = time.perf_counter(); fr.route_many(texts, batch_size=16, inference_mode=im); dt = time.perf_counter()-t0
    out.setdefault("ctx", {})[("inference_mode" if im else "no_grad")] = round(dt*1000, 1)

# 4) thread count on batch 16 and single query repeated 20
for th in (1, 2, 4, 8):
    t0 = time.perf_counter(); fr.route_many(texts, batch_size=16, inference_mode=True, threads=th); dt = time.perf_counter()-t0
    out.setdefault("threads", {})[str(th)] = {"batch16_total_ms": round(dt*1000, 1)}
torch.set_num_threads(1)

# 5) normalized cache hit simulation: perturbed variants of 200 texts
def variants(t):
    return [t, t.upper(), "please " + t, t + ".", "  " + t + "  "]
keys = {}
hits = 0; total = 0
for t in texts:
    for v in variants(t):
        n = sr.normalize_text(v)
        total += 1
        if n in keys:
            hits += 1
        else:
            keys[n] = True
out["norm_cache"] = {"variants": total, "unique_keys": len(keys), "hit_rate": round(hits/total, 3)}

# 6) RSS
def rss_mb():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS:"):
            return round(int(l.split()[1])/1024.0, 1)
out["rss_mb"] = rss_mb()
print(json.dumps(out, indent=1))
fr.close()
