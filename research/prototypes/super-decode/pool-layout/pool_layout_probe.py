#!/usr/bin/env python3
"""Pool layout probe at Rebar dims: skipped-expert gather (CPU path) vs dense
all-expert compute (GPU path). R=48 rows, d=128, hidden=512, 4 experts, top-2."""
import os, time, json, statistics
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
R, d, h, E = 48, 128, 512, 4
rng = np.random.default_rng(0)
w1 = (rng.standard_normal((E, d, 2*h)) * 0.02).astype(np.float32)
w2 = (rng.standard_normal((E, h, d)) * 0.02).astype(np.float32)
x = rng.standard_normal((R, d)).astype(np.float32)
logits = rng.standard_normal((R, E)).astype(np.float32)
p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
ti = np.argsort(-p, 1)[:, :2]; tv = np.take_along_axis(p, ti, 1); tv /= tv.sum(1, keepdims=True)
def act(a):
    g = a[..., :h]; return (g / (1 + np.exp(-g))) * a[..., h:]
def gather():
    out = np.zeros_like(x)
    for e in range(E):
        rows = np.where((ti == e).any(1))[0]
        if len(rows) == 0: continue
        we = (tv * (ti == e)).sum(1)[rows, None]
        out[rows] += we * (act(x[rows] @ w1[e]) @ w2[e])
    return out
def dense():
    out = np.zeros_like(x)
    for e in range(E):
        we = (tv * (ti == e)).sum(1)[:, None]
        out += we * (act(x @ w1[e]) @ w2[e])
    return out
def t(fn):
    fn(); xs = []
    for _ in range(300):
        a = time.perf_counter(); fn(); xs.append(time.perf_counter() - a)
    return statistics.median(xs) * 1e6
res = {"gather_us": t(gather), "dense_us": t(dense)}
res["dense_over_gather"] = res["dense_us"] / res["gather_us"]
print(json.dumps({k: round(v, 2) for k, v in res.items()}, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pool-layout-results.json"), "w"), indent=1)
