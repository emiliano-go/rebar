#!/usr/bin/env python3
"""Does batching the attention sweep across rows pay, and why?

Rebar geometry: rows R=48 (measured rows/step), heads H=4, head_dim D=32,
window W=128. Three kernels:
  per_row        the current shape: for each row/head, score W positions, softmax, mix V
  batched_private rows batched, K/V still private per row (same data volume)
  batched_shared  rows batched and K/V shared across rows (shared prefix pages)
Measured with numpy, 1 BLAS thread, median of repeats.
"""
import os, time, json, statistics
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

R, H, W, D = 48, 4, 128, 32
rng = np.random.default_rng(0)
Q = rng.standard_normal((R, H, D)).astype(np.float32)
K = rng.standard_normal((R, H, W, D)).astype(np.float32)
V = rng.standard_normal((R, H, W, D)).astype(np.float32)
out = np.zeros((R, H, D), np.float32)

def per_row():
    for r in range(R):
        for h in range(H):
            s = K[r, h] @ Q[r, h]
            s = s - s.max(); p = np.exp(s); p /= p.sum()
            out[r, h] = p @ V[r, h]
    return out

def batched_private():
    s = np.einsum('rhwd,rhd->rhw', K, Q)
    s = s - s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
    return np.einsum('rhw,rhwd->rhd', p, V)

def batched_shared():
    Ks, Vs = K[0], V[0]
    s = np.einsum('hwd,rhd->rhw', Ks, Q)
    s = s - s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
    return np.einsum('rhw,hwd->rhd', p, Vs)

def timeit(fn, reps=300):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3

res = {name: timeit(fn) for name, fn in
       (("per_row", per_row), ("batched_private", batched_private), ("batched_shared", batched_shared))}
base = res["per_row"]
print(json.dumps({k: {"ms": round(v, 4), "speedup": round(base / v, 2)} for k, v in res.items()}, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn-batch-results.json"), "w"), indent=1)
