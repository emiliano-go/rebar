#!/usr/bin/env python3
"""Decompose the per-row attention time: is 3.4x algorithmic or numpy dispatch?

Same geometry as attn_batch_probe (R=48, H=4, W=128, D=32). Variants:
  empty        576 tiny numpy ops (the per-row call count), no work
  scores_only  per row/head: K @ q
  plus_softmax scores + exp/normalize
  full         scores + softmax + p @ V
  batched      the row-batched einsum version
Median of 300, 1 BLAS thread.
"""
import os, time, json, statistics
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
R, H, W, D = 48, 4, 128, 32
rng = np.random.default_rng(0)
Q = rng.standard_normal((R, H, D)).astype(np.float32)
K = rng.standard_normal((R, H, W, D)).astype(np.float32)
V = rng.standard_normal((R, H, W, D)).astype(np.float32)
out = np.zeros((R, H, D), np.float32)

def empty():
    for r in range(R):
        for h in range(H):
            for _ in range(3): np.add(1.0, 1.0)

def scores_only():
    for r in range(R):
        for h in range(H):
            out[r, h] = (K[r, h] @ Q[r, h])[:D]

def plus_softmax():
    for r in range(R):
        for h in range(H):
            s = K[r, h] @ Q[r, h]; s = s - s.max(); p = np.exp(s); p /= p.sum()
            out[r, h] = p[:D]

def full():
    for r in range(R):
        for h in range(H):
            s = K[r, h] @ Q[r, h]; s = s - s.max(); p = np.exp(s); p /= p.sum()
            out[r, h] = p @ V[r, h]

def batched():
    s = np.einsum('rhwd,rhd->rhw', K, Q)
    s = s - s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
    return np.einsum('rhw,rhwd->rhd', p, V)

def timeit(fn, reps=300):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3

res = {k: timeit(f) for k, f in (("empty", empty), ("scores_only", scores_only), ("plus_softmax", plus_softmax), ("full", full), ("batched", batched))}
print(json.dumps({k: round(v, 3) for k, v in res.items()}, indent=1))
print("dispatch share of per-row full:", round(res["empty"] / res["full"], 2))
print("batched vs full speedup:", round(res["full"] / res["batched"], 2))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn-decompose-results.json"), "w"), indent=1)
