#!/usr/bin/env python3
"""Hybrid (local window + linear state) vs full softmax vs pure linear:
recall accuracy and decode-step speed at Rebar geometry.
Task: one query equals one earlier key; target is its value.
Pre-registered: KEEP the hybrid if recall cosine is within 0.02 of full softmax
AND it is >=2x faster; KILL if recall drops by >0.05.
"""
import os, time, json, statistics
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
R, H, W, D, L = 64, 4, 128, 32, 32
rng = np.random.default_rng(0)
K = rng.standard_normal((R, H, W, D)).astype(np.float32)
V = rng.standard_normal((R, H, W, D)).astype(np.float32)
pos = rng.integers(0, W, R)
q = K[np.arange(R), :, pos]                     # (R,H,D): query equals a key
target = V[np.arange(R), :, pos]                 # (R,H,D)
def norm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
def cosine(out): return float(np.mean(np.sum(norm(out) * norm(target), -1)))
def softmax_full():
    s = np.einsum('rhwd,rhd->rhw', K, q)
    s = s - s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
    return np.einsum('rhw,rhwd->rhd', p, V)
def linear_pure():
    S = np.einsum('rhwd,rhwe->rhde', K, V)
    return np.einsum('rhd,rhde->rhe', q, S)
def hybrid():
    Kl, Vl = K[:, :, -L:], V[:, :, -L:]
    s = np.einsum('rhwd,rhd->rhw', Kl, q)
    s = s - s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
    local = np.einsum('rhw,rhwd->rhd', p, Vl)
    Sg = np.einsum('rhwd,rhwe->rhde', K[:, :, :-L], V[:, :, :-L])
    return local + np.einsum('rhd,rhde->rhe', q, Sg)
def t(fn, reps=300):
    fn(); xs = []
    for _ in range(reps):
        a = time.perf_counter(); fn(); xs.append(time.perf_counter() - a)
    return statistics.median(xs) * 1e6
out = {}
for name, fn in (("softmax_full", softmax_full), ("linear_pure", linear_pure), ("hybrid", hybrid)):
    out[name] = {"cosine": round(cosine(fn()), 4), "us": round(t(fn), 1)}
sf = out["softmax_full"]
sp = sf["us"] / out["hybrid"]["us"]
out["hybrid_speedup"] = round(sp, 2)
out["hybrid_recall_gap"] = round(sf["cosine"] - out["hybrid"]["cosine"], 4)
out["verdict"] = "KEEP" if (out["hybrid_recall_gap"] <= 0.02 and sp >= 2) else "KILL"
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hybrid-recall.json"), "w"), indent=1)
