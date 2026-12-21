#!/usr/bin/env python3
"""Decode-step probe: window-128 softmax attention vs a fixed linear-attention
state (incremental update + read), Rebar geometry R=48 H=4 W=128 D=32.
Pre-registered: KEEP the linear direction only if it is >=2x faster in this
probe AND the modeled step gain (attention share 8-12%) is >=5%; else KILL.
"""
import os, time, json, statistics
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
R, H, W, D = 48, 4, 128, 32
rng = np.random.default_rng(0)
Q = rng.standard_normal((R, H, W, D)).astype(np.float32)
K = rng.standard_normal((R, H, W, D)).astype(np.float32)
V = rng.standard_normal((R, H, W, D)).astype(np.float32)
S = rng.standard_normal((R, H, D, D)).astype(np.float32)
q_last, k_last, v_last = Q[:, :, -1], K[:, :, -1], V[:, :, -1]
def softmax_step():
    s = np.einsum('rhwd,rhd->rhw', K, q_last)
    s = s - s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
    return np.einsum('rhw,rhwd->rhd', p, V)
def linear_step():
    S2 = S + np.einsum('rhd,rhe->rhde', k_last, v_last)
    return np.einsum('rhd,rhde->rhe', q_last, S2)
def t(fn, reps=500):
    fn(); xs = []
    for _ in range(reps):
        a = time.perf_counter(); fn(); xs.append(time.perf_counter() - a)
    return statistics.median(xs) * 1e6
sm, lin = t(softmax_step), t(linear_step)
res = {"softmax_us": round(sm, 1), "linear_us": round(lin, 1), "speedup": round(sm / lin, 2),
       "attention_share": "8-12%", "step_gain_at_speedup": f"{round(8*(1-1/(sm/lin)),1)}-{round(12*(1-1/(sm/lin)),1)}%",
       "verdict": "KEEP" if (sm / lin >= 2 and 8 * (1 - 1 / (sm / lin)) >= 5) else "KILL"}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "linear-vs-softmax.json"), "w"), indent=1)
