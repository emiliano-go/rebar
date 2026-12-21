#!/usr/bin/env python3
"""Numeric check of the MBP per-byte KL decomposition (proofs/01).

Enumerates a small alphabet exactly: random p(b1,b2,b3) and random heads
q(b1)=p(b1), q(b2|b1), q(b3|b1,b2); compares the joint KL with the sum of
expected conditional KLs.
"""
import numpy as np

rng = np.random.default_rng(0)
V = 5
worst = 0.0
for _ in range(200):
    p = rng.random((V, V, V)) + 1e-3
    p /= p.sum()
    q2 = rng.random((V, V)) + 1e-3
    q2 /= q2.sum(-1, keepdims=True)
    q3 = rng.random((V, V, V)) + 1e-3
    q3 /= q3.sum(-1, keepdims=True)
    q = np.zeros((V, V, V))
    for a in range(V):
        for b in range(V):
            for c in range(V):
                q[a, b, c] = p.sum((1, 2))[a] * q2[a, b] * q3[a, b, c]
    q /= q.sum()
    joint = np.sum(q * (np.log(q) - np.log(p)))
    # expected conditional KLs under q
    p2 = p.sum(2) / p.sum((1, 2))[:, None]          # p(b2 | b1)
    p3 = p / p.sum(2, keepdims=True)                # p(b3 | b1, b2)
    term2 = 0.0
    term3 = 0.0
    q12 = q.sum(2)
    for a in range(V):
        for b in range(V):
            term2 += q12[a, b] * (np.log(q2[a, b]) - np.log(p2[a, b]))
    for a in range(V):
        for b in range(V):
            for c in range(V):
                term3 += q[a, b, c] * (np.log(q3[a, b, c]) - np.log(p3[a, b, c]))
    worst = max(worst, abs(joint - (term2 + term3)))
print(f"max |joint KL - sum of expected conditional KLs| = {worst:.3e}")
