#!/usr/bin/env python3
"""Associative-memory capacity of degree-1 vs degree-2 (PSD) reads at hd=32.

Keys are unit vectors in R^d with covariance Sigma; values are random unit
vectors in R^{dv}.  Memories compared at the same key dimension d:

  d1        Hebbian outer-product state  S = sum_i k_i v_i^T          (d*dv floats)
  d2        rank-one PSD state           S = sum_i (k_i k_i^T) v_i^T  (d*d*dv floats)
  d2w       d2 after whitening keys and queries by Sigma^{-1/2}
  d2wn      d2w with whitened keys renormalised to unit norm

The measured quantities are identification accuracy (top-1 over stored
values) and relative reconstruction MSE for the query q = k_j, plus the
pairwise coherence of the key set before and after whitening.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
RNG = np.random.default_rng(20261221)
D, DV = 32, 32
TLIST = [8, 16, 32, 64, 128, 256, 512]
SEEDS = 8


def cov_aniso(d, kind):
    if kind == "iso":
        lam = np.ones(d)
    elif kind == "pow1":
        lam = 1.0 / (1.0 + np.arange(d))
    else:
        lam = 1.0 / (1.0 + np.arange(d)) ** 2
    lam = lam * d / lam.sum()
    return np.diag(lam)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def run(kind, T, seed):
    rng = np.random.default_rng(seed)
    Sig = cov_aniso(D, kind)
    L = np.linalg.cholesky(Sig)
    K = unit(rng.standard_normal((T, D)) @ L.T)
    V = unit(rng.standard_normal((T, DV)))
    W = np.linalg.inv(np.linalg.cholesky(Sig))  # Sigma^{-1/2}
    Kw = K @ W
    Kwr = unit(Kw)
    out = {}
    coh = (K @ K.T) ** 2
    np.fill_diagonal(coh, 0)
    out["coh_avg"] = float(coh.sum() / (T * (T - 1)))
    out["coh_max"] = float(coh.max())
    coh_w = (Kwr @ Kwr.T) ** 2
    np.fill_diagonal(coh_w, 0)
    out["coh_avg_w"] = float(coh_w.sum() / (T * (T - 1)))
    out["coh_max_w"] = float(coh_w.max())

    # memories
    S1 = K.T @ V                                    # (D, DV)
    S2 = np.einsum("ia,ib,ic->abc", K, K, V)         # (D, D, DV)
    S2w = np.einsum("ia,ib,ic->abc", Kwr, Kwr, V)
    SMP = (K[:, None, :] + V[:, :, None]).max(0)      # (D, DV): max_i k_i[a] + v_i[b]
    for name, read in [
        ("d1", lambda q: q @ S1),
        ("d2", lambda q: np.einsum("a,b,abc->c", q, q, S2)),
        ("d2wn", lambda q: np.einsum("a,b,abc->c", unit(q @ W), unit(q @ W), S2w)),
        ("mp", lambda q: (q[:, None] + SMP).max(0)),
    ]:
        acc, mse = [], []
        for j in range(T):
            y = read(K[j])
            scores = V @ y / np.linalg.norm(V, axis=1)
            acc.append(float(np.argmax(scores) == j))
            mse.append(float(np.sum((y - V[j]) ** 2) / DV))
        out[name + "_acc"] = float(np.mean(acc))
        out[name + "_mse"] = float(np.mean(mse))
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    report = {}
    for kind in ["iso", "pow1", "pow2"]:
        for T in TLIST:
            runs = [run(kind, T, 1000 * s + T) for s in range(SEEDS)]
            report[f"{kind}/T{T}"] = {k: float(np.mean([r[k] for r in runs]))
                                     for k in runs[0]}
    with open(os.path.join(RESULTS, "capacity.json"), "w") as f:
        json.dump(report, f, indent=1)
    hdr = f"{'keys':5s} {'T':>4s} | {'d1acc':>5s} {'d2acc':>5s} {'d2wnacc':>7s} {'mpacc':>5s} | " \
          f"{'d1mse':>6s} {'d2mse':>6s} {'d2wnmse':>7s} | {'coh':>5s} {'cohw':>5s}"
    print(hdr)
    for kind in ["iso", "pow1", "pow2"]:
        for T in TLIST:
            r = report[f"{kind}/T{T}"]
            print(f"{kind:5s} {T:4d} | {r['d1_acc']:.3f} {r['d2_acc']:.3f} {r['d2wn_acc']:.3f} {r['mp_acc']:.3f} | "
                  f"{r['d1_mse']:.3f} {r['d2_mse']:.3f} {r['d2wn_mse']:.3f} | "
                  f"{r['coh_avg']:.4f} {r['coh_avg_w']:.4f}")


if __name__ == "__main__":
    main()
