#!/usr/bin/env python3
"""Numerical parity for the Lean statements in MathTransformerProofs/Basic.lean.

The Lean file proves (lake env lean, exit 0):

  psd_feature_identity:
      (sum i, q i * k i)^2 = sum i, sum j, (q i * q j) * (k i * k j)
  interference_minimised_by_isotropic:
      (sum i, lam i)^2 <= d * sum i, lam i^2

This checks the same two claims on random tensors against the torch code the
experiment actually uses (``whiten.anisotropy`` / ``whitener_from_cov``), plus
the step the Lean file leaves to prose: whitening by Sigma^-1/2 attains the
isotropic minimum of A. It is a numerical check of the formal statements, not
a substitute for the proof.

Run: python3 parity_lean.py
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from whiten import anisotropy, whitener_from_cov  # noqa: E402

OUT = os.path.join(HERE, "results", "parity_lean.json")
TOL = 1e-5


def main():
    torch.manual_seed(20261221)
    checks = {}
    worst = 0.0
    for d in (4, 32, 128):
        q = torch.randn(d, dtype=torch.float64)
        k = torch.randn(d, dtype=torch.float64)
        lhs = (q * k).sum() ** 2
        rhs = (torch.einsum("i,j->ij", q, q)
               * torch.einsum("i,j->ij", k, k)).sum()
        worst = max(worst, float((lhs - rhs).abs()))
    checks["psd_feature_identity_max_abs_err"] = worst
    checks["psd_feature_identity_pass"] = worst < TOL

    # the same identity as the memory read: q^T S q == sum_i (q.k_i)^2 v_i
    d, dv, T = 32, 32, 64
    K = torch.randn(T, d)
    V = torch.randn(T, dv)
    q = torch.randn(d)
    S = torch.einsum("ia,ib,ic->abc", K, K, V)
    read_psd = torch.einsum("a,b,abc->c", q, q, S)
    read_kernel = ((q @ K.T) ** 2) @ V
    err = float((read_psd - read_kernel).abs().max())
    checks["psd_read_equals_squared_kernel_max_abs_err"] = err
    checks["psd_read_equals_squared_kernel_pass"] = err < 1e-3

    # interference bound, random spectra including the arm's measured range
    worst_gap = None
    for d in (8, 32):
        for scale in (1.0, 3.0):
            lam = torch.rand(d, dtype=torch.float64) * scale
            gap = float(d * (lam ** 2).sum() - lam.sum() ** 2)
            worst_gap = gap if worst_gap is None else min(worst_gap, gap)
    checks["interference_bound_min_slack"] = worst_gap
    checks["interference_bound_pass"] = worst_gap >= -TOL

    # A >= 1, and whitening attains A = 1
    d = 32
    a = torch.randn(d, d, dtype=torch.float64)
    cov = a @ a.T + 0.1 * torch.eye(d, dtype=torch.float64)
    A = float(anisotropy(cov))
    W = whitener_from_cov(cov[None])[0]
    Aw = float(anisotropy(W.T @ cov @ W))
    # same map without the production ridge: the exact statement W Sigma W = I
    W0 = whitener_from_cov(cov[None], ridge=0.0)[0]
    Aw0 = float(anisotropy(W0.T @ cov @ W0))
    Ai = float(anisotropy(torch.eye(d)))
    checks.update({"A_anisotropic": A, "A_whitened": Aw,
                   "A_whitened_unridged": Aw0, "A_isotropic": Ai,
                   "anisotropy_ge_one_pass": A >= 1.0 - TOL,
                   # the ridge leaves O(ridge) anisotropy by construction
                   "whitening_attains_isotropic_pass": abs(Aw0 - 1.0) < 1e-6,
                   "whitening_with_ridge_below_1pct_pass": Aw < 1.01,
                   "isotropic_equals_one_pass": abs(Ai - 1.0) < TOL})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(checks, f, indent=1)
    for k, v in checks.items():
        print(f"{k:42s} {v}")
    ok = all(v for k, v in checks.items() if k.endswith("_pass"))
    print("PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
