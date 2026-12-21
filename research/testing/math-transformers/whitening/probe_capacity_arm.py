#!/usr/bin/env python3
"""Capacity of degree-1 vs degree-2 reads at the arm's MEASURED key spectrum.

The prototype capacity probe (research/prototypes/math-transformers/
probe_capacity.py) compared isotropic against synthetic power-law spectra.
The finding's claim is about the real arm, whose anisotropy is only
A = 2.33-2.69, so this measures the spectra of the shipped arm first and then
runs the same identification experiment with exactly those spectra.

  d1    Hebbian state  S = sum_i k_i v_i^T
  d2    rank-one PSD state S = sum_i (k_i k_i^T) v_i^T
  d2w   d2 with keys and queries whitened by Sigma^-1/2

Identification accuracy is top-1 over the stored values for the query q=k_j,
with unit keys drawn from the measured covariance and random unit values.
Reported per T with 8 seeds, plus the empirical mean squared coherence
E[(k_i.k_j)^2] before/after whitening (the interference factor A predicts).

Run: python3 probe_capacity_arm.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
FILES = ["README.md", "model/v6.py", "AGENTS.md"]
BYTES = 400
D, DV = 32, 32
TLIST = [128, 512]
SEEDS = 8
OUT = os.path.join(HERE, "results", "capacity_arm.json")


def arm_spectra():
    """Normalised key/query covariance eigenvalues per (layer, head)."""
    import torch.nn.functional as F
    from loader import load_arm

    model, _ = load_arm(CKPT)
    model.eval()
    rec = []

    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
             scale=None, enable_gqa=False):
        rec.append((q.detach(), k.detach(), v.detach()))
        s = q @ k.transpose(-2, -1) * (1.0 / np.sqrt(q.shape[-1]))
        if attn_mask is not None:
            s = s.masked_fill(~attn_mask, float("-inf"))
        return torch.softmax(s, dim=-1) @ v

    F.scaled_dot_product_attention = sdpa
    texts = []
    for rel in FILES:
        p = os.path.join(WT, rel)
        if os.path.exists(p):
            texts.append(open(p, "rb").read()[:BYTES])
    out = {"k": [], "q": []}
    for raw in texts:
        ids = torch.tensor([[b for b in raw]])
        rec.clear()
        with torch.no_grad():
            model(ids)
        for q, k, v in rec:
            for h in range(k.shape[1]):
                for nm, x in (("k", k[0, h]), ("q", q[0, h])):
                    x = x.reshape(-1, x.shape[-1]).float()
                    x = x - x.mean(0, keepdim=True)
                    lam = torch.linalg.eigvalsh(x.T @ x / x.shape[0]).clamp_min(0)
                    lam = lam / lam.sum().clamp_min(1e-12)
                    out[nm].append([float(t) for t in lam])
    return out


def mean_spectrum(lams, d=D):
    m = np.mean(np.array(lams), axis=0)
    return m * d / m.sum()


def aniso(lam):
    return float(lam.size * (lam ** 2).sum() / lam.sum() ** 2)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def run(lam, T, seed):
    rng = np.random.default_rng(seed)
    Sig = np.diag(lam)
    L = np.linalg.cholesky(Sig)
    K = unit(rng.standard_normal((T, D)) @ L.T)
    V = unit(rng.standard_normal((T, DV)))
    W = np.linalg.inv(L)
    Kw = K @ W
    out = {"A_keys": aniso(np.linalg.eigvalsh(np.cov(K.T, bias=True))),
           "A_whitened": aniso(np.linalg.eigvalsh(np.cov(Kw.T, bias=True)))}
    coh = (K @ K.T) ** 2
    np.fill_diagonal(coh, 0)
    out["coh"] = float(coh.sum() / (T * (T - 1)))
    cohw = (Kw @ Kw.T) ** 2
    np.fill_diagonal(cohw, 0)
    out["coh_w"] = float(cohw.sum() / (T * (T - 1)))
    S1 = K.T @ V
    S2 = np.einsum("ia,ib,ic->abc", K, K, V)
    S2w = np.einsum("ia,ib,ic->abc", Kw, Kw, V)
    for name, read in [("d1", lambda q: q @ S1),
                       ("d2", lambda q: np.einsum("a,b,abc->c", q, q, S2)),
                       ("d2w", lambda q: np.einsum("a,b,abc->c", q @ W, q @ W, S2w))]:
        acc = []
        for j in range(T):
            y = read(K[j])
            acc.append(float(np.argmax(V @ y / np.linalg.norm(V, axis=1)) == j))
        out[name + "_acc"] = float(np.mean(acc))
    return out


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    sp = arm_spectra()
    lam_k = mean_spectrum(sp["k"])
    lam_q = mean_spectrum(sp["q"])
    report = {"A_key_spectrum": aniso(lam_k), "A_query_spectrum": aniso(lam_q),
              "eig_k": [float(x) for x in lam_k],
              "eig_q": [float(x) for x in lam_q], "runs": {}}
    print(f"arm spectrum: A_key={report['A_key_spectrum']:.3f} "
          f"A_query={report['A_query_spectrum']:.3f} (d={D})")
    for T in TLIST:
        rr = [run(lam_k, T, 1000 * s + T) for s in range(SEEDS)]
        agg = {k: float(np.mean([r[k] for r in rr])) for k in rr[0]}
        agg["A_keys_emp"] = float(np.mean([r["A_keys"] for r in rr]))
        agg["A_whitened_emp"] = float(np.mean([r["A_whitened"] for r in rr]))
        report["runs"][f"T{T}"] = agg
        print(f"T={T:4d} d1acc {agg['d1_acc']:.3f} d2acc {agg['d2_acc']:.3f} "
              f"d2wacc {agg['d2w_acc']:.3f} | coh {agg['coh']:.5f} "
              f"cohw {agg['coh_w']:.5f} | A {agg['A_keys_emp']:.2f} -> "
              f"{agg['A_whitened_emp']:.2f}")
    with open(OUT, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
