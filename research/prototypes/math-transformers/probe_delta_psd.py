#!/usr/bin/env python3
"""Error-correcting (delta-rule) versus plain Hebbian writes at d=32.

The delta rule is one step of recursive least squares:
  S <- S + (v_i - S phi_i) phi_i^T / (phi_i . phi_i)
so after one pass S phi_i = v_i exactly when the features are linearly
independent.  Compared at N=512 on the same optimised key/value geometry:

  hebb_psd    S = sum_i phi_i v_i^T          (one-shot)
  delta_psd   sequential delta writes on PSD features
  delta_lin   sequential delta writes on raw keys (capacity d+1)

Reported: permutation-independent identification (10 random value
reassignments).
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_matched_state as P  # noqa: E402

RESULTS = os.path.join(HERE, "results")
N = 512


def psd_feats(K):
    return torch.einsum("ia,ib->iab", K, K).reshape(K.shape[0], -1)


def delta_state(F, V):
    S = torch.zeros(F.shape[1], V.shape[1])
    for i in range(F.shape[0]):
        phi = F[i]
        pred = phi @ S
        S = S + torch.outer(phi, V[i] - pred) / (phi @ phi).clamp_min(1e-12)
    return S


def evaluate(K, V, read, pi):
    Vp = V[pi]
    if read == "hebb_psd":
        F = psd_feats(K)
        S = F.T @ Vp
    elif read == "delta_psd":
        F = psd_feats(K)
        S = delta_state(F, Vp)
    elif read == "ls_psd":
        F = psd_feats(K)
        G = F.T @ F + 1e-6 * torch.eye(F.shape[1])
        S = torch.linalg.solve(G, F.T @ Vp)
    elif read.startswith("rlsblk"):
        bs = int(read[6:])
        F = psd_feats(K)
        m = F.shape[1]
        nb = m // bs
        Fr = F[:, :nb * bs].reshape(F.shape[0], nb, bs)
        S = torch.zeros(m, Vp.shape[1])
        C = torch.eye(bs).expand(nb, bs, bs).clone() / 1e-3
        for i in range(F.shape[0]):
            phi = Fr[i]                              # (nb, bs)
            Cp = torch.einsum("bij,bj->bi", C, phi)   # (nb, bs)
            denom = (1.0 + (phi * Cp).sum()).clamp_min(1e-12)
            gain = Cp / denom
            err = Vp[i] - phi.reshape(-1) @ S
            S += torch.outer(gain.reshape(-1), err)
            C -= torch.einsum("bi,bj->bij", gain, Cp)
    elif read == "rls_psd":
        F = psd_feats(K)
        S = torch.zeros(F.shape[1], Vp.shape[1])
        C = torch.eye(F.shape[1]) / 1e-3
        for i in range(F.shape[0]):
            phi = F[i]
            Cp = C @ phi
            denom = (1.0 + phi @ Cp).clamp_min(1e-12)
            gain = Cp / denom
            S = S + torch.outer(gain, Vp[i] - phi @ S)
            C = C - torch.outer(gain, Cp)
    else:
        F = K
        S = delta_state(F, Vp)
    Y = torch.nn.functional.normalize(F @ S, dim=1)
    Sp = Y @ Vp.T
    ok = Sp.argmax(1) == torch.arange(K.shape[0])
    return float(ok.float().mean()), bool(ok.all())


def main():
    os.makedirs(RESULTS, exist_ok=True)
    out = {}
    g = torch.Generator().manual_seed(17)
    perms_by_n = {n: [torch.randperm(n, generator=g) for _ in range(10)] for n in (512, 768)}
    for N, seed in [(512, 11), (768, 11)]:
        K, V = P.optimize(N, "psd", seed)
        reads = ["hebb_psd", "delta_psd", "ls_psd", "rls_psd", "delta_lin"] if N == 512 else ["hebb_psd", "ls_psd"]
        for read in reads:
            full, item = 0, 0.0
            perms = perms_by_n[N]
            for pi in perms:
                a, ok = evaluate(K, V, read, pi)
                full += int(ok)
                item += a
            out[f"{read}/N{N}/s{seed}"] = {"perm_full": full / len(perms), "perm_item": item / len(perms)}
            print(f"{read:10s} N={N} seed={seed} perm_full={full/len(perms):.2f} perm_item={item/len(perms):.3f}", flush=True)
    with open(os.path.join(RESULTS, "delta_psd.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
