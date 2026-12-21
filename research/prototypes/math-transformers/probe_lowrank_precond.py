#!/usr/bin/env python3
"""Structured preconditioner test for the error-correcting carry.

Full RLS needs the M x M inverse feature covariance (M=528 -> 278,784 floats
per head).  Pre-registered test: a low-rank-plus-diagonal preconditioner
C = D + U U^T with rank 64 should recover at least half of the full-RLS
capacity at N=512.

Protocol: take the full-RLS final covariance C_full from one pass, build
  diag      C = diag(C_full)
  r64+diag  C = diag(C_full) + top-64 eigenpairs of (C_full - diag)
  r128+diag the same with 128
  full      C = C_full
then run the sequential error-correcting write with C held fixed (gain
C phi / (1 + phi^T C phi)) on 10 random value reassignments and report
permutation-independent identification.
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


def full_rls_cov(F, V):
    m = F.shape[1]
    S = torch.zeros(m, V.shape[1])
    C = torch.eye(m) / 1e-3
    for i in range(F.shape[0]):
        phi = F[i]
        Cp = C @ phi
        denom = (1.0 + phi @ Cp).clamp_min(1e-12)
        gain = Cp / denom
        S = S + torch.outer(gain, V[i] - phi @ S)
        C = C - torch.outer(gain, Cp)
    return C


def structured(C, rank):
    D = torch.diag(C).clone()
    E = C - torch.diag(D)
    if rank == 0:
        return torch.diag(D)
    ev, Q = torch.linalg.eigh(E)
    idx = torch.argsort(ev, descending=True)[:rank]
    return torch.diag(D) + Q[:, idx] @ torch.diag(ev[idx]) @ Q[:, idx].T


def fixed_precond_write(F, Vp, C):
    S = torch.zeros(F.shape[1], Vp.shape[1])
    for i in range(F.shape[0]):
        phi = F[i]
        Cp = C @ phi
        gain = Cp / (1.0 + phi @ Cp).clamp_min(1e-12)
        S = S + torch.outer(gain, Vp[i] - phi @ S)
    return S


def main():
    os.makedirs(RESULTS, exist_ok=True)
    K, V = P.optimize(N, "psd", 11)
    F = psd_feats(K)
    C_full = full_rls_cov(F, V)
    g = torch.Generator().manual_seed(17)
    perms = [torch.randperm(N, generator=g) for _ in range(10)]
    out = {}
    for name, C in [("full", C_full), ("r128+diag", structured(C_full, 128)),
                    ("r64+diag", structured(C_full, 64)), ("diag", structured(C_full, 0))]:
        full, item = 0, 0.0
        for pi in perms:
            Vp = V[pi]
            S = fixed_precond_write(F, Vp, C)
            Y = torch.nn.functional.normalize(F @ S, dim=1)
            Sp = Y @ Vp.T
            ok = Sp.argmax(1) == torch.arange(N)
            full += int(ok.all())
            item += float(ok.float().mean())
        out[name] = {"perm_full": full / len(perms), "perm_item": item / len(perms)}
        print(f"{name:9s} perm_full={full/len(perms):.2f} perm_item={item/len(perms):.3f}", flush=True)
    with open(os.path.join(RESULTS, "lowrank_precond.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
