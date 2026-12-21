#!/usr/bin/env python3
"""Numerical identification-capacity frontier of fixed-state reads at d=32.

Permutation-independent capacity (arXiv 2612.03155): keys K (N x d) and
values V (N x dv) are chosen freely and must support retrieval under every
assignment, which is equivalent to every query row identifying its own value.
We optimise K, V directly for the worst-case identification margin

    gamma(K,V) = min_j min_{i != j}  cos(Y_j, V_j) - cos(Y_j, V_i)

where Y = read(K) V and read(K) is the kernel Gram of the chosen rule:
  hebb   C = K K^T
  psd    C = (K K^T) o (K K^T)
  ls     C = K (K^T K + eps I)^-1 K^T   (least-squares / delta read)
  h2     two heads: keys split in halves, values split in halves, concatenated

Reported per N: best (max over restarts) of gamma and of top-1 identification
accuracy. A read has capacity >= N when gamma > 0.
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
D, DV = 32, 32
NS = [128, 192, 256, 384, 512]
STEPS = 500
RESTARTS = 1
READS = ["hebb", "psd", "ls", "h2"]


def readout(K, V, read):
    if read == "h2":
        K1, K2 = K[:, :D // 2], K[:, D // 2:]
        V1, V2 = V[:, :DV // 2], V[:, DV // 2:]
        return torch.cat([(K1 @ K1.T) @ V1, (K2 @ K2.T) @ V2], dim=1)
    C = K @ K.T
    if read == "psd":
        return (C * C) @ V
    if read == "ls":
        return C @ torch.linalg.solve(C + 1e-2 * torch.eye(K.shape[0]), V)
    return C @ V


def ce_loss(K, V, read, tau=0.1):
    K = torch.nn.functional.normalize(K, dim=1)
    V = torch.nn.functional.normalize(V, dim=1)
    Y = torch.nn.functional.normalize(readout(K, V, read), dim=1)
    S = Y @ V.T
    return torch.nn.functional.cross_entropy(S / tau, torch.arange(S.shape[0]))


def margin_loss(K, V, read, tau=0.05):
    K = torch.nn.functional.normalize(K, dim=1)
    V = torch.nn.functional.normalize(V, dim=1)
    Y = torch.nn.functional.normalize(readout(K, V, read), dim=1)
    S = Y @ V.T                       # S[j,i] = cos(Y_j, V_i)
    diag = S.diagonal()
    off = S - torch.diag_embed(diag) - torch.eye(S.shape[0]) * 1e9
    m = diag[:, None] - off          # margin j vs i (j != i), self is -inf
    m = m[~torch.eye(S.shape[0], dtype=bool)]
    m = m.reshape(S.shape[0], -1)
    return -tau * torch.logsumexp(-m / tau, dim=1).mean()


def accuracy(K, V, read):
    K = torch.nn.functional.normalize(K, dim=1)
    V = torch.nn.functional.normalize(V, dim=1)
    Y = torch.nn.functional.normalize(readout(K, V, read), dim=1)
    S = Y @ V.T
    return float((S.argmax(1) == torch.arange(S.shape[0])).float().mean())


def run_one(N, read, seed):
    torch.manual_seed(seed)
    K = torch.randn(N, D, requires_grad=True)
    V = torch.randn(N, DV, requires_grad=True)
    opt = torch.optim.Adam([K, V], lr=2e-2)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = ce_loss(K, V, read)
        loss.backward()
        opt.step()
    with torch.no_grad():
        K = torch.nn.functional.normalize(K, dim=1)
        V = torch.nn.functional.normalize(V, dim=1)
        Y = torch.nn.functional.normalize(readout(K, V, read), dim=1)
        S = Y @ V.T
        diag = S.diagonal()
        off = S - torch.diag_embed(diag) - torch.eye(N) * 1e9
        gamma = float((diag[:, None] - off).min())
        acc = float((S.argmax(1) == torch.arange(N)).float().mean())
    return gamma, acc


def main():
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    out = {}
    for read in READS:
        for N in NS:
            gs, accs = [], []
            for r in range(RESTARTS):
                g, a = run_one(N, read, 1000 * r + N)
                gs.append(g)
                accs.append(a)
            out[f"{read}/N{N}"] = {"gamma": max(gs), "acc": max(accs)}
            print(f"{read:5s} N={N:3d} gamma={max(gs):+.4f} acc={max(accs):.3f} "
                  f"[{time.time()-t0:6.1f}s]", flush=True)
    with open(os.path.join(RESULTS, "capacity_frontier.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("total", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
