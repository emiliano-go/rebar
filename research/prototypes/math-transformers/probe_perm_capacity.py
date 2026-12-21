#!/usr/bin/env python3
"""Permutation-independent capacity versus diagonal identification at d=32.

arXiv 2612.03155 defines capacity as retrieval under *every* assignment of
values to keys, with one fixed choice of representations.  Cycle 3 measured
the weaker diagonal notion (each stored key retrieves its own value) and found
N >= d^2.  Here, after the same optimisation, the values are randomly
permuted and the query of key j is required to retrieve the value assigned to
key j.  A configuration survives permutation pi only if every item does.

Reported per N and read: diagonal accuracy, the fraction of random
permutations that are fully correct, and the mean per-item accuracy over
permutations.
"""
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
D, DV = 32, 32
NS = [32, 64, 128, 256]
STEPS = 500
PERMS = 25


def readout(K, V, read):
    C = K @ K.T
    if read == "psd":
        return (C * C) @ V
    if read == "ls":
        return C @ torch.linalg.solve(C + 1e-2 * torch.eye(K.shape[0]), V)
    return C @ V


def optimize(N, read, seed):
    torch.manual_seed(seed)
    K = torch.randn(N, D, requires_grad=True)
    V = torch.randn(N, DV, requires_grad=True)
    opt = torch.optim.Adam([K, V], lr=2e-2)
    for _ in range(STEPS):
        opt.zero_grad()
        Kn = torch.nn.functional.normalize(K, dim=1)
        Vn = torch.nn.functional.normalize(V, dim=1)
        Y = torch.nn.functional.normalize(readout(Kn, Vn, read), dim=1)
        loss = torch.nn.functional.cross_entropy(Y @ Vn.T / 0.1, torch.arange(N))
        loss.backward()
        opt.step()
    return (torch.nn.functional.normalize(K, dim=1).detach(),
            torch.nn.functional.normalize(V, dim=1).detach())


def acc(K, V, read):
    Y = torch.nn.functional.normalize(readout(K, V, read), dim=1)
    S = Y @ V.T
    return float((S.argmax(1) == torch.arange(S.shape[0])).float().mean())


def main():
    os.makedirs(RESULTS, exist_ok=True)
    out = {}
    g = torch.Generator().manual_seed(7)
    for read in ["hebb", "psd", "ls"]:
        for N in NS:
            K, V = optimize(N, read, 1234 + N)
            diag = acc(K, V, read)
            full, item = 0, 0.0
            for _ in range(PERMS):
                pi = torch.randperm(N, generator=g)
                a = acc(K, V[pi], read)          # per-item mean over the permuted bank
                # full correctness: query j retrieves the value now assigned to j
                Y = torch.nn.functional.normalize(readout(K, V[pi], read), dim=1)
                S = Y @ V[pi].T
                ok = bool((S.argmax(1) == torch.arange(N)).all())
                full += int(ok)
                item += a
            out[f"{read}/N{N}"] = {"diag_acc": diag, "perm_full": full / PERMS,
                                   "perm_item_acc": item / PERMS}
            print(f"{read:5s} N={N:3d} diag={diag:.3f} perm_full={full/PERMS:.2f} "
                  f"perm_item={item/PERMS:.3f}", flush=True)
    with open(os.path.join(RESULTS, "perm_capacity.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
