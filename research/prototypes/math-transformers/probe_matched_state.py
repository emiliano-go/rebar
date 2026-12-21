#!/usr/bin/env python3
"""Matched-state capacity: PSD cone versus orthant (softmax) random features.

The cycle-5 result put the PSD read of 32-dimensional keys in the [256, 512)
permutation-independent capacity bracket.  The PSD feature count at d=32 is
d(d+1)/2 = 528, so a *state-matched* first-moment read must use 528 features,
not 32.  We compare, at equal state floats (M features x 32 values):

  psd        rank-one PSD features  phi(k) = k k^T           M = 528
  rff528     positive random features of exp(beta k.w)       M = 528
  rff1024    the same with M = 1024 (2x the PSD state)
  lin32      plain keys                                       M = 32

All feature rows are normalised, so every read is a cosine-kernel Hebbian
memory.  Keys and values are optimised for diagonal identification exactly as
in probe_perm_capacity.py, then 10 random value reassignments are tested.
"""
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
D, DV = 32, 32
NS = [128, 256]
STEPS = 300
PERMS = 10


def parse_kind(kind):
    """'rff528' -> ('rff528', 2.0); 'rff528@1' -> ('rff528', 1.0)."""
    if "@" in kind:
        base, b = kind.split("@")
        return base, float(b)
    return kind, 2.0


def make_W(kind, seed):
    base, _ = parse_kind(kind)
    if not base.startswith("rff"):
        return None
    M = int(base[3:])
    g = torch.Generator().manual_seed(seed + 99)
    return torch.randn(M, D, generator=g)


def features(K, kind, W):
    base, beta = parse_kind(kind)
    if base == "psd":
        return torch.einsum("ia,ib->iab", K, K).reshape(K.shape[0], -1)
    if base.startswith("rff"):
        Z = beta * (K @ W.T) - beta * 0.5 * (K * K).sum(1, keepdim=True)
        F = torch.exp(Z)
        return F / F.norm(dim=1, keepdim=True)
    return K


def readout(K, V, kind, W):
    F = features(K, kind, W)
    return (F @ F.T) @ V


def optimize(N, kind, seed):
    torch.manual_seed(seed)
    W = make_W(kind, seed)
    K = torch.randn(N, D, requires_grad=True)
    V = torch.randn(N, DV, requires_grad=True)
    opt = torch.optim.Adam([K, V], lr=2e-2)
    for _ in range(STEPS):
        opt.zero_grad()
        Kn = torch.nn.functional.normalize(K, dim=1)
        Vn = torch.nn.functional.normalize(V, dim=1)
        Y = torch.nn.functional.normalize(readout(Kn, Vn, kind, W), dim=1)
        loss = torch.nn.functional.cross_entropy(Y @ Vn.T / 0.1, torch.arange(N))
        loss.backward()
        opt.step()
    return (torch.nn.functional.normalize(K, dim=1).detach(),
            torch.nn.functional.normalize(V, dim=1).detach())


def test(K, V, kind, W):
    Y = torch.nn.functional.normalize(readout(K, V, kind, W), dim=1)
    S = Y @ V.T
    diag = float((S.argmax(1) == torch.arange(S.shape[0])).float().mean())
    g = torch.Generator().manual_seed(5)
    full, item = 0, 0.0
    for _ in range(PERMS):
        pi = torch.randperm(K.shape[0], generator=g)
        Yp = torch.nn.functional.normalize(readout(K, V[pi], kind, W), dim=1)
        Sp = Yp @ V[pi].T
        full += int(bool((Sp.argmax(1) == torch.arange(K.shape[0])).all()))
        item += float((Sp.argmax(1) == torch.arange(K.shape[0])).float().mean())
    return diag, full / PERMS, item / PERMS


def main():
    os.makedirs(RESULTS, exist_ok=True)
    out = {}
    for kind in ["lin32", "psd", "rff528", "rff1024"]:
        for N in NS:
            K, V = optimize(N, kind, 4242 + N)
            W = make_W(kind, 4242 + N)
            diag, full, item = test(K, V, kind, W)
            out[f"{kind}/N{N}"] = {"diag": diag, "perm_full": full, "perm_item": item}
            print(f"{kind:8s} N={N:3d} diag={diag:.3f} perm_full={full:.2f} perm_item={item:.3f}", flush=True)
    with open(os.path.join(RESULTS, "matched_state.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
