#!/usr/bin/env python3
"""Learned structured preconditioner for the error-correcting carry.

Pre-registered cycle 13: C = D + U U^T with at most 4k floats per head,
trained end-to-end (not truncated from the full inverse covariance), must
reach 0.5 permutation-independent identification at N=512.

Budget: M = 528 diagonal entries + 528*r off-diagonal, so r = 6 gives 3696
floats.  The write is the sequential error-correcting recursion with C held
fixed; the loss is the identification cross entropy at the final read.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_matched_state as P  # noqa: E402

RESULTS = os.path.join(HERE, "results")
N, RANK, STEPS = 512, 6, 40


def psd_feats(K):
    return torch.einsum("ia,ib->iab", K, K).reshape(K.shape[0], -1)


def write_read(F, V, C):
    S = torch.zeros(F.shape[1], V.shape[1])
    for i in range(F.shape[0]):
        phi = F[i]
        Cp = C @ phi
        gain = Cp / (1.0 + phi @ Cp).clamp_min(1e-12)
        S = S + torch.outer(gain, V[i] - phi @ S)
    return F @ S


def evaluate(F, V, C, perms):
    full, item = 0, 0.0
    with torch.no_grad():
        for pi in perms:
            Vp = V[pi]
            Y = torch.nn.functional.normalize(write_read(F, Vp, C), dim=1)
            Sp = Y @ Vp.T
            ok = Sp.argmax(1) == torch.arange(N)
            full += int(ok.all())
            item += float(ok.float().mean())
    return full / len(perms), item / len(perms)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    K, V = P.optimize(N, "psd", 11)
    F = psd_feats(K)
    torch.manual_seed(0)
    logD = torch.zeros(F.shape[1], requires_grad=True)
    U = torch.nn.Parameter(torch.randn(F.shape[1], RANK) * 0.01)
    opt = torch.optim.Adam([logD, U], lr=1e-2)
    g = torch.Generator().manual_seed(17)
    perms = [torch.randperm(N, generator=g) for _ in range(10)]
    train = perms[:4]
    test = perms[4:]
    for step in range(STEPS):
        pi = train[step % len(train)]
        C = torch.diag(torch.exp(logD)) + U @ U.T
        Y = torch.nn.functional.normalize(write_read(F, V[pi], C), dim=1)
        loss = torch.nn.functional.cross_entropy(Y @ V[pi].T / 0.1, torch.arange(N))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(f"step {step:3d} loss {float(loss):.3f}", flush=True)
    with torch.no_grad():
        C = torch.diag(torch.exp(logD)) + U @ U.T
    full, item = evaluate(F, V, C, test)
    nfloats = F.shape[1] + F.shape[1] * RANK
    out = {"rank": RANK, "floats_per_head": nfloats, "train_perms": len(train),
           "test_perms": len(test), "perm_full": full, "perm_item": item}
    print(f"learned C rank={RANK} floats={nfloats} perm_full={full:.2f} perm_item={item:.3f}")
    with open(os.path.join(RESULTS, "learned_precond.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
