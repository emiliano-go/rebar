#!/usr/bin/env python3
"""Cycle-9 pre-registered tests.

1. Per-dimension learned bandwidth for the orthant read at d=32:
   phi_r(k) = exp(beta_r (k . w_r) - beta_r ||k||^2 / 2), beta_r = exp(logbeta_r),
   logbeta initialised at log 2 and optimised jointly with the keys and values.
   Kills the "geometry matters" reading if N=512 perm-full reaches 0.6.
2. Larger PSD seed set at N=512 (seeds 101..106 added to the earlier
   11/22/33), to test whether the PSD mean stays above 0.15.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_matched_state as P  # noqa: E402

RESULTS = os.path.join(HERE, "results")
D, DV = P.D, P.DV


def learned_bandwidth_run(N, seed, steps=300):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 99)
    M = 528
    W = torch.randn(M, D, generator=g)
    K = torch.randn(N, D, requires_grad=True)
    V = torch.randn(N, DV, requires_grad=True)
    logbeta = torch.full((M,), float(torch.log(torch.tensor(2.0))), requires_grad=True)
    opt = torch.optim.Adam([K, V, logbeta], lr=2e-2)
    for _ in range(steps):
        opt.zero_grad()
        Kn = torch.nn.functional.normalize(K, dim=1)
        Vn = torch.nn.functional.normalize(V, dim=1)
        beta = torch.exp(logbeta)
        Z = (Kn @ W.T) * beta - 0.5 * (Kn * Kn).sum(1, keepdim=True) * beta
        F = torch.exp(Z)
        F = F / F.norm(dim=1, keepdim=True)
        Y = torch.nn.functional.normalize((F @ F.T) @ Vn, dim=1)
        loss = torch.nn.functional.cross_entropy(Y @ Vn.T / 0.1, torch.arange(N))
        loss.backward()
        opt.step()
    with torch.no_grad():
        Kn = torch.nn.functional.normalize(K, dim=1)
        Vn = torch.nn.functional.normalize(V, dim=1)
        beta = torch.exp(logbeta)
        Z = (Kn @ W.T) * beta - 0.5 * (Kn * Kn).sum(1, keepdim=True) * beta
        F = torch.exp(Z)
        F = F / F.norm(dim=1, keepdim=True)
        Y = torch.nn.functional.normalize((F @ F.T) @ Vn, dim=1)
        gg = torch.Generator().manual_seed(5)
        full, item = 0, 0.0
        for _ in range(10):
            pi = torch.randperm(N, generator=gg)
            Yp = torch.nn.functional.normalize((F @ F.T) @ Vn[pi], dim=1)
            Sp = Yp @ Vn[pi].T
            full += int(bool((Sp.argmax(1) == torch.arange(N)).all()))
            item += float((Sp.argmax(1) == torch.arange(N)).float().mean())
    return {"perm_full": full / 10, "perm_item": item / 10,
            "beta_mean": float(beta.mean()), "beta_min": float(beta.min()),
            "beta_max": float(beta.max())}


def main():
    os.makedirs(RESULTS, exist_ok=True)
    out = {}
    for seed in [555]:
        r = learned_bandwidth_run(512, seed)
        out[f"learnedb/N512/s{seed}"] = r
        print(f"learned-bandwidth N=512 seed={seed} perm_full={r['perm_full']:.2f} "
              f"perm_item={r['perm_item']:.3f} beta={r['beta_min']:.2f}/{r['beta_mean']:.2f}/{r['beta_max']:.2f}",
              flush=True)
    for seed in [101, 102, 103, 104, 105, 106]:
        K, V = P.optimize(512, "psd", seed)
        W = P.make_W("psd", seed)
        d, f, i = P.test(K, V, "psd", W)
        out[f"psd/N512/s{seed}"] = {"diag": d, "perm_full": f, "perm_item": i}
        print(f"psd seed={seed} N=512 diag={d:.3f} perm_full={f:.2f} perm_item={i:.3f}", flush=True)
    with open(os.path.join(RESULTS, "learned_bandwidth_psd_seeds.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
