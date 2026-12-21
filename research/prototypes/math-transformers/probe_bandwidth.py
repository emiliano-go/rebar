#!/usr/bin/env python3
"""Pre-registered cycle-8 tests: bandwidth sweep of the orthant read at N=512
and a 3-seed repeat of PSD at N=512 (to resolve the 0.2-0.6 spread)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_matched_state as P  # noqa: E402

RESULTS = os.path.join(HERE, "results")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    out = {}
    for beta in ["0.5", "1", "2", "4"]:
        kind = f"rff528@{beta}"
        for N in [256, 512]:
            K, V = P.optimize(N, kind, 9000 + int(float(beta) * 10))
            W = P.make_W(kind, 9000 + int(float(beta) * 10))
            d, f, i = P.test(K, V, kind, W)
            out[f"rff528@{beta}/N{N}"] = {"diag": d, "perm_full": f, "perm_item": i}
            print(f"rff528 beta={beta} N={N} diag={d:.3f} perm_full={f:.2f} perm_item={i:.3f}", flush=True)
    for seed in [11, 22, 33]:
        K, V = P.optimize(512, "psd", seed)
        W = P.make_W("psd", seed)
        d, f, i = P.test(K, V, "psd", W)
        out[f"psd/N512/s{seed}"] = {"diag": d, "perm_full": f, "perm_item": i}
        print(f"psd seed={seed} N=512 diag={d:.3f} perm_full={f:.2f} perm_item={i:.3f}", flush=True)
    with open(os.path.join(RESULTS, "bandwidth_seeds.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
