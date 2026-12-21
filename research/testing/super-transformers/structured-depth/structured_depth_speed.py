#!/usr/bin/env python3
"""Candidate 13 StructuredDepth: speed of the Monarch FFN vs the dense SwiGLU.

The probe's timings are taken once per design at different moments on a shared
host, so the dense reference drifts between designs. This measures every pair
back to back, alternating dense and structured, and reports the best of many
rounds for both the FFN alone (one 128-byte prefill) and the full arm with all
eight MLPs swapped.

    TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python \
        research/testing/super-transformers/structured-depth/structured_depth_speed.py
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/agent-work/wt-test-supertrans-structured"
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "research", "prototypes", "super-transformers"))

from loader import load_arm                      # noqa: E402
from monarch_ffn import DenseSwiGLU, StructuredSwiGLU  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
T, D = 128, 128
DESIGNS = [(16, 2), (32, 2), (64, 2), (32, 3)]
REPS, ROUNDS = 50, 7


def bench(fn, reps=REPS):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    x = torch.randn(T, D)
    dense = DenseSwiGLU(D, 512)
    rows = {}
    for b, s in DESIGNS:
        mod = StructuredSwiGLU(D, 512, block=b, stages=s)
        mod.eval()
        dense.eval()
        best = {"dense": float("inf"), "structured": float("inf")}
        with torch.no_grad():
            for _ in range(ROUNDS):
                best["dense"] = min(best["dense"], bench(lambda: dense(x)))
                best["structured"] = min(best["structured"], bench(lambda: mod(x)))
        rows["b%d_s%d" % (b, s)] = {
            "ffn_ms_dense": best["dense"] * 1e3,
            "ffn_ms_structured": best["structured"] * 1e3,
            "ffn_speedup": best["dense"] / best["structured"],
            "ffn_params": mod.n_params,
            "ffn_macs": mod.macs,
        }
        print("b=%d s=%d  dense %.4f ms  structured %.4f ms  speedup %.3f"
              % (b, s, best["dense"] * 1e3, best["structured"] * 1e3,
                 best["dense"] / best["structured"]), flush=True)

    # full arm: base vs all eight MLPs swapped to the b64_s2 design
    model, _ = load_arm(CKPT)
    model.eval()
    xi = torch.randint(0, 256, (1, T))
    saved = [blk.mlp for blk in model.blocks]
    swapped = [StructuredSwiGLU(D, 512, block=64, stages=2).eval()
               for _ in model.blocks]
    full = {"base": float("inf"), "structured": float("inf")}
    with torch.no_grad():
        for _ in range(ROUNDS):
            for blk, mlp in zip(model.blocks, saved):
                blk.mlp = mlp
            full["base"] = min(full["base"], bench(lambda: model(xi), reps=5))
            for blk, mlp in zip(model.blocks, swapped):
                blk.mlp = mlp
            full["structured"] = min(full["structured"],
                                     bench(lambda: model(xi), reps=5))
    for blk, mlp in zip(model.blocks, saved):
        blk.mlp = mlp
    print("full arm  base %.2f ms  structured %.2f ms  speedup %.3f"
          % (full["base"] * 1e3, full["structured"] * 1e3,
             full["base"] / full["structured"]), flush=True)
    out = {"ffn": rows,
           "full_arm_ms": {"base": full["base"] * 1e3,
                           "structured_b64_s2": full["structured"] * 1e3,
                           "speedup": full["base"] / full["structured"]}}
    with open(os.path.join(HERE, "speed.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", os.path.join(HERE, "speed.json"))


if __name__ == "__main__":
    main()
