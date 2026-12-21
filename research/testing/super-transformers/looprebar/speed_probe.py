#!/usr/bin/env python3
"""Forward speed of the LoopReBar depths on the 3.08M arm, CPU, 1 thread.

Speed is a property of the depth configuration, not of the weights, so this
runs on the shipped checkpoint without training. Each cell is the median of
10 timed forwards of a fixed (1, 128) byte batch after one warmup, which is
less noisy than the single 3-rep samples taken inside the training sweep
(that sweep measured 0.9-1.9 s/step for the same amount of work depending on
what else the CPU was doing).

    python speed_probe.py
"""
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/agent-work/wt-test-supertrans-loop"
sys.path.insert(0, os.path.join(ROOT, "model"))

from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
T = 128
REPS = 10


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    x = torch.randint(0, 256, (1, T))
    out = {}
    for name in ("base", "loop2", "loopws"):
        model, _ = load_arm(CKPT)
        model.eval()
        if name in ("loop2", "loopws"):
            d = model.d
            model.loop_enabled = True
            model.loop_max = 8
            model.loop_gate = torch.nn.Parameter(torch.zeros(8, d))
            model.loop_inject = torch.nn.Parameter(torch.zeros(8, d))
            model.loop_proj = torch.nn.Linear(d, d, bias=False)
            torch.nn.init.eye_(model.loop_proj.weight)
            model.workspace = None
            if name == "loopws":
                from loop_workspace import LatentWorkspace
                model.workspace = LatentWorkspace(d, 8)
        for k in (1, 2, 4):
            if name in ("base", "loop2"):
                model.think_mode = "naive" if k > 1 else "off"
                model.n_passes = k
            else:
                model.think_mode = "loop"
                model.think_steps = k
            with torch.no_grad():
                model(x)                     # warmup, mask cache
                times = []
                for _ in range(REPS):
                    t0 = time.perf_counter()
                    model(x)
                    times.append(time.perf_counter() - t0)
            med = statistics.median(times)
            out[f"{name}_k{k}"] = {
                "median_s": round(med, 4),
                "min_s": round(min(times), 4),
                "max_s": round(max(times), 4),
                "bytes_per_s": round(T / med, 1),
            }
            print(f"{name} k={k}: median {med:.3f}s  "
                  f"[{min(times):.3f}, {max(times):.3f}]  {T/med:.0f} B/s",
                  flush=True)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
