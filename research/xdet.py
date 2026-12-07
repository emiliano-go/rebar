"""Is a training run here bitwise reproducible?

Every arm in this notebook is compared against another arm at the same seed.
If two runs of the same config land in different places, the resolution of
every comparison is that spread and not the eval's own error bar. This trains
the same config twice in one process and reports the largest weight difference
between the two, with and without torch's deterministic kernels.

Run: python xdet.py --steps 200 --ndist 18 --det 0
     python xdet.py --steps 200 --ndist 18 --det 1
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xqa  # noqa: E402
from xthink import DEV, build, forward, answer_loss  # noqa: E402


def once(steps, det, seed=0):
    torch.manual_seed(seed)
    model = build(128, 256, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    for step in range(1, steps + 1):
        lr = 3e-4 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr
        ids, mask, _ap, _ss, _sl, _d = xqa.gen_batch(16, rng, 128, 0)
        ids, mask = ids.to(DEV), mask.to(DEV)
        lg = forward(model, ids)
        loss = answer_loss(lg, ids, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--ndist", type=int, default=18)
    ap.add_argument("--det", type=int, default=0)
    a = ap.parse_args()

    if a.det:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
    xqa.NFACT, xqa.NDIST = 1, a.ndist

    s1 = once(a.steps, a.det)
    s2 = once(a.steps, a.det)
    worst, name = 0.0, ""
    for k in s1:
        d = float((s1[k].float() - s2[k].float()).abs().max())
        if d > worst:
            worst, name = d, k
    print("dev=%s det=%d steps=%d ndist=%d max|dw|=%.3e on %s  bitwise=%s"
          % (DEV, a.det, a.steps, a.ndist, worst, name, worst == 0.0))


if __name__ == "__main__":
    main()
