#!/usr/bin/env python3
"""Share of one forward pass spent in the shared pool, on CPU.

Times the shipped arm with the pool live against the same forward with the
pool zeroed (attention and slow path unchanged). Median of repeats; the host
runs other agents' jobs, so only the ratio is meaningful, not the absolute.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


class ZeroPool(torch.nn.Module):
    def forward(self, x, layer):
        return torch.zeros_like(x)


if __name__ == "__main__":
    model, ck = C.load_model()
    ids, _ = C.chunk_stream(C.encode_text(C.load_text("val")))
    ids = ids[:4]
    orig = model.pool

    def timed(fn, repeats=7):
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            with torch.no_grad():
                fn()
            ts.append(time.perf_counter() - t0)
        ts.sort()
        return ts[len(ts) // 2]

    model.pool = orig
    t_live = timed(lambda: C.logits_of(model, ids))
    model.pool = ZeroPool()
    t_off = timed(lambda: C.logits_of(model, ids))
    model.pool = orig
    out = {"batch": list(ids.shape), "median_s_live": round(t_live, 4),
           "median_s_pool_off": round(t_off, 4),
           "pool_share": round(1 - t_off / t_live, 4)}
    path = C.save_json("time_share.json", out)
    print(out)
    print("wrote", path)
