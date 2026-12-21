#!/usr/bin/env python3
"""Controls that decide how to read the SGAT swap results.

The distilled pools changed next-byte CE by up to -0.94 nats. Before calling
that an SGAT win, measure what merely removing the pool does:

  shipped     the arm as it is
  pool_off    every layer's pool contribution zeroed
  L<i>_off    one layer's pool zeroed
  sgat_random an untrained SGAT pool at the same budget

CPU only. Writes results/pool_off_control.json.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from sgat_pool import build_sgat  # noqa: E402


def ce_with(model, ids, target, fn):
    orig = model.pool
    model.pool = fn(orig)
    try:
        with torch.no_grad():
            logits = C.logits_of(model, ids)
    finally:
        model.pool = orig
    return C.ce_rows(logits, target)


class ZeroPool(torch.nn.Module):
    def forward(self, x, layer):
        return torch.zeros_like(x)


class LayerOff(torch.nn.Module):
    def __init__(self, pool, layer):
        super().__init__()
        self.pool, self.layer = pool, layer

    def forward(self, x, li):
        return torch.zeros_like(x) if li == self.layer else self.pool(x, li)


if __name__ == "__main__":
    model, ck = C.load_model()
    ids, target = C.chunk_stream(C.encode_text(C.load_text("val")))
    ids, target = ids[:32], target[:32]
    print("eval %s chunks" % (tuple(ids.shape),), flush=True)

    out = {"chunks": int(ids.shape[0]), "bytes": int(ids.numel())}
    out["shipped_ce"] = ce_with(model, ids, target, lambda p: p)
    out["pool_off_ce"] = ce_with(model, ids, target, lambda p: ZeroPool())
    out["layer_off_ce"] = {
        "L%d" % li: ce_with(model, ids, target, lambda p, li=li: LayerOff(p, li))
        for li in range(C.N_LAYERS)}
    torch.manual_seed(0)
    rand = build_sgat(C.D, C.N_LAYERS, 790_528, groups=2, top_k=8, router="entropy")
    out["sgat_random_ce"] = ce_with(model, ids, target, lambda p: rand)
    out["sgat_random_params"] = rand.param_count()

    path = C.save_json("pool_off_control.json", out)
    print("shipped %.6f  pool_off %.6f" % (out["shipped_ce"], out["pool_off_ce"]))
    print("layer off:", {k: round(v, 6) for k, v in out["layer_off_ce"].items()})
    print("sgat random (n=%d) %.6f" % (out["sgat_random_params"], out["sgat_random_ce"]))
    print("wrote", path)
