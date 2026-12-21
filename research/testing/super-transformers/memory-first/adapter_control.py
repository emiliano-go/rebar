#!/usr/bin/env python3
"""Parameter-matched dense adapter control (prediction 3).

The memory at 1.3 MB holds 327,680 4-byte entries with 5 trained scalars. The
dense control is a zero-init low-rank residual adapter at every block,

    x <- x + B_l(A_l(x)),   A_l: d->r, B_l: r->d

with 8 * 2 * 128 * r parameters: r=16 is 32,768, r=160 is 327,680 - the same
entry count as the 1.3 MB table. Same frozen backbone, same gate-split
batches, same 100 steps, Adam. If the table arm is memory and not extra
weights, it should beat the adapter at matched count.
"""
import json
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import SEQ, load_model

DATA = "/data/agent-work/tmp/memfirst-data"
STEPS = 100
BATCH = 4


class Adapter(nn.Module):
    def __init__(self, model, rank):
        super().__init__()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for blk in model.blocks:
            d = model.d
            self.down.append(nn.Linear(d, rank, bias=False))
            self.up.append(nn.Linear(rank, d, bias=False))
            nn.init.zeros_(self.up[-1].weight)
        self.handles = []
        for li, blk in enumerate(model.blocks):
            self.handles.append(blk.register_forward_hook(self._hook(li)))

    def _hook(self, li):
        def fn(module, inp, output):
            x, k, v = output
            return (x + self.up[li](self.down[li](x)), k, v)
        return fn

    def close(self):
        for h in self.handles:
            h.remove()

    def params(self):
        return sum(p.numel() for p in self.parameters())


def load_streams():
    meta = json.load(open("%s/meta.json" % DATA))
    ids = np.load("%s/stream.npy" % DATA).astype(np.int64)
    b = meta["split_bounds"]
    return {s: ids[b[s][0]:b[s][1]] for s in ("gate", "test")}


def batches(ids, n, seed=7):
    rng = np.random.default_rng(seed)
    return [torch.from_numpy(ids[p:p + SEQ + 1])
            for p in (int(rng.integers(0, len(ids) - SEQ - 2)) for _ in range(n))]


@torch.no_grad()
def bpb(model, ids):
    total, n = 0.0, 0
    for i in range(0, len(ids) - 1, SEQ):
        seg = torch.from_numpy(ids[i:i + SEQ + 1])
        if len(seg) < 2:
            break
        x, y = seg[:-1].unsqueeze(0), seg[1:].unsqueeze(0)
        out = model(x)
        lg = (out[0] if isinstance(out, tuple) else out).float()
        total += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                      y.reshape(-1), reduction="sum"))
        n += y.numel()
    return total / n / float(np.log(2.0))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, _ = load_model()
    streams = load_streams()
    train = batches(streams["gate"], 40)
    out = {"steps": STEPS, "batch": BATCH,
           "baseline_test_bpb": bpb(model, streams["test"]), "arms": []}
    print("baseline", out["baseline_test_bpb"], flush=True)
    for rank in (16, 160):
        ad = Adapter(model, rank)
        opt = torch.optim.Adam(ad.parameters(), lr=1e-3)
        for step in range(STEPS):
            b = train[step % len(train)]
            x, y = b[:-1].unsqueeze(0), b[1:].unsqueeze(0)
            out_ = model(x)
            lg = (out_[0] if isinstance(out_, tuple) else out_)
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        test = bpb(model, streams["test"])
        arm = {"rank": rank, "params": ad.params(),
               "train_loss": round(float(loss.detach()), 6),
               "test_bpb": round(test, 6),
               "delta_vs_base": round(test - out["baseline_test_bpb"], 6)}
        out["arms"].append(arm)
        print(json.dumps(arm), flush=True)
        ad.close()
    with open("results/adapter.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
