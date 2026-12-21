#!/usr/bin/env python3
"""Multi-site residual reads: does reading at more layers beat one site?

The memory read at layer l is

    x <- x + g * sum_k conf_k * emb[top_k]

with `emb` the arm's own tied embedding (so the read is expressed in the basis
the head decodes) and `conf_k` the capped log count. `g` is one shared scale,
searched on the gate split; no parameter is trained by backprop, because 40
free gates on 40 batches were measured to be optimisation noise (train loss
swung 0.33..2.31 across seeds and the shuffled control overlapped the real
arm). A shared scale makes the 1/4/8-site comparison deterministic.

Tables are written from the write split, the scale is chosen on the gate
split, the test split is only scored. Reads are injected through block
forward hooks, so model/ is not edited.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import SEQ, load_model
from ngram_memory import NgramMemory, fresh_root

DATA = "/data/agent-work/tmp/memfirst-data"
ROOT = "/data/agent-work/tmp/memfirst-tables-residual"
ORDERS = (2, 3, 4, 5, 6)
BITS = 20
TILE = 64
GRID = (-0.2, -0.1, -0.05, -0.02, -0.01, 0.0,
        0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
SELECT_BYTES = 4096


def load_streams():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    ids = np.load(os.path.join(DATA, "stream.npy")).astype(np.int64)
    b = meta["split_bounds"]
    return {s: ids[b[s][0]:b[s][1]] for s in ("write", "gate", "test")}


class MemReader:
    """Per-layer residual reads from the n-gram tables, via forward hooks."""

    def __init__(self, mem, model, sites):
        self.mem = mem
        self.sites = list(sites)
        # unit rows: the raw embedding has norm ~11 and the residual ~10-50,
        # so an un-normalised read at g=0.02 already shifts a late layer by
        # several residual norms (measured: gate BPB 1.67 -> 3.11).
        e = model.emb.weight.detach()
        self.emb = e / e.norm(dim=1, keepdim=True).clamp_min(1e-6)
        self.scale = 0.0
        self.priors = None
        self.tile = {}
        self.handles = [model.blocks[li].register_forward_hook(self._hook(li))
                        for li in self.sites]

    def close(self):
        for h in self.handles:
            h.remove()

    def begin(self, ids):
        flat = ids.reshape(-1).numpy()
        self.priors = [(torch.from_numpy(top.astype(np.int64)),
                        torch.from_numpy(np.where(m, c, 0.0).astype(np.float32)))
                       for (m, top, c) in self.mem.lookup(flat)]
        self.shape = ids.shape
        self.tile = {li: 0 for li in self.sites}

    def _hook(self, li):
        def fn(module, inp, output):
            x, k, v = output
            t0 = self.tile[li] * TILE
            self.tile[li] += 1
            t1 = min(t0 + x.shape[1], self.shape[1])
            add = 0
            for top, conf in self.priors:
                tt = top.reshape(self.shape)[:, t0:t1]
                if tt.numel() == 0:
                    continue
                cc = conf.reshape(self.shape)[:, t0:t1]
                add = add + cc.unsqueeze(-1) * self.emb[tt]
            return (x + self.scale * add, k, v)
        return fn


@torch.no_grad()
def bpb(model, ids, reader=None):
    total, n = 0.0, 0
    for i in range(0, len(ids) - 1, SEQ):
        seg = torch.from_numpy(ids[i:i + SEQ + 1])
        if len(seg) < 2:
            break
        x, y = seg[:-1].unsqueeze(0), seg[1:].unsqueeze(0)
        if reader is not None:
            reader.begin(x)
        out = model(x)
        lg = (out[0] if isinstance(out, tuple) else out).float()
        total += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                      y.reshape(-1), reduction="sum"))
        n += y.numel()
    return total / n / float(np.log(2.0))


def run_arm(mem, model, streams, label, sites, shuffle=False):
    saved = None
    if shuffle:
        saved = []
        rng = np.random.default_rng(0)
        for t in mem.tables:
            occ = np.flatnonzero(t[:, 3] | t[:, 2])
            vals = np.asarray(t[occ, 1]).copy()
            saved.append((occ, vals))
            rng.shuffle(vals)
            t[occ, 1] = vals
    reader = MemReader(mem, model, sites)
    sel = streams["gate"][:SELECT_BYTES]
    curve = []
    for g in GRID:
        reader.scale = g
        v = bpb(model, sel, reader)
        curve.append({"g": g, "gate_bpb": round(v, 6) if np.isfinite(v) else None})
    finite = [r for r in curve if r["gate_bpb"] is not None]
    best = min(finite, key=lambda r: r["gate_bpb"])
    reader.scale = best["g"]
    test = bpb(model, streams["test"], reader)
    arm = {"label": label, "sites": sites, "curve": curve,
           "best_g": best["g"], "best_gate_bpb": best["gate_bpb"],
           "test_bpb": round(test, 6) if np.isfinite(test) else None}
    reader.close()
    if saved is not None:   # restore the real tops for the next arm
        for t, (occ, vals) in zip(mem.tables, saved):
            t[occ, 1] = vals
    print(json.dumps({"label": arm["label"], "sites": arm["sites"],
                      "best_g": arm["best_g"],
                      "best_gate_bpb": arm["best_gate_bpb"],
                      "test_bpb": arm["test_bpb"],
                      "curve": [(r["g"], r["gate_bpb"]) for r in curve]}),
          flush=True)
    return arm


def main():
    torch.set_num_threads(1)
    model, _ = load_model()
    streams = load_streams()
    fresh_root(ROOT)
    mem = NgramMemory(orders=ORDERS, bits=BITS, root=ROOT)
    mem.write(streams["write"])
    out = {"bits": BITS, "orders": list(ORDERS), "table_bytes": mem.bytes(),
           "grid": list(GRID), "select_bytes": SELECT_BYTES,
           "baseline_test_bpb": bpb(model, streams["test"]),
           "baseline_gate_bpb": bpb(model, streams["gate"][:SELECT_BYTES]),
           "arms": []}
    print("baseline", out["baseline_test_bpb"], out["baseline_gate_bpb"],
          flush=True)
    for label, sites, shuffle in (("sites1_L0", [0], False),
                                 ("sites4_L0_2_4_6", [0, 2, 4, 6], False),
                                 ("sites8", list(range(8)), False),
                                 ("sites8_shuffled", list(range(8)), True)):
        out["arms"].append(run_arm(mem, model, streams, label, sites, shuffle))
    with open("results/residual.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
