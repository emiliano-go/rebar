#!/usr/bin/env python3
"""Two diagnostics the main arms leave open.

1. Read overhead. The paired end-to-end timing was swamped by host load, so
   this takes the MINIMUM over repeats of one 128-byte forward, which is the
   number load can only make worse. Sites 1/4/8 at bits 20.

2. Battery oracle gates. The gates fit in-domain hurt the frozen battery
   family. This fits the same 5 gates ON the battery (in-sample, an oracle,
   never a result) to separate "the memory has nothing for this family" from
   "the in-domain gates transfer badly". Per-order battery CE is printed too.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import load_model, logits_for
from ngram_memory import NgramMemory, fresh_root
from residual_experiment import MemReader

DATA = "/data/agent-work/tmp/memfirst-data"
ROOT = "/data/agent-work/tmp/memfirst-tables-diag"
ORDERS = (2, 3, 4, 5, 6)
BITS = 20


def main():
    torch.set_num_threads(1)
    model, _ = load_model()
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    ids = np.load(os.path.join(DATA, "stream.npy")).astype(np.int64)
    w0, w1 = meta["split_bounds"]["write"]
    fresh_root(ROOT)
    mem = NgramMemory(orders=ORDERS, bits=BITS, root=ROOT)
    mem.write(ids[w0:w1])

    # ---- 1. read overhead, min of repeats
    x = torch.randint(0, 255, (1, 128))
    def one(reader=None):
        if reader is not None:
            reader.begin(x)
        with torch.no_grad():
            model(x)
    def t_min(fn, n=10):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return min(ts)
    base = t_min(one)
    over = {"base_s": round(base, 4),
            "forward_ms_per_byte": round(base / 128 * 1e3, 4), "sites": {}}
    for label, sites in (("sites1", [0]), ("sites4", [0, 2, 4, 6]),
                         ("sites8", list(range(8)))):
        reader = MemReader(mem, model, sites)
        t = t_min(lambda: one(reader))
        over["sites"][label] = {"s": round(t, 4), "ratio": round(t / base, 4)}
        reader.close()

    # ---- 2. battery oracle gates
    rows = [json.loads(l) for l in open(os.path.join(DATA, "battery.jsonl"))]
    base_lg, tgt, pri = [], [], [[] for _ in ORDERS]
    for r in rows:
        bid = np.array([256] + list(r["text"].encode()), dtype=np.int64)
        base_lg.append(logits_for(model, torch.from_numpy(bid[:-1]).unsqueeze(0))[0])
        tgt.append(torch.from_numpy(bid[1:]))
        for oi, (m, top, conf) in enumerate(mem.lookup(bid)):
            c = torch.from_numpy(np.where(m, conf, 0.0).astype(np.float32))[:-1]
            pri[oi].append((torch.from_numpy(top.astype(np.int64))[:-1], c))
    base_ce = sum(float(F.cross_entropy(l, t)) * len(t)
                  for l, t in zip(base_lg, tgt)) / sum(len(t) for t in tgt)

    # per-item combine (pri is a list of per-item tuples)
    def ce_with(gates):
        tot = n = 0.0
        for i, (l, t) in enumerate(zip(base_lg, tgt)):
            lg = l.clone()
            for oi, g in enumerate(gates):
                top, c = pri[oi][i]
                lg.scatter_add_(1, top.unsqueeze(1), (g * c).unsqueeze(1))
            tot += float(F.cross_entropy(lg, t)) * len(t)
            n += len(t)
        return tot / n

    def ce_single(oi):
        return ce_with([1.0 if j == oi else 0.0 for j in range(len(ORDERS))])

    g = torch.zeros(len(ORDERS), requires_grad=True)
    opt = torch.optim.Adam([g], lr=0.1)
    denom = sum(len(t) for t in tgt)
    for _ in range(300):
        opt.zero_grad()
        parts = []
        for i, (l, t) in enumerate(zip(base_lg, tgt)):
            lg = l.clone()
            for oi in range(len(ORDERS)):
                top, c = pri[oi][i]
                lg = lg.scatter_add(1, top.unsqueeze(1), (g[oi] * c).unsqueeze(1))
            parts.append(F.cross_entropy(lg, t) * len(t))
        loss = torch.stack(parts).sum() / denom
        loss.backward()
        opt.step()
    oracle = {"battery_baseline_bpb": round(base_ce / np.log(2), 6),
              "oracle_gates": [round(float(v), 4) for v in g.detach()],
              "oracle_bpb": round(ce_with(g.detach().numpy()) / np.log(2), 6),
              "single_order_bpb": {str(o): round(ce_single(oi) / np.log(2), 6)
                                   for oi, o in enumerate(ORDERS)}}
    out = {"bits": BITS, "table_bytes": mem.bytes(),
           "read_overhead": over, "battery_oracle": oracle}
    with open("results/diagnostics.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
