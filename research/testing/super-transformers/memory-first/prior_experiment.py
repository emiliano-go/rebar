#!/usr/bin/env python3
"""Does the memory improve the 3.08M arm's held-out BPB?

The backbone is frozen and its logits are cached once. The memory contributes

    logits + sum_k g_k * conf_k * onehot(top_k)

where g is one learned scalar per order (5 parameters total), fit on the gate
split. Tables are written from the write split only; the test split and the
188-item battery are never written and never used to fit a gate.

Arms: bits 16..24, orders 2-6 vs 2-4, a shuffled-table control at bits 20, and
an exact-dict prior as the no-collision ceiling.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import (CORPUS_DIR, SEQ, load_model, logits_for)
from ngram_memory import NgramMemory, fresh_root

DATA = "/data/agent-work/tmp/memfirst-data"
ROOT = "/data/agent-work/tmp/memfirst-tables-prior"
ORDERS = (2, 3, 4, 5, 6)
BITS = (16, 18, 20, 22, 24)

torch.set_num_threads(1)


def load_streams():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    ids = np.load(os.path.join(DATA, "stream.npy")).astype(np.int64)
    b = meta["split_bounds"]
    return {"write": ids[b["write"][0]:b["write"][1]],
            "gate": ids[b["gate"][0]:b["gate"][1]],
            "test": ids[b["test"][0]:b["test"][1]]}


@torch.no_grad()
def cache_logits(model, ids, seq=SEQ):
    """(N-1, 260) logits and the targets they predict, chunked like training."""
    x = torch.from_numpy(ids[:-1]).unsqueeze(0)
    outs = []
    for i in range(0, x.shape[1], seq):
        outs.append(logits_for(model, x[:, i:i + seq]))
    return torch.cat(outs, dim=1)[0], torch.from_numpy(ids[1:])


@torch.no_grad()
def cache_battery(model):
    rows = [json.loads(l) for l in open(os.path.join(DATA, "battery.jsonl"))]
    logits, targets = [], []
    for r in rows:
        ids = np.array([256] + list(r["text"].encode()), dtype=np.int64)
        lg = logits_for(model, torch.from_numpy(ids[:-1]).unsqueeze(0))[0]
        logits.append(lg)
        targets.append(torch.from_numpy(ids[1:]))
    return logits, targets


def prior_arrays(mem, ids):
    """Per order: (top, conf) with conf=0 where the lookup misses."""
    out = []
    for oi, (match, top, conf) in enumerate(mem.lookup(ids)):
        c = np.where(match, conf, 0.0).astype(np.float32)
        out.append((torch.from_numpy(top.astype(np.int64)),
                    torch.from_numpy(c)))
    return out


def combine(base, priors, gates):
    lg = base.clone()
    for (top, conf), g in zip(priors, gates):
        lg.scatter_add_(1, top.unsqueeze(1), (g * conf).unsqueeze(1))
    return lg


def ce(logits, target):
    return float(F.cross_entropy(logits, target))


def fit_gates(base, priors, target, steps=400, lr=0.05):
    g = torch.zeros(len(priors), requires_grad=True)
    opt = torch.optim.Adam([g], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(combine(base, priors, g), target)
        loss.backward()
        opt.step()
    return g.detach()


def bpb_from_ce(c):
    return c / float(np.log(2.0))


def run_arm(mem, cache, label, out, orders_idx=None):
    idx = list(range(len(mem.orders))) if orders_idx is None else orders_idx
    pri = {s: [(t[:-1], c[:-1]) for t, c in prior_arrays(mem, cache[s]["ids"])]
           for s in ("gate", "test")}
    pri = {s: [p[i] for i in idx] for s, p in pri.items()}
    g = fit_gates(cache["gate"]["logits"], pri["gate"], cache["gate"]["target"])
    res = {"label": label, "bits": mem.bits,
           "orders": [mem.orders[i] for i in idx],
           "table_bytes": mem.bytes(),
           "gates": [round(float(v), 4) for v in g],
           "gate_ce": round(ce(combine(cache["gate"]["logits"], pri["gate"], g),
                               cache["gate"]["target"]), 6),
           "test_ce": round(ce(combine(cache["test"]["logits"], pri["test"], g),
                               cache["test"]["target"]), 6)}
    res["test_bpb"] = round(bpb_from_ce(res["test_ce"]), 6)
    out.append(res)
    print(json.dumps(res), flush=True)
    return g


def main():
    model, _ = load_model()
    streams = load_streams()
    cache = {}
    for s in ("gate", "test"):
        lg, tg = cache_logits(model, streams[s])
        cache[s] = {"ids": streams[s], "logits": lg, "target": tg}
    base = {s: ce(cache[s]["logits"], cache[s]["target"]) for s in cache}
    print("baseline", {s: round(bpb_from_ce(v), 6) for s, v in base.items()},
          flush=True)

    out = {"baseline": {s: {"ce": base[s], "bpb": bpb_from_ce(base[s])}
                        for s in base},
           "params": {"gates_per_arm": len(ORDERS)},
           "arms": []}

    fresh_root(ROOT)
    for bits in BITS:
        mem = NgramMemory(orders=ORDERS, bits=bits, root=ROOT)
        mem.write(streams["write"])
        run_arm(mem, cache, "orders2-6_b%d" % bits, out["arms"])
        if bits == 20:
            run_arm(mem, cache, "orders2-4_b20", out["arms"], orders_idx=[0, 1, 2])
            # shuffled-table control: keep confidence, destroy the association
            saved = []
            for t in mem.tables:
                occ = np.flatnonzero(t[:, 3] | t[:, 2])
                vals = np.asarray(t[occ, 1]).copy()
                saved.append((occ, vals))
                np.random.default_rng(0).shuffle(vals)
                t[occ, 1] = vals
            run_arm(mem, cache, "shuffled_b20", out["arms"])
            for t, (occ, vals) in zip(mem.tables, saved):
                t[occ, 1] = vals
        del mem

    # exact-dict ceiling: no collisions at all, same 4-byte information
    ids = streams["write"]
    key = np.zeros(len(ids), dtype=np.uint64)
    for o in range(6):
        sh = np.zeros(len(ids), dtype=np.uint64)
        sh[o:] = ids[: len(ids) - o]
        key = (key << np.uint64(9)) | sh.astype(np.uint64)
    ctx, y = key[: len(ids) - 1], ids[1:].astype(np.uint64)
    u, c = np.unique((ctx << np.uint64(8)) | y, return_counts=True)
    uc, uy = u >> np.uint64(8), u & np.uint64(0xFF)
    o = np.lexsort((-c, uc))
    uc, uy, c = uc[o], uy[o], c[o]
    f = np.ones(len(uc), dtype=bool)
    f[1:] = uc[1:] != uc[:-1]
    best = dict(zip(uc[f].tolist(), uy[f].tolist()))
    for s in ("gate", "test"):
        ids = streams[s]
        k = np.zeros(len(ids), dtype=np.uint64)
        for o_ in range(6):
            sh = np.zeros(len(ids), dtype=np.uint64)
            sh[o_:] = ids[: len(ids) - o_]
            k = (k << np.uint64(9)) | sh.astype(np.uint64)
        top = np.array([best.get(int(v), 0) for v in k[:-1]], dtype=np.int64)
        m = np.array([int(v) in best for v in k[:-1]], dtype=bool)
        out.setdefault("exact6", {})[s] = {
            "hit_rate": round(float(m.mean()), 6),
            "coverage": round(float((m & (top == streams[s][1:])).mean()), 6)}
    print("exact6", out["exact6"], flush=True)

    # battery: only the text bytes are known, no canonical target
    bl, bt = cache_battery(model)
    base_bat = float(sum(ce(lg, tg) * len(tg) for lg, tg in zip(bl, bt))
                     / sum(len(tg) for tg in bt))
    out["battery"] = {"baseline_ce": base_bat,
                      "baseline_bpb": bpb_from_ce(base_bat), "arms": []}
    for bits in (16, 20, 24):
        mem = NgramMemory(orders=ORDERS, bits=bits, root=ROOT)
        mem.write(streams["write"])
        # gates are the ones fit on the framed gate split at the same bits
        g = torch.tensor([a["gates"] for a in out["arms"]
                          if a["label"] == "orders2-6_b%d" % bits][0])
        tot_ce = tot_n = 0.0
        for r, lg, tg in zip([json.loads(l) for l in
                             open(os.path.join(DATA, "battery.jsonl"))], bl, bt):
            ids = np.array([256] + list(r["text"].encode()), dtype=np.int64)
            pri = prior_arrays(mem, ids)
            cl = combine(lg, [(t[:-1], c[:-1]) for t, c in pri], g)
            tot_ce += ce(cl, tg) * len(tg)
            tot_n += len(tg)
        out["battery"]["arms"].append(
            {"bits": bits, "table_bytes": mem.bytes(),
             "ce": round(tot_ce / tot_n, 6),
             "bpb": round(bpb_from_ce(tot_ce / tot_n), 6)})
        print(json.dumps(out["battery"]["arms"][-1]), flush=True)
        del mem

    with open("results/prior.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
