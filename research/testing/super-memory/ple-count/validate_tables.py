#!/usr/bin/env python3
"""Validate COUNT/PLE table construction and gating: bytes, collisions, latency, recall.

No training: construction arithmetic, lookup cost and the training-free pointer
copy.  CPU only.
"""
import collections
import json

import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ple_count as P  # noqa: E402

TRAIN = "/data/ornith-byte/corpus/train.txt"
VAL = "/data/ornith-byte/corpus/val.txt"
SLICE = 2_000_000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_results.json")


def unique_counts(data, maxn=4):
    counts = {n: set() for n in range(2, maxn + 1)}
    tup = ()
    for b in data:
        tup = (tup + (b,))[-maxn:]
        for n in range(2, len(tup) + 1):
            counts[n].add(tup[-n:])
    return {n: len(v) for n, v in counts.items()}


def main():
    train = np.frombuffer(open(TRAIN, "rb").read()[:SLICE], dtype=np.uint8)
    val = np.frombuffer(open(VAL, "rb").read(), dtype=np.uint8)
    u = unique_counts(train)
    dim, orders = 8, (2, 3, 4)
    res = {"unique_ngrams": u, "dim": dim, "orders": list(orders)}
    res["collisions"] = {}
    for bits in (17, 20, 22):
        B = 1 << bits
        res["collisions"][bits] = {}
        for n, k in u.items():
            load = k / B
            distinct = B * (1 - (1 - 1 / B) ** k)
            res["collisions"][bits][n] = {
                "load": load,
                "expected_distinct_buckets": distinct,
                "collision_fraction": 1 - distinct / k,
            }
    res["table_bytes"] = {
        "%dL" % L: {str(bits): L * len(orders) * (1 << bits) * dim * 4
                    for bits in (17, 20, 22)} for L in (4, 6, 8, 12)}
    # latency: forward only, scalar vs channel gate, same small geometry
    ids = torch_ids = None
    import torch
    g = torch.Generator().manual_seed(0)
    ids = P.batch(train, g, 8, 192)
    res["latency"] = {}
    for gate in ("scalar", "channel"):
        m = P.ByteLM(d=128, layers=2, heads=4, ffn=512, ctx=192, use_ple=True,
                     gate=gate)
        [x.fill(train) for x in m.mems]
        m.eval()
        with torch.no_grad():
            for _ in range(2):
                m(ids)
            t0 = time.time()
            for _ in range(10):
                m(ids)
            res["latency"][gate] = (time.time() - t0) / 10
    res["latency"]["ple_overhead_scalar"] = (
        (res["latency"]["scalar"] - res["latency"]["channel"]) /
        res["latency"]["channel"])
    # planted-fact recall of the training-free pointer copy (random model)
    m = P.ByteLM(d=128, layers=2, heads=4, ffn=512, ctx=192, use_ple=True,
                 gate="scalar")
    [x.fill(train) for x in m.mems]
    res["planted"] = P.probe(m, val, trials=20)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
