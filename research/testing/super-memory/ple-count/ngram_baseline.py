#!/usr/bin/env python3
"""Exact n-gram count memory: heldout bpc, table entries/bytes, lookup latency.

The memory substrate of the COUNT/PLE direction, measured without training.
CPU only.
"""
import collections
import json
import math
import os
import time

TRAIN = "/data/ornith-byte/corpus/train.txt"
VAL = "/data/ornith-byte/corpus/val.txt"
SLICE = 2_000_000
EVAL = 100_000
MAX = 5
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ngram_results.json")


def main():
    train = open(TRAIN, "rb").read()[:SLICE]
    val = open(VAL, "rb").read()[:EVAL]
    counts = {n: collections.Counter() for n in range(1, MAX + 1)}
    t0 = time.time()
    tup = ()
    for b in train:
        tup = (tup + (b,))[-MAX:]
        for n in range(1, len(tup) + 1):
            counts[n][tup[-n:]] += 1
    build_s = time.time() - t0
    res = {"slice_bytes": len(train), "eval_bytes": len(val),
           "build_s": build_s, "orders": {}}
    for n in range(1, MAX + 1):
        res["orders"][n] = {
            "entries": len(counts[n]),
            "key_bytes": sum(len(k) for k in counts[n]),
        }
    # stupid backoff, evaluate each max order on the same heldout bytes
    for maxn in range(1, MAX + 1):
        t0 = time.time()
        nll = 0.0
        ctx = ()
        for b in val:
            p = None
            for n in range(min(maxn, len(ctx)), 0, -1):
                c = counts[n].get(ctx[-n:])
                if c:
                    if n == 1:
                        p = c / len(train)
                    else:
                        h = counts[n - 1].get(ctx[-n + 1:])
                        if h:
                            p = 0.4 * (c / h)
                    break
            if p is None:
                p = 1e-9
            nll -= math.log(p)
            ctx = (ctx + (b,))[-MAX:]
        bpc = nll / len(val) / math.log(2)
        res["orders"][maxn]["bpc"] = bpc
        res["orders"][maxn]["eval_s"] = time.time() - t0
        res["orders"][maxn]["us_per_byte"] = (time.time() - t0) / len(val) * 1e6
        res["orders"][maxn]["dict_bytes_est"] = sum(
            len(counts[k]) * (k + 60) for k in range(1, maxn + 1))
        print("max order %d: bpc %.4f  entries %d  %.2f us/byte" % (
            maxn, bpc, sum(len(counts[k]) for k in range(1, maxn + 1)),
            res["orders"][maxn]["us_per_byte"]), flush=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
