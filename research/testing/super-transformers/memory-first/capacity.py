#!/usr/bin/env python3
"""Capacity and lookup accuracy of the hashed n-gram tables.

Sweeps hash bits at a fixed order set and reports, on data that was never
written:

  occupancy     fraction of buckets ever written (sampled)
  hit_rate      fraction of held-out contexts whose fingerprint is present
                (a collision is a miss, by construction)
  top1_given_hit  of those, fraction whose stored next id is right
  coverage      hit_rate * top1_given_hit, the fraction of positions the
                memory alone predicts correctly

The tables are written from the intent write split plus 90% of the repository
prose; evaluation is the intent test split, the frozen 188-item battery (text
bytes only) and the held-out 10% of the prose. An exact packed-context dict
gives the no-collision ceiling on the intent split, so a loss at low bits is
attributable to collisions rather than to the data.

The context of order k is packed into one uint64 (9 bits per id, up to order
6), so the exact ceiling is a plain group-by, not a streaming sketch.
"""
import json
import os
import sys
import time

import numpy as np

from ngram_memory import NgramMemory, fresh_root, _hash

DATA = "/data/agent-work/tmp/memfirst-data"
ROOT = "/data/agent-work/tmp/memfirst-tables-capacity"
ORDERS = (2, 3, 4, 5, 6)
BITS = (16, 18, 20, 22, 24)
REPO_WRITE_FRAC = 0.9


def streams():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    ids = np.load(os.path.join(DATA, "stream.npy")).astype(np.uint64)
    w0, w1 = meta["split_bounds"]["write"]
    t0, t1 = meta["split_bounds"]["test"]
    repo = np.load(os.path.join(DATA, "repo.npy")).astype(np.uint64)
    cut = int(len(repo) * REPO_WRITE_FRAC)
    return ids[w0:w1], ids[t0:t1], repo[:cut], repo[cut:]


def pack_ctxs(ids, order):
    """Exact context key per position: up to `order` ids, 9 bits each."""
    n = len(ids)
    key = np.zeros(n, dtype=np.uint64)
    for offset in range(order):
        shifted = np.zeros(n, dtype=np.uint64)
        if offset < n:
            shifted[offset:] = ids[: n - offset]
        key = (key << np.uint64(9)) | shifted
    return key


def exact_top1(train, test, order):
    """Exact-dict ceiling: most frequent next id per exact context."""
    ctx = pack_ctxs(train, order)[: len(train) - 1]
    y = train[1:]
    key = (ctx << np.uint64(8)) | y
    uk, cnt = np.unique(key, return_counts=True)
    uc, uy = uk >> np.uint64(8), uk & np.uint64(0xFF)
    o = np.lexsort((-cnt, uc))
    uc, uy, cnt = uc[o], uy[o], cnt[o]
    first = np.ones(len(uc), dtype=bool)
    first[1:] = uc[1:] != uc[:-1]
    best = dict(zip(uc[first].tolist(), uy[first].tolist()))
    tctx = pack_ctxs(test, order)[: len(test) - 1]
    ty = test[1:]
    hit = acc = 0
    for c, yy in zip(tctx.tolist(), ty.tolist()):
        p = best.get(c)
        if p is not None:
            hit += 1
            acc += int(p == yy)
    n = len(ty)
    return {"positions": n, "hit_rate": round(hit / max(1, n), 6),
            "coverage": round(acc / max(1, n), 6)}


def battery_ids():
    return [np.array([256] + list(json.loads(l)["text"].encode()),
                     dtype=np.uint64)
            for l in open(os.path.join(DATA, "battery.jsonl"))]


def battery_stats(mem, bat):
    out = {}
    for oi, order in enumerate(mem.orders):
        hit = acc = n = 0
        for ids in bat:
            b, f = _hash(ids, order, mem.n_buckets, mem.bits)
            rows = np.asarray(mem.tables[oi][b])
            c = rows[:, 2].astype(np.uint32) | (rows[:, 3].astype(np.uint32) << 8)
            match = (c > 0) & (rows[:, 0].astype(np.uint32) == f.astype(np.uint32))
            # row t is the context ending at t and predicts ids[t+1]
            m, top, y = match[:-1], rows[:-1, 1], ids[1:]
            hit += int(m.sum())
            acc += int((m & (top == y)).sum())
            n += len(y)
        out[str(order)] = {"hit_rate": round(hit / max(1, n), 6),
                           "coverage": round(acc / max(1, n), 6)}
    return out


def main():
    train, test, repo_w, repo_h = streams()
    bat = battery_ids()
    out = {"orders": list(ORDERS), "bits": list(BITS),
           "write_positions": int(len(train) + len(repo_w)),
           "intent_write": int(len(train)), "repo_write": int(len(repo_w)),
           "repo_holdout": int(len(repo_h)),
           "test_positions": int(len(test)),
           "oracle_intent": {}, "sweep": []}
    for o in ORDERS:
        out["oracle_intent"][str(o)] = exact_top1(train, test, o)
        print("oracle", o, out["oracle_intent"][str(o)], flush=True)
    fresh_root(ROOT)
    for bits in BITS:
        t0 = time.perf_counter()
        mem = NgramMemory(orders=ORDERS, bits=bits, root=ROOT)
        mem.write(train)
        mem.write(repo_w)
        write_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        st = mem.stats(test)
        lookup_s = time.perf_counter() - t0
        st_repo = mem.stats(repo_h)
        st.update({"write_s": round(write_s, 3),
                   "lookup_s_intent": round(lookup_s, 3),
                   "occupancy": [round(x, 6) for x in mem.occupancy()],
                   "disk_bytes": mem.disk_bytes(),
                   "battery_text": battery_stats(mem, bat),
                   "repo_holdout": {"hit_rate": st_repo["hit_rate"],
                                    "top1_given_hit": st_repo["top1_given_hit"],
                                    "coverage": st_repo["coverage"]}})
        out["sweep"].append(st)
        print(json.dumps({"bits": bits, "bytes": st["table_bytes"],
                          "hit": st["hit_rate"], "top1": st["top1_given_hit"],
                          "coverage": st["coverage"],
                          "repo_cov": st["repo_holdout"]["coverage"],
                          "write_s": st["write_s"]}), flush=True)
        del mem
    with open("results/capacity.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
