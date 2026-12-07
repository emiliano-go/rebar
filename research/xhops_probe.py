"""What does the model actually do at depth k? Count the hops it performs.

Why this exists: section 90 reports that a single pass and eight passes both read
1.000 at depth 1 and chance at depths 2-6, and "chance" is a weak claim because
many wrong behaviours average to chance. This probe names the behaviour. Each
generated example carries its own table, so for one output byte there are only a
few meaningful answers:

    no hop      the start symbol itself        (the model skipped the table)
    one hop     f(x0)                          (it applied the table once and
                                                stopped, whatever k was)
    two hops    f(f(x0))                       (correct at k=2)
    ...
    correct     f^k(x0)

`hops_one` guarantees the chain never returns to x0, and f is a permutation, so
"one hop" and "correct" cannot collide: if f(x0) == f(f(x0)) then x0 == f(x0),
which the generator rejects. So the buckets are disjoint and the counts are
attributable.

Chance for a 12-symbol answer: 1/12 = 0.0833 in each named bucket, 9/12 = 0.75 in
"other". A bucket at 1.000 is a mechanism; a flat 0.083 across buckets is noise.

Usage:
    REBAR_DEV=cpu python xhops_probe.py --ckpt /data/ornith-byte/runs/think2_static_hops.pt
    REBAR_DEV=cpu python xhops_probe.py --ckpt /data/ornith-byte/runs/think2_recur_hops.pt --arm recur --passes 8
"""

import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

import xthink2 as X


def parse_table(txt):
    """(x0, f) recovered from the rendered bytes, not from the generator."""
    x0 = int(txt.split(b"\nX ")[1].split(b"\n")[0])
    row = txt.split(b"\nT ")[1].split(b"\n")[0]
    assert len(row) == X.NSYM, (len(row), row)
    f = {i: X.SYM.index(bytes([c])) for i, c in enumerate(row)}
    return x0, f


def chain_of(x0, f, n):
    out = [x0]
    for _ in range(n):
        out.append(f[out[-1]])
    return out


def probe(ckpt, arm="static", passes=1, depths=6, n_per=64, seq=128, seed=5):
    model = X.build("hops", seq, arm)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    if arm == "recur":
        model.n_passes = passes

    rng = np.random.default_rng(seed)
    res = {"ckpt": ckpt.split("/")[-1], "arm": arm, "passes": passes,
           "n_per": n_per, "seed": seed, "rows": {}}
    print("ckpt %s  arm %s  passes %d" % (ckpt.split("/")[-1], arm, passes))
    hdr = "k   " + "".join("  hop%-2d" % i for i in range(0, depths + 1)) + "   other"
    print(hdr)
    for k in range(1, depths + 1):
        ids = torch.full((n_per, seq), X.PAD, dtype=torch.long)
        aps = torch.zeros(n_per, dtype=torch.long)
        chains = []
        for b in range(n_per):
            txt, ap, _pp, _m = X.hops_one(k, rng, 0)
            t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
            assert len(t) <= seq
            ids[b, : len(t)] = t
            aps[b] = ap
            x0, f = parse_table(txt)
            chains.append(chain_of(x0, f, k))
        ap = int(aps[0])
        assert bool((aps == ap).all()), "ragged answer offsets at k=%d" % k
        ids = ids.to(X.DEV)
        with torch.no_grad():
            got = X.logits_of(model, ids)[:, ap - 1].argmax(-1).tolist()
        counts = [0] * (k + 2)  # hop 0..k, then "other"
        sym_of = {c: i for i, c in enumerate(X.SYM)}  # byte value -> symbol index
        for b in range(n_per):
            sym = sym_of.get(got[b], -1)
            hit = None
            for h in range(k + 1):
                if sym == chains[b][h]:
                    hit = h
                    break
            counts[hit if hit is not None else k + 1] += 1
        row = "%-4d" % k
        for h in range(k + 1):
            row += "  %.3f" % (counts[h] / n_per)
        row += " " * 6 * (depths + 1 - (k + 1)) + "   %.3f" % (counts[k + 1] / n_per)
        hist = {}
        for g in got:
            ch = chr(g) if 32 <= g < 127 else "?"
            hist[ch] = hist.get(ch, 0) + 1
        top = sorted(hist.items(), key=lambda kv: -kv[1])[:5]
        row += "    emit " + " ".join("%s:%d" % kv for kv in top)
        print(row)
        res["rows"][str(k)] = {"buckets": [counts[h] / n_per for h in range(k + 1)],
                               "other": counts[k + 1] / n_per,
                               "emit": dict(top)}
    print("chance per named hop = %.4f, other = %.4f" % (1.0 / X.NSYM, (X.NSYM - 1) / X.NSYM))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", default="static", choices=("static", "recur"))
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--depths", type=int, default=6)
    ap.add_argument("--n_per", type=int, default=64)
    ap.add_argument("--save", default="")
    ap.add_argument("--seq", type=int, default=128)
    a = ap.parse_args()
    res = probe(a.ckpt, a.arm, a.passes, a.depths, a.n_per, a.seq)
    if a.save:
        with open(a.save, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
        print("saved %s" % a.save)


if __name__ == "__main__":
    main()
