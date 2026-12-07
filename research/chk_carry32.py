"""What does the model actually read: the carry row, or the operands?

The flip test in xcarry.py scores a corrupted row against the answer it implies,
and reports exact match. At width 32 that exact is 0.0, which on its own has two
readings: the model recomputed from the operands and ignored the row, or it
followed the corrupted row on some columns and not others and therefore missed
somewhere. Exact match cannot tell them apart, because one wrong column fails
the whole example.

This probe decodes one checkpoint under four rows and classifies every column
against both answers, so "how often did it read the row" becomes a number:

    true    the real carry row (positive control; should reproduce res)
    flip    the row inverted 0<->1 (what xcarry scores)
    zero    an all-'0' row, same length and byte set
    noise   random 2..9 in every row slot, so no column is a valid carry

Per column it reports P(answer == res), P(answer == implied by the row) and
P(neither). The gap of column i is width + 7 - i bytes, so a read probability
that tracks the gap is reach; one that does not is a layout artifact.

    REBAR_DEV=cpu python chk_carry32.py --ckpt /data/ornith-byte/runs/car32_given.pt --width 32 --n 128
"""

import argparse
import collections
import json
import sys

import numpy as np
import torch

from xcarry import ZERO, ONE, DIGITS, render, operands
from xthink import DEV, PAD, build, forward


def digits_of(buf):
    return [d - ZERO for d in buf]


def put_row(ids, row, width, values):
    """Rewrite the C row in place. `values` is a list of digit values."""
    if row is None:
        return ids
    ids = ids.clone()
    for j in range(ids.shape[0]):
        for i in range(width):
            ids[j, row + i] = ZERO + values[j][i]
    return ids


def decode_digits(model, ids, apos, width):
    """Greedy decode of the `width` answer bytes only, one column at a time."""
    gen = ids.clone()
    for p in range(apos, apos + width):
        gen[:, p] = forward(model, gen)[:, p - 1].argmax(-1)
    return (gen[:, apos: apos + width] - ZERO).tolist()


def make_examples(width, n, seq, rng):
    rows, metas = [], []
    for _ in range(n):
        a = rng.integers(1, 10, size=width).tolist()
        b = rng.integers(1, 10, size=width).tolist()
        txt, apos, plen, meta = render(a, b, "given")
        assert len(txt) <= seq, (len(txt), seq, width)
        rows.append(torch.frombuffer(bytearray(txt), dtype=torch.uint8).long())
        metas.append(meta)
    ids = torch.full((n, seq), PAD, dtype=torch.long)
    for j, t in enumerate(rows):
        ids[j, : len(t)] = t
    return ids.to(DEV), metas


def classify(got, metas, ab, width, cond_rows):
    """Per-column tallies of which answer the model produced, plus offsets.

    `other` on its own is not a finding: a digit that is neither the true answer
    nor the one the row implies is still a specific digit, and its offset from
    the true answer says whether the model was following a rule at all.
    """
    n = len(got)
    av, bv = ab[0].tolist(), ab[1].tolist()
    tally = [collections.Counter() for _ in range(width)]
    offsets = collections.Counter()
    exact_res = exact_row = 0
    for j in range(n):
        a, b = av[j], bv[j]
        res = digits_of(metas[j]["res"])
        implied = [(a[i] + b[i] + cond_rows[j][i]) % 10 for i in range(width)]
        exact_res += int(got[j] == res)
        exact_row += int(got[j] == implied)
        for i in range(width):
            g = got[j][i]
            offsets[(g - res[i]) % 10] += 1
            if g == implied[i] and g != res[i]:
                tally[i]["row"] += 1
            elif g == res[i]:
                tally[i]["res"] += 1
            elif g == implied[i]:
                tally[i]["both"] += 1
            else:
                tally[i]["other"] += 1
    total = n * width
    return tally, {"offsets": {str(k): round(v / total, 4) for k, v in
                              sorted(offsets.items())},
                   "exact_res": round(exact_res / n, 4),
                   "exact_row": round(exact_row / n, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/car32_given.pt")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--save", help="write the full result here so the report's "
                                   "numbers stay traceable without a re-run")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location=DEV, weights_only=False)
    model = build(args.seq)
    model.load_state_dict(ck["model"])
    model.eval()
    assert ck.get("mode") == "given", ck.get("mode")

    rng = np.random.default_rng(args.seed)
    ids, metas = make_examples(args.width, args.n, args.seq, rng)
    apos = metas[0]["ans"]
    row = metas[0]["row"]
    assert all(m["ans"] == apos and m["row"] == row for m in metas), "layout drift"

    true_rows = [digits_of(m["into"]) for m in metas]
    ab = operands(ids, args.width)
    conds = {
        "true": true_rows,
        "flip": [[1 - c for c in r] for r in true_rows],
        "zero": [[0] * args.width for _ in true_rows],
        "noise": rng.integers(2, 10, size=(args.n, args.width)).tolist(),
    }

    out = {"ckpt": args.ckpt, "width": args.width, "n": args.n,
           "gaps": [args.width + 7 - i for i in range(args.width)], "conds": {}}
    with torch.no_grad():
        for name, values in conds.items():
            sub = put_row(ids, row, args.width, values)
            got = decode_digits(model, sub, apos, args.width)
            tally, summ = classify(got, metas, ab, args.width, values)
            per_col = [{k: round(v / args.n, 4) for k, v in t.items()} for t in tally]
            tot = collections.Counter()
            for t in tally:
                tot.update(t)
            out["conds"][name] = {
                "frac_total": {k: round(v / (args.n * args.width), 4) for k, v in tot.items()},
                **summ,
                "per_col": per_col,
            }
            print(json.dumps({"cond": name,
                              "frac_total": out["conds"][name]["frac_total"],
                              "offsets": summ["offsets"],
                              "exact_res": summ["exact_res"],
                              "exact_row": summ["exact_row"]}), flush=True)

    print(json.dumps(out, indent=1))
    if args.save:
        with open(args.save, "w") as f:
            json.dump(out, f, indent=1)
        print("WROTE", args.save, flush=True)
    return out


if __name__ == "__main__":
    main()
