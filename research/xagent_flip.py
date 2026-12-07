"""What the trained tool-loop model does with an inconsistent reply.

`xagent.py` scores acc_flip as one number per depth. That number hides two
different behaviours that happen to average to the same thing: a model that
ignores the reply and recomputes scores 1.0, and a model that reads the reply
scores 0.0, so 0.5 is neither. This resolves it per example, using the trained
checkpoint and no new training.

Two measurements:

  per depth      acc_flip at n_per examples, plus the per-example bit string, so
                 "0.000 over 64" can be read as 64 individual failures rather
                 than one aggregate.
  per bucket     for the flipped examples at one depth, how many of the reply's
                 digit positions disagree with the true sum, and the accuracy in
                 each bucket. A full read scores 0.0 in every bucket; a full
                 recomputation scores 1.0 in every bucket; a partial read
                 increases with disagreement.

The third behaviour, a model that reads k of the n+1 digits, is the one this
report finds, and it is visible only in the bucket table.

Usage:
  xagent_flip.py --n_per 64                       # the numbers quoted in §87
  xagent_flip.py --n_per 16 --buckets 4           # what verify_s87.py runs
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xagent import DEV, PAD, build, forward, gen_one  # noqa: E402

CKPT = "/data/ornith-byte/runs/agent_tool.pt"


def load(ckpt=CKPT, seq=192):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build(ck["seq"] if "seq" in ck else seq)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def run_depth(model, n, flip, n_per, seq=192, seed=999):
    """Same greedy decode as xagent.evaluate, but returns per-example hits and
    the meta needed to bucket them. Offsets are constant for a fixed n, so the
    whole batch decodes in one forward per position."""
    rng = np.random.default_rng(seed)
    ids = torch.full((n_per, seq), PAD, dtype=torch.long)
    metas = []
    for bi in range(n_per):
        txt, ap, _s, cs, rs, rl, m = gen_one(n, rng, 1, flip)
        assert len(txt) <= seq
        ids[bi, : len(txt)] = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        metas.append((ap, cs, rs, rl, m))
    ap, cs, rs, rl = (int(metas[0][0]), int(metas[0][1]), int(metas[0][2]), int(metas[0][3]))
    assert all(m[0] == ap for m in metas), "ragged offsets"
    assert all(m[1] == cs and m[2] == rs and m[3] == rl for m in metas), "ragged call/reply"
    ids = ids.to(DEV)
    gen = ids.clone()
    for j in range(cs, rs):
        gen[:, j] = forward(model, gen)[:, j - 1].argmax(-1)
    gen[:, rs: rs + rl] = ids[:, rs: rs + rl]
    gen[:, ap] = forward(model, gen)[:, ap - 1].argmax(-1)
    hits = (gen[:, ap] == ids[:, ap]).tolist()
    return hits, metas


def disagree_digits(m):
    """How many reply digit positions the flip moved away from the true sum."""
    w = m["n"] + 1
    tv, lab, sv = m["thresh"], m["label"], m["sum"]
    sc = max(0, tv - 1) if lab == b">" else tv
    a = str(sv).rjust(w, "0")
    b = str(sc).rjust(w, "0")
    return sum(x != y for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per", type=int, default=64)
    ap.add_argument("--buckets", type=int, default=4, help="depth to bucket")
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()

    model = load(a.ckpt)
    rows = {}
    print(f"{'n':>2} {'flip':>5} {'acc':>6}  per-example")
    for n in (1, 2, 3, 4):
        t0 = time.time()
        hits, _ = run_depth(model, n, 1.0, a.n_per)
        acc = round(sum(hits) / len(hits), 4)
        rows[n] = acc
        print(f"{n:>2} {1.0:>5} {acc:>6.3f}  {''.join('1' if x else '0' for x in hits)}"
              f"  ({time.time() - t0:.0f}s)")

    n = a.buckets
    hits, metas = run_depth(model, n, 1.0, a.n_per)
    buckets = {}
    for hit, meta in zip(hits, metas):
        buckets.setdefault(disagree_digits(meta[4]), []).append(int(hit))
    print(f"\ndepth {n}, flip: accuracy against how many reply digits disagree with the sum")
    for d in sorted(buckets):
        v = buckets[d]
        print(f"  digits changed {d}: n={len(v):>3} acc={sum(v) / len(v):.3f}")
    print("  (full read scores 0.000 in every bucket; full recomputation 1.000;")
    print("   a partial read rises as fewer digits disagree)")
    return rows, {d: (len(v), sum(v) / len(v)) for d, v in buckets.items()}


if __name__ == "__main__":
    main()
