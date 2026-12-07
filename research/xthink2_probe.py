"""How many table applications a checkpoint actually performs.

Asks a depth-k question, then compares the emitted byte against each hop's
value along the chain. A model that reads twice and stops lands on hop 2 for
almost every example and never on hop 3; that failure and "gave up" both score
at chance on plain accuracy, so accuracy alone cannot tell them apart.

The chain is re-derived from the printed table, never from the training loop, so
the bucket does not assume the answer the generator believed it wrote.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xthink2 import (DEV, NSYM, PAD, SYM, example_fixed, load_ckpt,  # noqa: E402
                     logits_of)


def chain_of(txt, k):
    """The k+1 symbol indices the printed table produces from the start."""
    t0 = txt.index(b"T ") + 2
    tbl = txt[t0:t0 + NSYM]
    i0 = txt.index(b"X ") + 2
    x0 = int(txt[i0:txt.index(b"\n", i0)])
    f = [SYM.index(tbl[i:i + 1]) for i in range(NSYM)]
    chain = [x0]
    for _ in range(k):
        chain.append(f[chain[-1]])
    return chain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=999)
    a = ap.parse_args()

    model, ck = load_ckpt(a.ckpt)

    rng = np.random.default_rng(a.seed)
    ids = torch.full((a.n, 128), PAD, dtype=torch.long)
    apos, refs = [], []
    for b in range(a.n):
        txt, apx, _pp, _n, _d = example_fixed(ck["task"], a.depth, rng,
                                             ck["given"], 0, ck["arm"])
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[b, :len(t)] = t
        apos.append(apx)
        refs.append([SYM[c] for c in chain_of(txt, a.depth)])
    ids = ids.to(DEV)
    assert len(set(apos)) == 1, "ragged answer offsets"

    with torch.no_grad():
        lg = logits_of(model, ids.clone())
    pred = lg[torch.arange(a.n, device=DEV), apos[0] - 1].argmax(-1).cpu().numpy()

    tot = {i: 0 for i in range(1, a.depth + 1)}
    other = 0
    for b in range(a.n):
        hit = [i for i in range(1, a.depth + 1) if refs[b][i] == pred[b]]
        if hit:
            tot[max(hit)] += 1
        else:
            other += 1

    print(f"depth {a.depth}  n={a.n}  chance={1 / NSYM:.4f}")
    for i in range(1, a.depth + 1):
        print(f"  answer == hop {i} value : {tot[i]:4d}  {tot[i] / a.n:.4f}")
    print(f"  answer == no hop value  : {other:4d}  {other / a.n:.4f}")
    uniq, cnt = np.unique(pred, return_counts=True)
    top = int(uniq[int(np.argmax(cnt))])
    print(f"  distinct bytes emitted  : {len(uniq)}")
    print(f"  most emitted byte       : {bytes([top])!r} "
          f"{cnt.max()}/{a.n} = {cnt.max() / a.n:.4f}")


if __name__ == "__main__":
    main()
