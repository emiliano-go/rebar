"""Which offset actually predicts which position?

The teacher-forced probe reads 0.68 agreement at offset 2; the serving loop reads
0.13. One of the two is measuring something else, and an off-by-one in the draft
alignment would explain it exactly. So this asks the question the loop assumes:
for every (offset o, vote v) pair, how often does the head's draft from the last
hidden agree with the trunk's vote at chunk index v? The loop needs the diagonal
v = o-2. If a different cell is far higher, the draft is aligned wrongly and the
scheme is much better than the loop reports.

Accumulated over real rows and over rounds of a live stream, so the served case
and the teacher-forced case are in one table.

Usage:
    python align_probe.py --ckpt /data/ornith-byte/runs/qa_mb4.pt --k 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbhead                          # noqa: E402
import xtalk as X                      # noqa: E402
from faststream import Stepper, draft   # noqa: E402
from xtalk_serve import load_arm, prompts   # noqa: E402

DEV = "cuda"


@torch.no_grad()
def served(model, rows, k: int, n_gen: int, table: dict) -> int:
    """Run the loop and score every (o, v) pair at every round."""
    rounds = 0
    for row in rows:
        sp = Stepper(model, False)
        sp.prime(row[:-1])
        lg, hid, _t = sp.advance(torch.tensor([[row[-1]]], dtype=torch.long,
                                              device=DEV))
        pend, pend_h = int(lg[0, 0].argmax()), hid[0, 0]
        n = 0
        while n < n_gen:
            d = [pend] + [int(x) for x in draft(model, pend_h[None], k)[:, 0]]
            d = d[:k]
            lg, hid, _t = sp.advance(torch.tensor([d], dtype=torch.long,
                                                  device=DEV))
            votes = [int(x) for x in lg[0].argmax(-1)]
            for o in range(2, k + 1):
                h_o = int(torch.nn.functional.linear(
                    pend_h[None] + model.mb.depth[o - 2],
                    model.emb.weight).argmax(-1))
                for v in range(min(k - 1, len(votes))):
                    c = table.setdefault((o, v), [0, 0])
                    c[0] += int(h_o == votes[v])
                    c[1] += 1
            p = 0
            for j in range(1, len(d)):
                if votes[j - 1] == d[j]:
                    p = j
                else:
                    break
            commit = d[:p + 1]
            sp.rollback(len(commit), len(d))
            pend, pend_h = int(lg[0, p].argmax()), hid[0, p]
            n += len(commit)
            rounds += 1
            if X.MARK_E in commit:
                break
    return rounds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--streams", type=int, default=6)
    ap.add_argument("--n_gen", type=int, default=16)
    ap.add_argument("--out")
    a = ap.parse_args()
    model, ck = load_arm(a.ckpt)
    mix = tuple(ck.get("phrasing_mix", (0,)))
    phr = int(ck.get("phrasing_held_out", 1))
    if phr in mix:
        phr = int(mix[0])
    rng = np.random.default_rng(7)
    rows = [prompts(t, phr, X.draw_payload(t, rng), X.skill_label(t))
            for t in X.TASKS[:a.streams]]
    table: dict = {}
    rounds = served(model, rows, a.k, a.n_gen, table)
    out = [{"stage": "setup", "k": a.k, "phr": phr, "rounds": rounds}]
    print(json.dumps(out[-1]), flush=True)
    for (o, v) in sorted(table):
        hit, tot = table[(o, v)]
        out.append({"stage": "cell", "offset": o, "vote": v,
                    "agree": round(hit / max(1, tot), 4), "n": tot,
                    "needed": v == o - 2})
        print(json.dumps(out[-1]), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in out) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
