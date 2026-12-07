"""Per-byte accuracy of a checkpoint that has to write its chain.

The single-answer tool scores the last byte, which a model can land by luck. A
scratchpad answer of k bytes can be scored two ways and they mean different
things: every written hop correct (the chain was actually produced) or only the
last one correct (which is the answer, and can be right by accident).

Reporting both is what makes "does writing the working help" a fair question
against the single-answer arms: the last written byte of a chain is that
chain's answer, so `final` here is the same event as `acc` there, while `all`
is strictly stricter.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xthink2 import DEV, load_ckpt, logits_of  # noqa: E402


def chain_rows(model, ck, seq, n_per, seed):
    """(depth, ok_all, ok_final, per_pos) for every depth the task covers."""
    sm = np.random.default_rng(seed)
    import xthink2 as x

    rows = []
    for depth in range(1, ck["kmax"] + 1):
        ids = torch.full((n_per, seq), 257, dtype=torch.long)
        aps, nans = [], []
        for b in range(n_per):
            txt, ap, _pp, nan, _d = x.example_fixed(
                ck["task"], depth, sm, ck["given"], 0, ck["arm"])
            t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
            ids[b, :len(t)] = t
            aps.append(ap)
            nans.append(nan)
        assert len(set(aps)) == 1, "ragged answer offsets at depth %d" % depth
        assert len(set(nans)) == 1, "ragged answer lengths at depth %d" % depth
        ap, nan = aps[0], nans[0]
        ids = ids.to(DEV)
        gen = ids.clone()
        ar = torch.arange(n_per, device=DEV)
        per_pos = []
        for j in range(nan):
            with torch.no_grad():
                lg = logits_of(model, gen)
            gen[ar, ap + j] = lg[ar, ap + j - 1].argmax(-1)
            per_pos.append(float((gen[:, ap + j] == ids[:, ap + j]).float().mean()))
        ok_all = float((gen[:, ap:ap + nan] == ids[:, ap:ap + nan]).all(1).float().mean())
        rows.append((depth, nan, ok_all, per_pos[-1], per_pos))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=256, help="examples per depth")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seq", type=int, default=128)
    a = ap.parse_args()

    model, ck = load_ckpt(a.ckpt, a.seq)
    tot = {}
    for s in range(a.seeds):
        for depth, nan, ok_all, ok_fin, per_pos in chain_rows(
                model, ck, a.seq, a.n, 999 + s):
            acc = tot.setdefault(depth, {"nan": nan, "all": 0.0, "fin": 0.0,
                                         "pos": [0.0] * nan, "k": 0})
            acc["all"] += ok_all
            acc["fin"] += ok_fin
            for j, v in enumerate(per_pos):
                acc["pos"][j] += v
            acc["k"] += 1

    print(f"{os.path.basename(a.ckpt)}  task={ck['task']}  "
          f"{a.seeds * a.n} draws per depth")
    for depth in sorted(tot):
        r = tot[depth]
        k = r["k"]
        pos = " ".join(f"{v / k:.3f}" for v in r["pos"])
        print(f"depth {depth}  bytes={r['nan']}  all={r['all'] / k:.4f}  "
              f"final={r['fin'] / k:.4f}  per-byte[{pos}]")
    print(json.dumps({"ckpt": os.path.basename(a.ckpt), "task": ck["task"],
                      "rows": {str(d): {"bytes": tot[d]["nan"],
                                        "all": tot[d]["all"] / tot[d]["k"],
                                        "final": tot[d]["fin"] / tot[d]["k"],
                                        "per_byte": [v / tot[d]["k"]
                                                     for v in tot[d]["pos"]]}
                               for d in sorted(tot)}}))


if __name__ == "__main__":
    main()
