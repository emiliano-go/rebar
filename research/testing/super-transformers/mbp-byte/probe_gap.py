"""MBP-Byte quality gap: h_t + b1 against h_{t+1}, with equal probe capacity.

The shipped arm's own output head is miscalibrated on these prompts (its
free-running CE is far above what a linear probe on the same hidden state
reaches), so comparing the 2-byte head to the arm's CE at t+1 is not fair.
This measures the fair gap instead: train the same probe on

    A: [h_t ; emb(b1)]   -> b2      (what one forward + 2-byte head can see)
    B:  h_{t+1}         -> b2      (what a second forward would see)
    C: [h_{t+1}; emb(b1)] -> b2     (control: B's information plus b1)

on half the held-out positions and score the other half.  gap = CE(A) - CE(B)
is the quality price of committing byte 2 without the forward that reads it.
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, os.path.join(ROOT, "model"))
from loader import load_arm  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_indomain import CKPT, segments, split_rows, VOCAB  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


@torch.no_grad()
def collect_pair(model, segs):
    hp, hn_, b1s, b2s, m2s = [], [], [], [], []
    for seg, m in segs:
        x = torch.from_numpy(seg)[None, :]
        _logits, _bank, h = model(x, return_hidden=True)
        hp.append(h[0, :-2].float().numpy())
        hn_.append(h[0, 1:-1].float().numpy())
        b1s.append(x[0, 1:-1].numpy())
        b2s.append(x[0, 2:].numpy())
        m2s.append(m[2:])
    return {"h_prev": np.concatenate(hp), "h_next": np.concatenate(hn_),
            "b1": np.concatenate(b1s), "b2": np.concatenate(b2s),
            "m2": np.concatenate(m2s)}


class Head(nn.Module):
    def __init__(self, inp, rank=64):
        super().__init__()
        self.w1 = nn.Linear(inp, rank)
        self.w2 = nn.Linear(rank, VOCAB)

    def forward(self, x):
        return self.w2(F.gelu(self.w1(x), approximate="tanh"))


def train(x, y, epochs=4, seed=0):
    torch.manual_seed(seed)
    m = Head(x.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 4096):
            idx = perm[i:i + 4096]
            loss = F.cross_entropy(m(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


@torch.no_grad()
def score(m, x, y, sel):
    lp = F.log_softmax(m(x), -1)
    ce = F.nll_loss(lp, y, reduction="none")
    acc = (lp.argmax(-1) == y).float()
    s = torch.from_numpy(sel)
    return {"ce": ce.mean().item(), "acc1": acc.mean().item(),
            "ce_target": ce[s].mean().item(), "acc1_target": acc[s].mean().item(),
            "n": len(y), "n_target": int(s.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="/data/agent-work/tmp/decv2_300/train.jsonl")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--recollect", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    _, va_rows = split_rows(args.rows, 0.2, 0)
    cache = os.path.join(RESULTS, "gap_activations.npz")
    if os.path.exists(cache) and not args.recollect:
        z = np.load(cache)
        d = {k: z[k] for k in z.files}
    else:
        model, _ck = load_arm(CKPT)
        model.eval()
        d = collect_pair(model, segments(va_rows))
        np.savez(cache, **d)
    emb = torch.load(os.path.join(RESULTS, "indomain_emb.pt"))
    b1 = torch.from_numpy(d["b1"])
    b2 = torch.from_numpy(d["b2"])
    hp, hn = torch.from_numpy(d["h_prev"]), torch.from_numpy(d["h_next"])
    sel = d["m2"] & (d["b1"] != 256)
    rng = np.random.default_rng(0)
    half = rng.random(len(b2)) < 0.5
    tr_i = torch.from_numpy(np.where(half)[0])
    ev_i = torch.from_numpy(np.where(~half)[0])
    sets = {
        "A_prev_plus_b1": torch.cat([hp, emb[b1]], -1),
        "B_next": hn,
        "C_next_plus_b1": torch.cat([hn, emb[b1]], -1),
    }
    rep = {"n": int(len(b2)), "n_target": int(sel.sum()),
           "n_train": int(half.sum()), "n_eval": int((~half).sum())}
    for name, x in sets.items():
        m = train(x[tr_i], b2[tr_i])
        rep[name] = score(m, x[ev_i], b2[ev_i], sel[ev_i.numpy()])
        print("%-16s CE %.4f acc %.3f | target CE %.4f acc %.3f" %
              (name, rep[name]["ce"], rep[name]["acc1"],
               rep[name]["ce_target"], rep[name]["acc1_target"]), flush=True)
    # B alone is not the upper bound: the second forward also sees b1, so the
    # fair bound is C.  B is kept because it isolates "extra context without
    # b1", which is why it can look worse than A.
    rep["gap_ce_vs_next"] = rep["A_prev_plus_b1"]["ce"] - rep["B_next"]["ce"]
    rep["gap_ce_vs_next_b1"] = (rep["A_prev_plus_b1"]["ce"]
                               - rep["C_next_plus_b1"]["ce"])
    rep["gap_ce_target_vs_next_b1"] = (rep["A_prev_plus_b1"]["ce_target"]
                                      - rep["C_next_plus_b1"]["ce_target"])
    print("gap (A - B)     CE %+.4f | target %+.4f" %
          (rep["gap_ce_vs_next"], rep["A_prev_plus_b1"]["ce_target"]
           - rep["B_next"]["ce_target"]), flush=True)
    print("gap (A - C)     CE %+.4f | target %+.4f" %
          (rep["gap_ce_vs_next_b1"], rep["gap_ce_target_vs_next_b1"]), flush=True)
    with open(os.path.join(RESULTS, "probe_gap.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print("MBP-GAP-DONE", flush=True)


if __name__ == "__main__":
    main()
