"""MBP-Byte trained feasibility: can the shipped arm learn to commit 2 bytes?

The frozen-arm probe measures what h_t already carries.  This trains for a
short run with the MTP objective

    loss = CE1(model head at t) + lambda * CE2(second-byte head at t)

and checks both sides: CE2 on held-out rows must fall, and CE1 must stay at
parity (the first-byte path is the arm's actual job, so a byte-2 gain bought
with byte-1 loss is not a gain).

CPU only, small run.  Usage:
    python research/testing/super-transformers/mbp-byte/train_mtp.py \
        --rows /data/agent-work/tmp/decv2_300/train.jsonl --steps 120
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = "/home/eclipse/Documents/GitHub/rebar"
MODEL_DIR = os.path.join(ROOT, "model")
CKPT = os.path.join(ROOT, "models", "rebar-intent-v3d.pt")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, MODEL_DIR)
from loader import load_arm  # noqa: E402

VOCAB = 260
LN2 = math.log(2.0)


class Head(nn.Module):
    def __init__(self, rank, d=128):
        super().__init__()
        self.w1 = nn.Linear(2 * d, rank)
        self.w2 = nn.Linear(rank, VOCAB)

    def forward(self, h, emb_b1):
        return self.w2(F.gelu(self.w1(torch.cat([h, emb_b1], -1)),
                             approximate="tanh"))


def load_rows(path):
    return [json.loads(line) for line in open(path)]


def encode(row):
    text = row["text"].encode("utf-8", "replace")
    tgt = row["target"].encode("utf-8", "replace")
    return np.array([256] + list(text) + [256] + list(tgt), dtype=np.int64)


def batch(rows, T, rng):
    xs = []
    for r in rows:
        ids = encode(r)
        if len(ids) <= T + 2:
            x = np.tile(ids, (T + 2) // len(ids) + 1)[:T + 2]
        else:
            o = rng.randrange(0, len(ids) - T - 2)
            x = ids[o:o + T + 2]
        xs.append(x)
    return torch.from_numpy(np.stack(xs))


@torch.no_grad()
def evaluate(model, head, rows, T, limit=40):
    model.eval()
    ce1 = ce2 = 0.0
    n1 = n2 = 0
    for i in range(0, min(len(rows), limit), 5):
        x = batch(rows[i:i + 5], T, random.Random(0))
        logits, _, hn = model(x, return_hidden=True)
        ce1 += float(F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB),
                                    x[:, 1:].reshape(-1), reduction="sum"))
        n1 += x[:, 1:].numel()
        b1e = model.emb.weight[x[:, 1:-1]]
        lp = F.log_softmax(head(hn[:, :-2], b1e), -1)
        ce2 += float(F.nll_loss(lp.reshape(-1, VOCAB), x[:, 2:].reshape(-1),
                               reduction="sum"))
        n2 += x[:, 2:].numel()
    model.train()
    return {"ce1": ce1 / n1, "ce2": ce2 / n2,
            "ppl1": math.exp(ce1 / n1), "bpb1": ce1 / n1 / LN2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="/data/agent-work/tmp/decv2_300/train.jsonl")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--T", type=int, default=192)
    ap.add_argument("--lr-model", type=float, default=3e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    rows = load_rows(args.rows)
    random.Random(0).shuffle(rows)
    cut = int(len(rows) * 0.8)
    tr, va = rows[:cut], rows[cut:]

    model, _ck = load_arm(CKPT)
    model.train()
    head = Head(args.rank)
    before = evaluate(model, head, va, args.T)

    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": args.lr_model},
        {"params": head.parameters(), "lr": args.lr_head},
    ], weight_decay=1e-4)
    t0 = time.time()
    curve = []
    for step in range(1, args.steps + 1):
        x = batch([rng.choice(tr) for _ in range(args.batch)], args.T, rng)
        logits, _, hn = model(x, return_hidden=True)
        loss1 = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        b1e = model.emb.weight[x[:, 1:-1]]
        loss2 = F.cross_entropy(head(hn[:, :-2], b1e).reshape(-1, VOCAB),
                               x[:, 2:].reshape(-1))
        loss = loss1 + args.lam * loss2
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if step % 10 == 0 or step == 1:
            curve.append({"step": step, "ce1": float(loss1), "ce2": float(loss2)})
            print("step %3d  CE1 %.4f  CE2 %.4f  (%.0fs)" %
                  (step, float(loss1), float(loss2), time.time() - t0), flush=True)

    after = evaluate(model, head, va, args.T)
    rep = {"args": vars(args), "before": before, "after": after,
           "delta_ce1": after["ce1"] - before["ce1"],
           "delta_ce2": after["ce2"] - before["ce2"], "curve": curve,
           "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(RESULTS, "train_mtp.json"), "w") as f:
        json.dump(rep, f, indent=1)
    torch.save(head.state_dict(), os.path.join(RESULTS, "train_mtp_head.pt"))
    print("MBP-TRAIN-DONE", flush=True)


if __name__ == "__main__":
    main()
