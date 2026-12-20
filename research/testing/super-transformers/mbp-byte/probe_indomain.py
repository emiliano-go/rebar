"""MBP-Byte probe on Rebar's own intent-repair distribution.

The shipped arm is a narrow intent decoder: its PPL on arXiv prose is not a
quality number anyone can act on.  This probe generates rows with the same
generator the decoder is trained on (`training/decoder_data.py`: rendered
candidate specs + query -> derivation + canonical target), runs the shipped
3.08M arm over them, and asks how much of byte t+2 its hidden state at t can
recover with a low-rank second-byte head.

Per position t the arm gives
    h_t, b1 = x[t+1], b2 = x[t+2], CE1 = -log p(b1 | h_t),
    CE1_next = -log p(b2 | h_{t+1})        (the second forward's row, free)
and the head gives CE2 = -log q(b2 | h_t, emb[b1]).

Reported on held-out rows, over all positions and over target bytes only:
CE1, CE2, CE1_next, bigram P(b2|b1), top-1/3 accuracy, and per-byte BPB of
(CE1+CE2)/2 against (CE1+CE1_next)/2.

CPU only.  Usage:
    python research/testing/super-transformers/mbp-byte/probe_indomain.py \
        --rows /data/agent-work/tmp/decv2_300/train.jsonl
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
T = 512
LN2 = math.log(2.0)


def split_rows(path, val_frac, seed):
    rows = [json.loads(line) for line in open(path)]
    random.Random(seed).shuffle(rows)
    n = int(len(rows) * (1.0 - val_frac))
    return rows[:n], rows[n:]


def segments(rows):
    """(ids, target_mask) per T-byte window; [256] text [256] target."""
    out = []
    for r in rows:
        text = r["text"].encode("utf-8", "replace")
        tgt = r["target"].encode("utf-8", "replace")
        ids = np.array([256] + list(text) + [256] + list(tgt), dtype=np.int64)
        mask = np.zeros(len(ids), dtype=bool)
        mask[1 + len(text) + 1:] = True
        for i in range(0, len(ids), T):
            seg, m = ids[i:i + T], mask[i:i + T]
            if len(seg) >= 8:
                out.append((seg, m))
    return out


@torch.no_grad()
def collect(model, segs):
    keys = ("h", "b1", "b2", "ce1", "ce1_next", "b1_hat", "m1", "m2")
    acc = {k: [] for k in keys}
    for seg, m in segs:
        x = torch.from_numpy(seg)[None, :]
        logits, _bank, hn = model(x, return_hidden=True)
        lp1 = F.log_softmax(logits[0, :-2].float(), dim=-1)
        lp2 = F.log_softmax(logits[0, 1:-1].float(), dim=-1)
        t1, t2 = x[0, 1:-1], x[0, 2:]
        acc["h"].append(hn[0, :-2].float().numpy())
        acc["b1"].append(t1.numpy())
        acc["b2"].append(t2.numpy())
        acc["ce1"].append(F.nll_loss(lp1, t1, reduction="none").numpy())
        acc["ce1_next"].append(F.nll_loss(lp2, t2, reduction="none").numpy())
        acc["b1_hat"].append(lp1.argmax(-1).numpy())
        acc["m1"].append(m[1:-1])
        acc["m2"].append(m[2:])
    return {k: np.concatenate(v).astype(np.float64 if k.startswith("ce") else np.int64)
            if k.startswith("ce") else np.concatenate(v) for k, v in acc.items()}


class Head(nn.Module):
    def __init__(self, rank, use_b1, d=128):
        super().__init__()
        self.use_b1 = use_b1
        self.w1 = nn.Linear(d * (2 if use_b1 else 1), rank)
        self.w2 = nn.Linear(rank, VOCAB)

    def forward(self, h, emb_b1=None):
        x = torch.cat([h, emb_b1], dim=-1) if self.use_b1 else h
        return self.w2(F.gelu(self.w1(x), approximate="tanh"))


def train_head(head, emb, tr, epochs=4, bs=4096, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    h = torch.from_numpy(tr["h"])
    b1 = torch.from_numpy(tr["b1"])
    b2 = torch.from_numpy(tr["b2"])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    n = len(h)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            e = emb[b1[idx]] if head.use_b1 else None
            loss = F.cross_entropy(head(h[idx], e), b2[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        losses.append(tot / n)
    return losses


@torch.no_grad()
def eval_head(head, emb, d, sel=None):
    h, b1, b2 = (torch.from_numpy(d[k]) for k in ("h", "b1", "b2"))
    if sel is not None:
        s = torch.from_numpy(np.where(sel)[0])
        h, b1, b2 = h[s], b1[s], b2[s]
    lp = F.log_softmax(head(h, emb[b1] if head.use_b1 else None), dim=-1)
    ce = F.nll_loss(lp, b2, reduction="none")
    top = lp.topk(5, dim=-1).indices
    return {"ce": ce.mean().item(), "acc1": (top[:, 0] == b2).float().mean().item(),
            "acc3": (top[:, :3] == b2[:, None]).any(-1).float().mean().item(),
            "n": int(len(b2))}


def bigram_ce(tr, d, sel=None):
    counts = np.ones((VOCAB, VOCAB), dtype=np.float64)
    np.add.at(counts, (tr["b1"], tr["b2"]), 1.0)
    p = counts / counts.sum(1, keepdims=True)
    ll = -np.log(p[d["b1"], d["b2"]])
    return float(ll.mean() if sel is None else ll[sel].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="/data/agent-work/tmp/decv2_300/train.jsonl")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--recollect", action="store_true")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    torch.set_num_threads(args.threads)

    tr_rows, va_rows = split_rows(args.rows, args.val_frac, args.seed)
    cache = os.path.join(RESULTS, "indomain_activations.npz")
    if os.path.exists(cache) and not args.recollect:
        z = np.load(cache)
        tr = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
        va = {k[3:]: z[k] for k in z.files if k.startswith("va_")}
        print("activations from cache", flush=True)
    else:
        model, _ck = load_arm(CKPT)
        model.eval()
        t0 = time.time()
        tr = collect(model, segments(tr_rows))
        print("train collect %d pos in %.1fs" % (len(tr["h"]), time.time() - t0), flush=True)
        t0 = time.time()
        va = collect(model, segments(va_rows))
        print("val collect %d pos in %.1fs" % (len(va["h"]), time.time() - t0), flush=True)
        np.savez(cache, **{"tr_" + k: v for k, v in tr.items()},
                 **{"va_" + k: v for k, v in va.items()})
        emb = model.emb.weight.detach()
        torch.save(emb, os.path.join(RESULTS, "indomain_emb.pt"))
    emb = torch.load(os.path.join(RESULTS, "indomain_emb.pt"))

    rep = {"rows": args.rows, "train_rows": len(tr_rows), "val_rows": len(va_rows),
           "train_pos": int(len(tr["h"])), "val_pos": int(len(va["h"])),
           "target_pos_val": int(va["m2"].sum()), "baseline": {}, "heads": {},
           "bigram": {}}
    sels = {"all": None, "target": va["m2"] & va["m1"]}
    for name, sel in sels.items():
        ce1 = float(va["ce1"].mean() if sel is None else va["ce1"][sel].mean())
        ce1n = float(va["ce1_next"].mean() if sel is None else va["ce1_next"][sel].mean())
        rep["baseline"][name] = {
            "n": int(len(va["ce1"]) if sel is None else sel.sum()),
            "ce1": ce1, "ppl1": math.exp(ce1), "bpb1": ce1 / LN2,
            "ce1_next": ce1n, "ppl2_seq": math.exp((ce1 + ce1n) / 2),
            "bpb2_seq": (ce1 + ce1n) / 2 / LN2,
            "b1_acc": float((va["b1_hat"] == va["b1"]).mean() if sel is None
                            else (va["b1_hat"] == va["b1"])[sel].mean()),
        }
        rep["bigram"][name] = bigram_ce(tr, va, sel)

    for rank in args.ranks:
        for use_b1 in (True, False):
            key = "r%d%s" % (rank, "_b1" if use_b1 else "_h")
            head = Head(rank, use_b1)
            t0 = time.time()
            losses = train_head(head, emb, tr)
            info = {"rank": rank, "use_b1": use_b1, "train_loss": losses,
                    "train_s": round(time.time() - t0, 1),
                    "params": sum(p.numel() for p in head.parameters())}
            for name, sel in sels.items():
                info[name] = eval_head(head, emb, va, sel)
                ce1 = rep["baseline"][name]["ce1"]
                ce2 = info[name]["ce"]
                info[name]["mbp_ppl2"] = math.exp((ce1 + ce2) / 2)
                info[name]["mbp_bpb2"] = (ce1 + ce2) / 2 / LN2
                info[name]["gain_bpb_vs_seq"] = (
                    rep["baseline"][name]["bpb2_seq"] - info[name]["mbp_bpb2"])
            rep["heads"][key] = info
            print("%-7s params %5d  all CE2 %.4f acc1 %.3f | target CE2 %.4f acc1 %.3f | %.1fs"
                  % (key, info["params"], info["all"]["ce"], info["all"]["acc1"],
                     info["target"]["ce"], info["target"]["acc1"], info["train_s"]),
                  flush=True)

    with open(os.path.join(RESULTS, "probe_indomain.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print("MBP-INDOMAIN-DONE", flush=True)


if __name__ == "__main__":
    main()
