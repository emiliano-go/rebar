#!/usr/bin/env python3
"""Train and evaluate the small cross-attention VQA head.

Frozen encoder states come from ``prepare_vqa_features.py``; only the head is
trained. The reported VQA accuracy is the official average over the ten
annotators (min(matches/3, 1)), with the majority-answer baseline beside it so
the head's gain is not confused with the dataset's answer prior.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, "/data/agent-work/wt-vision-bench")

from organ.visual_vqa_head import build_vqa_head, save_head  # noqa: E402

FEAT = "/data/agent-work/tmp/vqa_features"


def norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def vqa_accuracy(pred, gold_lists):
    scores = []
    for p, golds in zip(pred, gold_lists):
        pn = norm(p)
        matches = sum(1 for g in golds if norm(g) == pn)
        scores.append(min(1.0, matches / 3.0))
    return float(np.mean(scores)) if scores else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--out", default="/data/agent-work/tmp/vqa_head.pt")
    ap.add_argument("--metrics", default="/data/agent-work/tmp/vqa_head_metrics.json")
    ap.add_argument("--class-balanced", action="store_true",
                    help="weight the loss by inverse answer frequency")
    args = ap.parse_args()

    tr = np.load(os.path.join(FEAT, "train.npz"))
    va = np.load(os.path.join(FEAT, "val.npz"))
    vocab = json.load(open(os.path.join(FEAT, "vocab.json")))["vocab"]
    val_gold = json.load(open(os.path.join(FEAT, "val_gold.json")))["answers"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    xq = torch.tensor(tr["question"]).float().to(device)
    mq = torch.tensor(tr["question_mask"]).bool().to(device)
    xi = torch.tensor(tr["image"]).float().to(device)
    mi = torch.ones(xi.shape[:2], dtype=torch.bool, device=device)
    y = torch.tensor(tr["answer"]).long().to(device)
    keep = y >= 0
    xq, mq, xi, mi, y = xq[keep], mq[keep], xi[keep], mi[keep], y[keep]

    vq = torch.tensor(va["question"]).float().to(device)
    vmq = torch.tensor(va["question_mask"]).bool().to(device)
    vi = torch.tensor(va["image"]).float().to(device)
    vmi = torch.ones(vi.shape[:2], dtype=torch.bool, device=device)

    dim = xi.shape[-1]
    head = build_vqa_head(dim, len(vocab), hidden=args.hidden, heads=args.heads).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    if args.class_balanced:
        counts = torch.bincount(y, minlength=len(vocab)).float()
        weights = (counts.sum() / (counts + 1.0)).clamp(max=20.0).to(device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    n = y.shape[0]
    for epoch in range(args.epochs):
        head.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, args.batch):
            idx = perm[start:start + args.batch]
            opt.zero_grad()
            loss = loss_fn(head(xq[idx], mq[idx], xi[idx], mi[idx]), y[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1} loss {total / n:.4f}", flush=True)

    head.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, vq.shape[0], 128):
            out = head(vq[start:start + 128], vmq[start:start + 128],
                       vi[start:start + 128], vmi[start:start + 128])
            preds.extend(out.argmax(dim=1).cpu().tolist())
    pred_answers = [vocab[i] for i in preds]
    majority = max(set(vocab), key=lambda a: sum(1 for g in val_gold if g and norm(g[0]) == norm(a)))
    metrics = {
        "device": device,
        "train_n": int(n),
        "val_n": len(val_gold),
        "answers": len(vocab),
        "head_params": int(sum(p.numel() for p in head.parameters())),
        "vqa_accuracy": round(vqa_accuracy(pred_answers, val_gold), 4),
        "majority_baseline": round(vqa_accuracy([majority] * len(val_gold), val_gold), 4),
        "majority_answer": majority,
        "top1_vs_first_gold": round(float(np.mean(
            [norm(p) == norm(g[0]) for p, g in zip(pred_answers, val_gold)])), 4),
        "examples": [{"pred": p, "gold": g[:3]}
                     for p, g in list(zip(pred_answers, val_gold))[:10]],
    }
    save_head(head, args.out, meta={"vocab": vocab, "dim": dim,
                                    "hidden": args.hidden, "heads": args.heads})
    json.dump(metrics, open(args.metrics, "w"), indent=1)
    print(json.dumps(metrics, indent=1))
    print("wrote", args.out, args.metrics)


if __name__ == "__main__":
    main()
