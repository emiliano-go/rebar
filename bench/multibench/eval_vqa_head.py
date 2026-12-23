#!/usr/bin/env python3
"""Evaluate a saved cross-attention VQA head on VQAv2 val or held-out GQA.

GQA is never used for training here: the head is trained on VQAv2 and this
script measures how much of it transfers, next to the fraction of GQA answers
that even exist in the VQAv2 answer vocabulary (the ceiling for exact match).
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

from organ.visual_vqa_head import load_head  # noqa: E402

FEAT = "/data/agent-work/tmp/vqa_features"


def norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="/data/agent-work/tmp/vqa_head_bal.pt")
    ap.add_argument("--split", choices=("val", "gqa"), default="val")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    meta = json.load(open(args.head + ".json"))
    vocab = meta["vocab"]
    head = load_head(args.head, meta["dim"], len(vocab),
                     meta.get("hidden", 256), meta.get("heads", 4))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = head.to(device)
    d = np.load(os.path.join(FEAT, "gqa_val.npz" if args.split == "gqa" else "val.npz"))
    gold = json.load(open(os.path.join(
        FEAT, "gqa_gold.json" if args.split == "gqa" else "val_gold.json")))["answers"]
    q = torch.tensor(d["question"]).float().to(device)
    qm = torch.tensor(d["question_mask"]).bool().to(device)
    img = torch.tensor(d["image"]).float().to(device)
    im = torch.ones(img.shape[:2], dtype=torch.bool, device=device)
    with torch.no_grad():
        preds = [vocab[i] for i in head(q, qm, img, im).argmax(1).cpu().tolist()]

    if args.split == "gqa":
        accuracy = float(np.mean([norm(p) == norm(g) for p, g in zip(preds, gold)]))
        grouped = [g for g in gold]
        coverage = float(np.mean([norm(g) in {norm(a) for a in vocab} for g in grouped]))
    else:
        scores = [min(1.0, sum(1 for g in gs if norm(g) == norm(p)) / 3.0)
                  for p, gs in zip(preds, gold)]
        accuracy = float(np.mean(scores))
        coverage = float(np.mean([norm(gs[0]) in {norm(a) for a in vocab}
                                  for gs in gold if gs]))
    out = {
        "split": args.split,
        "n": len(gold),
        "accuracy": round(accuracy, 4),
        "vocab_coverage": round(coverage, 4),
        "answers": len(vocab),
        "device": device,
        "examples": [{"pred": p, "gold": g[:3] if isinstance(g, list) else g}
                     for p, g in list(zip(preds, gold))[:10]],
    }
    path = args.out or f"/data/agent-work/tmp/vqa_head_eval_{args.split}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
