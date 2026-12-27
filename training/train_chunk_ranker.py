#!/usr/bin/env python3
"""Train the decision-1 chunk ranker (query, child) -> 1 logit.

Mirrors train_web_passage_reranker.py (same ms-marco MiniLM cross-encoder
base, BCEWithLogits on one logit) but consumes the chunk-level pairs from
bench/build_chunk_ranker_data.py and supports an external chain-level
validation file.  Gate for promotion is end-to-end dev ranking metrics,
never this validation AUC (the passage-level reranker had AUC 0.841 and
still failed to transfer).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from typing import Any, Dict, List

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def auc_score(labels, scores) -> float:
    pairs = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return 0.5
    rank_sum = 0.0
    for i, (_, label) in enumerate(pairs, 1):
        if label:
            rank_sum += i
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def evaluate(model, tok, rows, device, batch_size, max_length):
    model.eval()
    labels_all, probs_all = [], []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            enc = tok([r["query"] for r in batch],
                      [r["passage"] for r in batch],
                      padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.squeeze(-1)
            probs_all.extend(torch.sigmoid(logits).cpu().tolist())
            labels_all.extend([int(r["is_positive"]) for r in batch])
    acc = sum((p >= 0.5) == bool(y)
              for p, y in zip(probs_all, labels_all)) / max(1, len(labels_all))
    return acc, auc_score(labels_all, probs_all)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_plan/chunk_ranker_train.jsonl")
    ap.add_argument("--val-data",
                    default="data/open_plan/chunk_ranker_train_val.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="models/web_chunk_ranker/ranker.pt")
    ap.add_argument("--metrics",
                    default="bench/web_rerun/chunk_ranker_metrics.json")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()
    random.seed(43)
    torch.manual_seed(43)
    train = load(args.data)
    val = load(args.val_data)
    if not train:
        raise SystemExit("empty training data")
    print("pairs train=%d val=%d pos_train=%d" % (
        len(train), len(val),
        sum(int(r["is_positive"]) for r in train)), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1).to(device)
    pos = sum(int(r["is_positive"]) for r in train)
    neg = max(1, len(train) - pos)
    pos_weight = torch.tensor([neg / max(1, pos)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = get_linear_schedule_with_warmup(
        opt, int(0.1 * total_steps), total_steps)
    rng = random.Random(43)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        total_loss = 0.0
        n = 0
        for i in range(0, len(train), args.batch_size):
            batch = train[i:i + args.batch_size]
            enc = tok([r["query"] for r in batch],
                      [r["passage"] for r in batch],
                      padding=True, truncation=True,
                      max_length=args.max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = torch.tensor(
                [float(r["is_positive"]) for r in batch], device=device)
            opt.zero_grad()
            logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            n += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        val_acc, val_auc = evaluate(
            model, tok, val, device, args.batch_size, args.max_length)
        print("epoch %d loss %.4f val_acc %.4f val_auc %.4f" % (
            epoch, total_loss / max(1, n), val_acc, val_auc), flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    val_acc, val_auc = evaluate(
        model, tok, val, device, args.batch_size, args.max_length)
    out = args.out
    os_dir = "/".join(out.split("/")[:-1])
    if os_dir:
        import os
        os.makedirs(os_dir, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "base_model": args.model,
        "max_length": args.max_length,
        "val_acc": val_acc,
        "val_auc": val_auc,
    }, out)
    metrics = {
        "n_train": len(train),
        "n_val": len(val),
        "val_acc": val_acc,
        "val_auc": val_auc,
        "epochs": args.epochs,
    }
    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print("WROTE %s val_acc=%.4f val_auc=%.4f" % (out, val_acc, val_auc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
