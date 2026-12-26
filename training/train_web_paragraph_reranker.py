#!/usr/bin/env python3
"""Train a cross-encoder paragraph reranker on open HotpotQA distractor data.

Input pairs come from bench/build_paragraph_reranker_data.py (open HotpotQA
only, never BFCL).  Groups (one question -> 10 paragraphs) are split by
row_id so a validation question never appears in training.  Reports pair
AUC/accuracy and per-question Hits@1 / MRR; saves the best validation
checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_pairs(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split_groups(rows: List[dict], val_fraction: float = 0.15):
    groups: Dict[str, List[dict]] = {}
    for r in rows:
        groups.setdefault(str(r.get("row_id") or r.get("id") or ""), []).append(r)
    keys = sorted(groups)
    val_keys = []
    for key in keys:
        h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)
        if (h % 1000) < int(val_fraction * 1000):
            val_keys.append(key)
    if not val_keys and keys:
        val_keys = [keys[-1]]
    val_set = set(val_keys)
    train = [r for k in keys if k not in val_set for r in groups[k]]
    val = [r for k in keys if k in val_set for r in groups[k]]
    return train, val, val_keys


def auc_score(labels, scores):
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
    # Per-question ranking metrics.
    groups: Dict[str, List[Tuple[float, int]]] = {}
    for r, p, y in zip(rows, probs_all, labels_all):
        groups.setdefault(str(r.get("row_id") or r.get("id") or ""),
                          []).append((p, y))
    hit1 = mrr = 0.0
    n = 0
    for key, items in groups.items():
        if not any(y for _, y in items):
            continue
        ranked = sorted(items, key=lambda t: -t[0])
        n += 1
        if ranked and ranked[0][1]:
            hit1 += 1.0
        for rank, (_, y) in enumerate(ranked, 1):
            if y:
                mrr += 1.0 / rank
                break
    return {
        "val_acc": acc,
        "val_auc": auc_score(labels_all, probs_all),
        "val_hits1": hit1 / max(1, n),
        "val_mrr": mrr / max(1, n),
        "n_val_groups": n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        default="bench/web_rerun/paragraph_reranker_train.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument(
        "--out", default="models/web_paragraph_reranker/reranker.pt")
    ap.add_argument(
        "--metrics",
        default="bench/web_rerun/paragraph_reranker_metrics.json")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=320)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_pairs(args.data)
    if not rows:
        raise SystemExit("empty training data")
    train, val, val_keys = split_groups(rows, args.val_fraction)
    print("pairs train=%d val=%d val_rows=%d pos_train=%d"
          % (len(train), len(val), len(val_keys),
             sum(int(r["is_positive"]) for r in train)), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1).to(device)
    pos = sum(int(r["is_positive"]) for r in train)
    neg = max(1, len(train) - pos)
    pos_weight = torch.tensor([neg / max(1, pos)], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = get_linear_schedule_with_warmup(
        opt, int(0.1 * total_steps), total_steps)
    rng = random.Random(args.seed)
    step = 0
    best = {"val_auc": -1.0}
    best_state = None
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
        metrics = evaluate(
            model, tok, val, device, args.batch_size, args.max_length)
        print("epoch %d loss %.4f val_acc %.4f val_auc %.4f "
              "val_hits1 %.4f val_mrr %.4f"
              % (epoch, total_loss / max(1, n), metrics["val_acc"],
                 metrics["val_auc"], metrics["val_hits1"],
                 metrics["val_mrr"]), flush=True)
        if metrics["val_auc"] > best["val_auc"]:
            best = dict(metrics, epoch=epoch)
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        if args.max_steps and step >= args.max_steps:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    final = evaluate(model, tok, val, device, args.batch_size, args.max_length)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "base_model": args.model,
        "max_length": args.max_length,
    }, out_path)
    metrics = {
        "n_pairs": len(rows),
        "n_train": len(train),
        "n_val": len(val),
        "val_keys": val_keys,
        "best_epoch": best.get("epoch"),
        "best_val_auc": best.get("val_auc"),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
        **final,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2))
    print("WROTE %s val_auc=%.4f val_acc=%.4f hits1=%.4f mrr=%.4f"
          % (out_path, final["val_auc"], final["val_acc"],
             final["val_hits1"], final["val_mrr"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
