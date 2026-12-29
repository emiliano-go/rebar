#!/usr/bin/env python3
"""Train the cross-encoder that ranks open-web passages for a hop.

    python -m training.train_web_passage_reranker [--out SCRATCH]

Training data comes only from open HotpotQA teacher chains; it never sees BFCL rows. Trained by
train-rs, scored on held-out questions through the serving path. Without --out it replaces the
served model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from model.rust_encoder import MODELS, Ranker
from organ.web_passage_reranker import MAX_LENGTH, MODEL_NAME
from training import rust_fit

BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def split_groups(rows: list[dict], val_fraction: float = 0.2):
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r.get("row_id") or r.get("id") or ""), []).append(r)
    keys = sorted(groups)
    val_keys = [k for k in keys
                if int(hashlib.sha1(k.encode()).hexdigest()[:8], 16) % 1000 < int(val_fraction * 1000)]
    val_keys = val_keys or keys[-1:]
    train = [r for k in keys if k not in set(val_keys) for r in groups[k]]
    return train, [r for k in val_keys for r in groups[k]], val_keys


def auc_score(labels, scores):
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return 0.5
    rank_sum = sum(i for i, (_, label) in enumerate(sorted(zip(scores, labels)), 1) if label)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def evaluate(ranker: Ranker, rows: list[dict]) -> tuple[float, float]:
    """(accuracy at 0, AUC) of the served logits."""
    queries: dict[str, list[dict]] = {}
    for r in rows:
        queries.setdefault(r["query"], []).append(r)
    labels, scores = [], []
    for query, group in queries.items():
        scores += [float(x) for x in ranker(query, [r["passage"] for r in group])]
        labels += [int(r["is_positive"]) for r in group]
    acc = sum((s >= 0) == bool(y) for s, y in zip(scores, labels)) / max(1, len(labels))
    return acc, auc_score(labels, scores)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("bench/web_rerun/reranker_train_open.jsonl"))
    ap.add_argument("--out", type=Path, help="scratch directory (default: replace the served model)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.data.read_text().splitlines() if x.strip()]
    train, val, val_keys = split_groups(rows)
    positives = sum(int(r["is_positive"]) for r in train)
    print(f"== data train={len(train)} val={len(val)} questions={len(val_keys)} positive={positives}", flush=True)
    steps = math.ceil(len(train) / args.batch_size) * args.epochs
    steps = min(steps, args.max_steps) if args.max_steps else steps
    positive = max(1, len(train) - positives) / max(1, positives)
    tokens = rust_fit.Tokens(MAX_LENGTH, repo=BASE)

    def batches():
        rng, done = random.Random(17), 0
        while done < steps:
            rng.shuffle(train)
            for i in range(0, len(train), args.batch_size):
                chunk = train[i:i + args.batch_size]
                yield [{"kind": "binary", "head": "classifier", "first": True, "positive": positive,
                        "gold": [float(r["is_positive"]) for r in chunk],
                        "rows": [tokens.row(r["query"], r["passage"]) for r in chunk]}]
                done += 1
                if done == steps:
                    return

    state = rust_fit.base_weights(BASE)
    for part in ("weight", "bias"):  # the released head is not part of the encoder
        state["classifier." + part] = state.pop("encoder.classifier." + part)
    state = rust_fit.fit(state, batches(), encoder_lr=args.lr, head_lr=args.lr, steps=steps, clip=1.0)
    for part in ("weight", "bias"):  # serving reads the pooler with the head
        state["pooler." + part] = state.pop("encoder.pooler.dense." + part)
    folder = rust_fit.publish(state, MODELS / MODEL_NAME, args.out)
    ranker = Ranker(folder, max_length=MAX_LENGTH)
    ranker.tokenizer.enable_truncation(MAX_LENGTH, strategy="longest_first")
    acc, auc = evaluate(ranker, val)
    print(f"== result val_acc={acc:.4f} val_auc={auc:.4f} steps={steps}", flush=True)
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
