#!/usr/bin/env python3
"""Train a small T5 next-subquestion planner on open/synthetic data.

Input: original question + resolved answers so far.
Target: the next focused search subquestion.
No BFCL rows are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_MODEL = "google-t5/t5-small"


def load(path: str) -> List[Dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split(rows: List[Dict], val_fraction: float):
    groups: Dict[str, List[Dict]] = {}
    for r in rows:
        groups.setdefault(str(r.get("chain_id") or ""), []).append(r)
    train, val = [], []
    for key, grp in groups.items():
        h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)
        (val if (h % 1000) < int(val_fraction * 1000) else train).extend(grp)
    if not val and train:
        val = train[-1:]
        train = train[:-1]
    return train, val


def norm(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_plan/planner_train.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="models/web_planner/t5_small_planner.pt")
    ap.add_argument("--metrics",
                    default="bench/web_rerun/planner_t5_metrics.json")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-input", type=int, default=256)
    ap.add_argument("--max-target", type=int, default=96)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--val-data", default="",
                    help="External validation JSONL; disables the internal "
                         "random split (chain-level separation).")
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()
    random.seed(19)
    torch.manual_seed(19)
    if args.val_data:
        train = load(args.data)
        val = load(args.val_data)
    else:
        rows = load(args.data)
        train, val = split(rows, args.val_fraction)
    print("examples train=%d val=%d" % (len(train), len(val)), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    steps = max(1, math.ceil(len(train) / args.batch_size)) * args.epochs
    if args.max_steps:
        steps = min(steps, args.max_steps)
    from transformers import get_linear_schedule_with_warmup
    sched = get_linear_schedule_with_warmup(
        opt, int(0.1 * steps), steps)
    rng = random.Random(19)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        total = 0.0
        n = 0
        for i in range(0, len(train), args.batch_size):
            batch = train[i:i + args.batch_size]
            enc = tok([r["input"] for r in batch],
                      padding=True, truncation=True,
                      max_length=args.max_input, return_tensors="pt")
            labels = tok([r["target"] for r in batch],
                         padding=True, truncation=True,
                         max_length=args.max_target,
                         return_tensors="pt").input_ids
            labels[labels == tok.pad_token_id] = -100
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            opt.zero_grad()
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.item())
            n += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        print("epoch %d loss %.4f" % (epoch, total / max(1, n)),
              flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    # Validation exact match on the generated next subquestion.
    model.eval()
    correct = 0
    total_val = 0
    samples = []
    with torch.no_grad():
        for i in range(0, len(val), args.batch_size):
            batch = val[i:i + args.batch_size]
            enc = tok([r["input"] for r in batch],
                      padding=True, truncation=True,
                      max_length=args.max_input, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            gen = model.generate(
                **enc, max_new_tokens=args.max_target,
                num_beams=1, do_sample=False)
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for r, text in zip(batch, texts):
                total_val += 1
                if norm(text) == norm(r["target"]):
                    correct += 1
                if len(samples) < 10:
                    samples.append({
                        "input": r["input"],
                        "target": r["target"],
                        "prediction": text,
                    })
    acc = correct / max(1, total_val)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "base_model": args.model,
        "max_input": args.max_input,
        "max_target": args.max_target,
    }, out)
    metrics = {
        "n_train": len(train),
        "n_val": len(val),
        "val_exact_match": acc,
        "val_examples": samples,
        "epochs": args.epochs,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2))
    print("WROTE %s val_exact=%.4f" % (out, acc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
