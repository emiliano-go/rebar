#!/usr/bin/env python3
"""Train a small T5 reader on open HotpotQA question+paragraph -> answer."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_MODEL = "google-t5/t5-small"


def load(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _supporting_titles(row: Dict[str, Any]) -> List[str]:
    facts = row.get("supporting_facts") or {}
    titles = facts.get("title") if isinstance(facts, dict) else []
    if isinstance(titles, str):
        return [titles]
    return [str(t) for t in (titles or [])]


def build_input(row: Dict[str, Any], max_chars: int = 1800) -> str:
    context = row.get("context") or {}
    titles = list(context.get("title") or [])
    sentences = list(context.get("sentences") or [])
    support = set(_supporting_titles(row))
    evidence = []
    other = []
    for title, sents in zip(titles, sentences):
        title = str(title)
        for sent in sents or []:
            text = " ".join(str(sent).split())
            if not text:
                continue
            item = "[%s] %s" % (title, text)
            if title in support:
                evidence.append(item)
            else:
                other.append(item)
    random.shuffle(evidence)
    random.shuffle(other)
    # Supporting sentences first, then noise, shuffled again so the reader
    # cannot rely on position.  This mirrors ranked web passages.
    selected = evidence[:12] + other[:8]
    random.shuffle(selected)
    parts = selected[:16]
    context_text = " ".join(parts)[:max_chars]
    return "question: %s || context: %s" % (
        row.get("question") or "", context_text)


def norm(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_hotpotqa/reader_train.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="models/web_reader/t5_small_reader.pt")
    ap.add_argument("--metrics", default="bench/web_rerun/reader_t5_metrics.json")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-input", type=int, default=512)
    ap.add_argument("--max-target", type=int, default=32)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()
    random.seed(23)
    torch.manual_seed(23)
    rows = load(args.data)
    rows = [r for r in rows if r.get("question") and r.get("answer")
            and r.get("context")]
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_fraction))
    val = rows[:n_val]
    train = rows[n_val:]
    # Keep validation examples small for generation speed.
    val = val[:300]
    print("rows train=%d val=%d" % (len(train), len(val)), flush=True)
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
    rng = random.Random(23)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        total = 0.0
        n = 0
        for i in range(0, len(train), args.batch_size):
            batch = train[i:i + args.batch_size]
            enc = tok([build_input(r) for r in batch],
                      padding=True, truncation=True,
                      max_length=args.max_input, return_tensors="pt")
            labels = tok([str(r["answer"]) for r in batch],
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
    model.eval()
    correct = 0
    samples = []
    with torch.no_grad():
        for i in range(0, len(val), args.batch_size):
            batch = val[i:i + args.batch_size]
            enc = tok([build_input(r) for r in batch],
                      padding=True, truncation=True,
                      max_length=args.max_input, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            gen = model.generate(
                **enc, max_new_tokens=args.max_target,
                num_beams=1, do_sample=False)
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for r, text in zip(batch, texts):
                if norm(text) == norm(r["answer"]):
                    correct += 1
                if len(samples) < 10:
                    samples.append({
                        "question": r["question"],
                        "answer": r["answer"],
                        "prediction": text,
                    })
    acc = correct / max(1, len(val))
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
