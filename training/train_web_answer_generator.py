#!/usr/bin/env python3
"""Fine-tune T5-small to write verbose grounded answers (LM half).

Input (source):  "question: <q> || answer: <short answer> || evidence: [S1] ... [S2] ..."
Target:          verbose grounded answer with citation markers and a quoted
                 evidence sentence.
Open MuSiQue data only; no BFCL text.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip(" .\"'")


def project_short(text: str) -> str:
    """Short answer projected from a verbose grounded answer."""
    t = str(text or "").strip()
    m = re.search(
        r"(?i)(?:the answer is|answer:)\s*(.+?)(?:\s*\[S\d+\]|[.;](?:\s|$)|$)", t)
    if m:
        return m.group(1).strip(" .\"'")
    lead = re.sub(
        r"(?i)^(?:based on the evidence|according to the source|"
        r"the source confirms this|the evidence shows that)\s*[:,]?\s*",
        "", t)
    m = re.match(r"(.*?)\s*\[S\d+\]", lead)
    if m:
        return m.group(1).strip(" .\"'")
    return lead.split(".")[0].strip(" .\"'")

def load(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def faithfulness(text: str, source: str) -> float:
    """Share of generated content words that appear in the source."""
    words = [w for w in re.findall(r"[a-z0-9]+", str(text or "").lower())
             if len(w) > 2]
    src = str(source or "").lower()
    if not words:
        return 0.0
    return sum(1 for w in words if w in src) / len(words)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_plan/answer_gen_train.jsonl")
    ap.add_argument("--val-data", default="data/open_plan/answer_gen_val.jsonl")
    ap.add_argument("--model", default="google-t5/t5-small")
    ap.add_argument("--out",
                    default="models/web_answer_generator/t5_small_generator.pt")
    ap.add_argument("--metrics",
                    default="bench/web_rerun/answer_generator_metrics.json")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-input", type=int, default=512)
    ap.add_argument("--max-target", type=int, default=128)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=47)
    ap.add_argument("--style-control", action="store_true",
                    help="checkpoint expects the source style: token prefix")
    args = ap.parse_args()

    import torch
    from transformers import (
        AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = load(args.data)
    if args.max_train:
        train_rows = train_rows[:args.max_train]
    val_rows = load(args.val_data)[:args.max_val]
    print("rows train=%d val=%d device=%s" % (
        len(train_rows), len(val_rows), device), flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, local_files_only=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    steps = -(-len(train_rows) // args.batch_size) * args.epochs
    sched = get_linear_schedule_with_warmup(
        opt, int(0.1 * steps), steps)

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_rows)
        t0 = time.time()
        total = 0.0
        n = 0
        for i in range(0, len(train_rows), args.batch_size):
            batch = train_rows[i:i + args.batch_size]
            enc = tok([r["source"] for r in batch], padding=True,
                      truncation=True, max_length=args.max_input,
                      return_tensors="pt")
            labels = tok([r["target"] for r in batch], padding=True,
                         truncation=True, max_length=args.max_target,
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
            if n % 300 == 0:
                print("epoch %d batch %d/%d loss %.4f dt=%.0fs" % (
                    epoch, n, -(-len(train_rows) // args.batch_size),
                    total / max(1, n), time.time() - t0), flush=True)
        print("epoch %d loss %.4f dt=%.0fs" % (
            epoch, total / max(1, n), time.time() - t0), flush=True)

    model.eval()
    agree = exact = 0
    faith_sum = 0.0
    samples = []
    with torch.no_grad():
        for i in range(0, len(val_rows), args.batch_size):
            batch = val_rows[i:i + args.batch_size]
            enc = tok([r["source"] for r in batch], padding=True,
                      truncation=True, max_length=args.max_input,
                      return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            gen = model.generate(**enc, max_new_tokens=args.max_target,
                                 num_beams=1, do_sample=False)
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for r, text in zip(batch, texts):
                if norm(project_short(text)) == norm(r["answer"]):
                    agree += 1
                if norm(text) == norm(r["target"]):
                    exact += 1
                faith_sum += faithfulness(text, r["source"])
                if len(samples) < 12:
                    samples.append({"answer": r["answer"],
                                    "target": r["target"],
                                    "generated": text})
    metrics = {
        "n_train": len(train_rows), "n_val": len(val_rows),
        "val_answer_agreement": 100.0 * agree / max(1, len(val_rows)),
        "val_exact_target": 100.0 * exact / max(1, len(val_rows)),
        "val_faithfulness": 100.0 * faith_sum / max(1, len(val_rows)),
        "epochs": args.epochs, "samples": samples,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "base_model": args.model,
        "max_input": args.max_input,
        "max_target": args.max_target,
        "style_control": bool(args.style_control),
    }, out)
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2))
    print("WROTE %s agree=%.1f exact=%.1f faith=%.1f" % (
        out, metrics["val_answer_agreement"], metrics["val_exact_target"],
        metrics["val_faithfulness"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
