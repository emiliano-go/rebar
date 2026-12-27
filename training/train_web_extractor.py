#!/usr/bin/env python3
"""Fine-tune a small SQuAD2 extractor on open MuSiQue hop spans.

Input: JSONL rows {"question", "context", "answers": [{"text","start","end"}]}
(empty answers = no-answer / NONE example).  Output: a save_pretrained model
directory loadable by organ.web_ircot.ExtractiveQAReader
(REBAR_WEB_QA_MODEL=<dir>).  No BFCL text is read.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def load_rows(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def encode_example(tok, row, max_len):
    question = str(row.get("question") or "")
    context = str(row.get("context") or "")
    answers = row.get("answers") or []
    enc = tok(question, context, truncation="only_second",
              max_length=max_len, padding=False,
              return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    seq = enc.sequence_ids(0)
    start_pos = end_pos = 0
    if answers:
        ans = answers[0] or {}
        start_char = int(ans.get("start", -1))
        end_char = int(ans.get("end", -1))
        found_start = found_end = None
        if start_char >= 0 and end_char > start_char:
            for i, (s, e) in enumerate(offsets):
                if seq[i] != 1 or s == e:
                    continue
                if found_start is None and s <= start_char < e:
                    found_start = i
                if s < end_char <= e:
                    found_end = i
            if found_start is not None and found_end is not None \
                    and found_end >= found_start:
                start_pos, end_pos = found_start, found_end
    return enc, start_pos, end_pos


def evaluate(model, tok, rows, max_len, device, torch):
    model.eval()
    em = em_total = 0
    none_ok = none_total = 0
    for row in rows:
        enc = tok(str(row.get("question") or ""),
                  str(row.get("context") or ""),
                  truncation="only_second", max_length=max_len,
                  return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        start = out.start_logits[0].cpu()
        end = out.end_logits[0].cpu()
        null = float(start[0] + end[0])
        best_i = int(start.argmax())
        best_j = int(end.argmax())
        if best_j < best_i:
            best_j = best_i
        score = float(start[best_i] + end[best_j]) - null
        offsets = tok(str(row.get("question") or ""),
                      str(row.get("context") or ""),
                      truncation="only_second", max_length=max_len,
                      return_offsets_mapping=True)["offset_mapping"]
        seq = tok(str(row.get("question") or ""),
                  str(row.get("context") or ""),
                  truncation="only_second", max_length=max_len
                  ).sequence_ids(0)
        pred = ""
        if score > 0.0 and seq[best_i] == 1:
            s = offsets[best_i][0]
            e = offsets[best_j][1]
            pred = norm(str(row.get("context") or "")[s:e])
        answers = row.get("answers") or []
        if answers:
            em_total += 1
            gold = norm(answers[0].get("text"))
            if pred and pred == gold:
                em += 1
        else:
            none_total += 1
            if not pred:
                none_ok += 1
    return {
        "em": 100.0 * em / max(1, em_total),
        "none_acc": 100.0 * none_ok / max(1, none_total),
        "n_pos": em_total,
        "n_none": none_total,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_plan/extractor_train.jsonl")
    ap.add_argument("--val-data",
                    default="data/open_plan/extractor_val.jsonl")
    ap.add_argument("--base", default="deepset/minilm-uncased-squad2")
    ap.add_argument("--out", default="models/web_extractor")
    ap.add_argument("--metrics",
                    default="bench/web_rerun/extractor_metrics.json")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    import torch
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = load_rows(args.data)
    val_rows = load_rows(args.val_data)
    if args.max_train:
        train_rows = train_rows[:args.max_train]
    print("rows train=%d val=%d device=%s" % (
        len(train_rows), len(val_rows), device), flush=True)

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(
        args.base, local_files_only=True)
    model.to(device)

    def make_batch(batch):
        encs, starts, ends = [], [], []
        for row in batch:
            enc, sp, ep = encode_example(tok, row, args.max_length)
            encs.append(enc)
            starts.append(sp)
            ends.append(ep)
        widest = max(len(e["input_ids"]) for e in encs)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        input_ids, attn, tok_type = [], [], []
        for e in encs:
            ids = list(e["input_ids"])
            n = widest - len(ids)
            input_ids.append(ids + [pad_id] * n)
            attn.append(list(e["attention_mask"]) + [0] * n)
            ttype = list(e.get("token_type_ids") or [0] * len(ids))
            tok_type.append(ttype + [0] * n)
        return input_ids, attn, tok_type, starts, ends

    def make_tensor_batch(batch):
        ids, attn, ttype, starts, ends = make_batch(batch)
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(attn, dtype=torch.long),
                torch.tensor(ttype, dtype=torch.long),
                torch.tensor(starts, dtype=torch.long),
                torch.tensor(ends, dtype=torch.long))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(train_rows) + args.batch_size - 1)
                          // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(
        opt, int(0.1 * total_steps), total_steps)

    best = None
    metrics = {"args": vars(args)}
    for epoch in range(1, args.epochs + 1):
        model.train()
        # Length-bucketed batches (random order) keep CPU dynamic padding
        # tight without changing the epoch sample count.
        ordered = sorted(train_rows, key=lambda r: len(str(r.get("context") or "")))
        batches = [ordered[i:i + args.batch_size]
                   for i in range(0, len(ordered), args.batch_size)]
        random.shuffle(batches)
        t0 = time.time()
        loss_sum = 0.0
        n_batches = 0
        for batch in batches:
            ids, attn, ttype, starts, ends = make_tensor_batch(batch)
            ids, attn = ids.to(device), attn.to(device)
            ttype, starts, ends = ttype.to(device), starts.to(device), ends.to(device)
            out = model(input_ids=ids, attention_mask=attn,
                        token_type_ids=ttype)
            loss = (torch.nn.functional.cross_entropy(
                        out.start_logits, starts)
                    + torch.nn.functional.cross_entropy(
                        out.end_logits, ends)) / 2.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_batches += 1
            if n_batches % 50 == 0:
                print("epoch %d batch %d/%d loss %.4f dt=%.0fs" % (
                    epoch, n_batches, steps_per_epoch,
                    loss_sum / max(1, n_batches), time.time() - t0),
                    flush=True)
        ev = evaluate(model, tok, val_rows, args.max_length, device, torch)
        print("epoch %d loss %.4f val_em %.2f none_acc %.2f dt=%.0fs" % (
            epoch, loss_sum / max(1, n_batches), ev["em"], ev["none_acc"],
            time.time() - t0), flush=True)
        metrics["epoch_%d" % epoch] = {
            "loss": loss_sum / max(1, n_batches), **ev}
        if best is None or ev["em"] > best["em"]:
            best = {"em": ev["em"], "epoch": epoch}
            os.makedirs(args.out, exist_ok=True)
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
    if best is None:
        os.makedirs(args.out, exist_ok=True)
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    metrics["best"] = best
    os.makedirs(os.path.dirname(os.path.abspath(args.metrics)), exist_ok=True)
    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print("WROTE %s best=%s" % (args.out, best), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
