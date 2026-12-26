#!/usr/bin/env python3
"""Evaluate a looped composer checkpoint on teacher pairs (k=1..4)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from transformers import AutoTokenizer  # noqa: E402
from training.looped_composer import load_looped  # noqa: E402
from organ.answer_packet import AnswerPacket  # noqa: E402
from organ.answer_verify import generated_ok  # noqa: E402


def toks(text):
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def f1(pred, gold):
    p, g = toks(pred), toks(gold)
    if not p or not g:
        return 0.0
    common = {}
    for w in g:
        common[w] = common.get(w, 0) + 1
    hit = 0
    for w in p:
        if common.get(w, 0) > 0:
            hit += 1
            common[w] -= 1
    if hit == 0:
        return 0.0
    prec = hit / len(p)
    rec = hit / len(g)
    return 2 * prec * rec / (prec + rec)


def load_rows(path, limit):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", default="data/answer_head_pairs/val.jsonl")
    ap.add_argument("--n", type=int, default=8, help="rows to generate")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--loss-only", action="store_true")
    args = ap.parse_args()
    rows = load_rows(args.val, 0)
    tok = AutoTokenizer.from_pretrained("google-t5/t5-small", local_files_only=True)
    model, _ = load_looped(args.ckpt, device=args.device)
    model.eval()
    pad = tok.pad_token_id or 0

    # teacher-forced loss per k on all val rows
    losses = {}
    for k in (1, 2, 3, 4):
        tot = 0.0
        cnt = 0
        for row in rows:
            src = tok(row["prompt"], return_tensors="pt", truncation=True,
                      max_length=384).to(args.device)
            tgt = tok(row["target"], return_tensors="pt", truncation=True,
                      max_length=128).to(args.device)
            labels = tgt.input_ids.clone()
            labels[labels == pad] = -100
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                                 enabled=(args.device == "cuda")):
                loss = model.loss(src.input_ids, src.attention_mask, labels, k=k)
            tot += float(loss)
            cnt += 1
        losses[str(k)] = round(tot / max(1, cnt), 4)
    result = {"ckpt": args.ckpt, "n_val": len(rows), "val_loss": losses, "gen": {}}
    print("val_loss", losses)
    if args.loss_only:
        if args.out:
            json.dump(result, open(args.out, "w"), indent=2)
        return 0

    sample = rows[:args.n]
    for k in (1, 2, 3, 4):
        gate_ok = 0
        f1s = []
        words = []
        lat = []
        examples = []
        for row in sample:
            src = tok(row["prompt"], return_tensors="pt", truncation=True,
                      max_length=384).to(args.device)
            t0 = time.time()
            out_ids = model.greedy_generate(src.input_ids, src.attention_mask, k=k,
                                            max_new_tokens=args.max_new)
            dt = time.time() - t0
            text = tok.decode(out_ids[0], skip_special_tokens=True).strip()
            packet = AnswerPacket(answer=str(row["prompt"]).split(" | ")[0].replace("ANSWER: ", ""))
            # rebuild a packet for the gate from the prompt's answer + target evidence
            answer = str(row["prompt"]).split(" | ")[0].replace("ANSWER: ", "")
            ev = []
            m = re.search(r"EVIDENCE: (.*?) \| KIND:", row["prompt"])
            if m:
                ev = [{"text": m.group(1), "citation": "S1", "title": "", "url": ""}]
            packet = AnswerPacket(organ="web", answer=answer, evidence=ev,
                                  sources=[{"index": 1, "title": "source", "url": ""}])
            ok, _ = generated_ok(text, packet)
            gate_ok += 1 if ok else 0
            f1s.append(f1(text, row["target"]))
            words.append(len(text.split()))
            lat.append(dt)
            if len(examples) < 2:
                examples.append({"q": row["prompt"][:120], "gold": row["target"][:160],
                                 "out": text[:200]})
        result["gen"][str(k)] = {
            "gate_ok": gate_ok, "n": len(sample),
            "f1_mean": round(sum(f1s) / max(1, len(f1s)), 3),
            "words_mean": round(sum(words) / max(1, len(words)), 1),
            "sec_mean": round(sum(lat) / max(1, len(lat)), 3),
            "examples": examples,
        }
        print("k=%d" % k, {kk: vv for kk, vv in result["gen"][str(k)].items() if kk != "examples"})
    if args.out:
        json.dump(result, open(args.out, "w"), indent=2)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
