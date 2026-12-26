#!/usr/bin/env python3
"""Val k-sweep for looped composer: gates, target F1, verbosity vs card."""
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
from organ.answer_head import render_card  # noqa: E402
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


def parse_packet(prompt: str) -> AnswerPacket:
    m = re.match(r"ANSWER: (.*?) \| EVIDENCE: (.*?) \| KIND: (.*?) \| STYLE: (.*?) \| LENGTH: (.*?)(?: \| NEXT: (.*))?$", prompt)
    if not m:
        raise ValueError("bad prompt: " + prompt[:120])
    answer, ev, kind, style, length, nxt = m.groups()
    parts = re.split(r"\[S(\d+)\]\s*", ev)
    rows = []
    for i in range(1, len(parts), 2):
        rows.append({"text": parts[i + 1].strip() if i + 1 < len(parts) else "",
                     "citation": "S" + parts[i], "title": "", "url": ""})
    sources = [{"index": int(r["citation"][1:]), "title": "source", "url": ""} for r in rows]
    return AnswerPacket(organ="web", question="", answer=answer, kind=kind,
                        confidence="high", grounded=True, facts=rows[:2],
                        evidence=rows, sources=sources, style=style,
                        length=length, format="explain", next_action=nxt or "")


def load_rows(path, limit):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", default="data/answer_head_pairs/val.jsonl")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rows = load_rows(args.val, args.n)
    tok = AutoTokenizer.from_pretrained("google-t5/t5-small", local_files_only=True)
    model, _ = load_looped(args.ckpt, device=args.device)
    model.eval()
    result = {"ckpt": args.ckpt, "n": len(rows), "card": {}, "looped": {}}

    # card baseline (deterministic fallback)
    gate_ok = 0; f1s = []; words = []
    for row in rows:
        packet = parse_packet(row["prompt"])
        text = render_card(packet)
        ok, _ = generated_ok(text, packet)
        gate_ok += 1 if ok else 0
        f1s.append(f1(text, row["target"]))
        words.append(len(text.split()))
    result["card"] = {
        "gate_ok": gate_ok, "n": len(rows),
        "gate_rate": round(gate_ok / max(1, len(rows)), 3),
        "f1_mean": round(sum(f1s) / max(1, len(f1s)), 3),
        "words_mean": round(sum(words) / max(1, len(words)), 1),
    }
    print("card", result["card"], flush=True)

    for k in (1, 2, 3, 4):
        gate_ok = 0; f1s = []; words = []; lat = []; pres = 0
        for row in rows:
            packet = parse_packet(row["prompt"])
            src = tok(row["prompt"], return_tensors="pt", truncation=True,
                      max_length=384).to(args.device)
            t0 = time.time()
            out = model.greedy_generate(src.input_ids, src.attention_mask, k=k,
                                        max_new_tokens=args.max_new)
            lat.append(time.time() - t0)
            text = tok.decode(out[0], skip_special_tokens=True).strip()
            ok, _ = generated_ok(text, packet)
            gate_ok += 1 if ok else 0
            f1s.append(f1(text, row["target"]))
            words.append(len(text.split()))
        result["looped"][str(k)] = {
            "gate_ok": gate_ok, "n": len(rows),
            "gate_rate": round(gate_ok / max(1, len(rows)), 3),
            "f1_mean": round(sum(f1s) / max(1, len(f1s)), 3),
            "words_mean": round(sum(words) / max(1, len(words)), 1),
            "sec_mean": round(sum(lat) / max(1, len(lat)), 3),
        }
        print("k=%d" % k, result["looped"][str(k)], flush=True)
    if args.out:
        json.dump(result, open(args.out, "w"), indent=2)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
