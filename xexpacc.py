"""Score a checkpoint on expression reductions: does the answer come out right?

Aggregate cross-entropy is a poor measure here. In a reduction document most
bytes are the expression and the derivation steps, both of which are partly
copyable, and the answer is only a few bytes, so a real difference in answering
ability moves the average very little.

This runs the model for real: give it `E <expr>` and nothing else, then decode
greedily and compare the digits to the true value. Decoding stops at the first
byte that is not a digit, so getting the length wrong is a failure too.

Usage:
  xexpacc.py --ckpt /data/ornith-byte/runs/expr_cot.pt \
             --text /data/ornith-byte/text/expr-cot-val-direct.txt --n 400
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xcode import DEV, VOCAB, build, forward  # noqa: E402

PAD = 257
DIGITS = set(b"0123456789")


def load_problems(path, limit, seed):
    """(prompt, answer digits, number of derivation steps) for each reduction."""
    raw = Path(path).read_bytes()
    out = []
    for block in raw.split(b"<|doc|>"):
        for red in block.strip().split(b"\n\n"):
            red = red.strip()
            if not red:
                continue
            assert b"\nANS " in red or red.startswith(b"ANS "), red[:60]
            i = red.rindex(b"ANS ")
            prompt = red[: i + 4]
            ans = red[i + 4:].strip()
            assert ans.isdigit(), (prompt[-40:], ans)
            steps = red.count(b"\nS ")
            out.append((prompt, ans, steps))
    rng = random.Random(seed)
    rng.shuffle(out)
    return out[:limit]


def batched(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def run_batch(model, prompts, max_steps):
    """Greedy digits for one batch of prompts. Returns a list of byte strings."""
    n = len(prompts)
    L = max(len(p) for p in prompts)
    ids = torch.full((n, L + max_steps), PAD, dtype=torch.long)
    lens = []
    for b, p in enumerate(prompts):
        t = torch.frombuffer(bytearray(p), dtype=torch.uint8).long()
        ids[b, : len(t)] = t
        lens.append(len(t))
    out = [b"" for _ in range(n)]
    live = list(range(n))
    for _ in range(max_steps):
        with torch.no_grad():
            lg = forward(model, ids[:, : L + max_steps].to(DEV))
        nxt = []
        for b in live:
            pos = lens[b] + len(out[b]) - 1
            byte = int(lg[b, pos].argmax().item())
            if byte not in DIGITS:
                continue                      # stop this row: wrong length
            out[b] += bytes([byte])
            ids[b, pos + 1] = byte          # the byte just decoded
            nxt.append(b)
        live = nxt
        if not live:
            break
    return out


def ce_answers(model, prompts, answers):
    """Teacher-forced nats per answer byte, so the two measures can disagree."""
    tot, n = 0.0, 0
    for b, (p, a) in enumerate(zip(prompts, answers)):
        full = p + a
        ids = torch.frombuffer(bytearray(full), dtype=torch.uint8).long()[None, :].to(DEV)
        with torch.no_grad():
            lg = forward(model, ids)
        lo = len(p) - 1
        tgt = ids[0, lo + 1: lo + 1 + len(a)].to(lg.device)
        tot += float(F.cross_entropy(lg[0, lo: lo + len(a)].view(-1, VOCAB), tgt))
        n += len(a)
    return tot / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location=DEV, weights_only=False)
    model = build(emb_std=0.0)
    model.load_state_dict(ck["model"])
    model.eval()

    problems = load_problems(a.text, a.n, a.seed)
    hit = 0
    by_depth = {}
    prompts, answers = [], []
    for chunk in batched(problems, a.batch):
        got = run_batch(model, [c[0] for c in chunk], a.max_steps)
        for (p, ans, steps), g in zip(chunk, got):
            prompts.append(p)
            answers.append(ans)
            ok = g == ans
            hit += ok
            d = steps
            by_depth.setdefault(str(d), [0, 0])
            by_depth[str(d)][0] += ok
            by_depth[str(d)][1] += 1

    rec = {"stage": "expr_acc", "ckpt": Path(a.ckpt).name, "text": Path(a.text).name,
           "n": len(problems), "em": round(hit / max(1, len(problems)), 4),
           "ce_ans": round(ce_answers(model, prompts, answers), 4),
           "by_steps": {k: {"em": round(v[0] / v[1], 4), "n": v[1]}
                        for k, v in sorted(by_depth.items(), key=lambda kv: int(kv[0]))}}
    print(json.dumps(rec), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
