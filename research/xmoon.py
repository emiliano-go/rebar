"""Muon on the hidden matrices, AdamW on everything else, one loop for both arms.

DeepSeek-V3/K2 and Kimi K2 train with MuonClip: the same Muon steps below plus a
QK-clip that rescales attention logits when they run away. The clip exists for
trillion-token runs; at 8.5 M parameters and 24 MB of data the instability it
guards against is not the thing that decides the result, so only Muon is ported
here. That keeps the arm a single change: how the gradient is turned into a step.

Muon takes the gradient, pulls it toward an orthogonal matrix with a Newton
Schulz iteration, and steps along that. It applies to the 2-D hidden matrices
only. The embedding and head are tied (`emb.weight`), and orthonormalising an
embedding is not part of the method.

Usage (three arms, same data and steps, only the optimizer differs):
  xmoon.py --opt adamw --lr 3e-4  --log .../moon_adamw.jsonl --out .../moon_adamw.pt
  xmoon.py --opt muon  --lr 0.005 --log .../moon_lr5e3.jsonl --out .../moon_lr5e3.pt
  xmoon.py --opt muon  --lr 0.02  --log .../moon_lr2e2.jsonl --out .../moon_lr2e2.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textshards import PlainDataset  # noqa: E402
from xcode import build, ce, evaluate, forward, window_batch  # noqa: E402


def ortho(g, steps=10, eps=1e-7):
    """Orthogonalise a 2-D gradient with the quintic Newton-Schulz iteration.

    Ten steps, not the five that Muon uses at scale: on a 256-wide matrix five
    steps leave singular values spread over a condition number near 100, ten
    reach about 1.7, which is the fixed point of this quintic. The cost here is
    ten 256-cubed matmuls, nothing next to a training step.
    """
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if transposed else x


def split_params(model):
    hidden, other = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (hidden if p.ndim == 2 and name != "emb.weight" else other).append(p)
    return hidden, other


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--val2", default="")
    ap.add_argument("--opt", choices=("adamw", "muon"), default="muon")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=384)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--mom", type=float, default=0.95)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--emb_std", type=float, default=0.02)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--log")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(emb_std=a.emb_std)
    tr = PlainDataset(a.train, seq_len=a.seq)
    va = PlainDataset(a.val, seq_len=a.seq)
    v2 = PlainDataset(a.val2, seq_len=a.seq) if a.val2 else None
    hidden, other = split_params(model)
    nparam = sum(p.numel() for p in model.parameters())

    def log(rec):
        print(json.dumps(rec), flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps(rec) + "\n")

    log({"stage": "init", "opt": a.opt, "params": nparam, "lr": a.lr, "mom": a.mom,
         "hidden_tensors": len(hidden), "other_tensors": len(other),
         "train_windows": len(tr), "seq": a.seq, "batch": a.batch, "steps": a.steps})
    log({"stage": "eval", "step": 0, "val": evaluate(model, va, a.seq, a.eval_n, 16),
         **({"val2": evaluate(model, v2, a.seq, a.eval_n, 16)} if v2 else {})})

    # one lr for both groups keeps the arms to a single difference
    opt = torch.optim.AdamW(other, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    bufs = {id(p): torch.zeros_like(p) for p in hidden}

    def muon_step(lr):
        for p in hidden:
            if p.grad is None:
                continue
            g = p.grad
            buf = bufs[id(p)]
            buf.mul_(a.mom).add_(g)
            v = g.add(buf, alpha=a.mom)                     # nesterov
            scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            if a.wd:
                p.data.mul_(1 - lr * a.wd)
            p.data.add_(ortho(v), alpha=-lr * scale)

    t0 = time.time()
    seen = 0
    for step in range(1, a.steps + 1):
        idxs = rng.integers(0, len(tr), size=a.batch).tolist()
        ids, tgt = window_batch(tr, idxs, a.seq)
        seen += ids.numel()
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = ce(forward(model, ids), tgt).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if a.opt == "muon":
            muon_step(lr)
        else:
            opt.step()
        if step % 200 == 0:
            log({"stage": "train", "step": step, "loss": round(float(loss), 4),
                 "lr": lr, "bytes_seen": seen, "elapsed_s": round(time.time() - t0, 1)})
        if step % a.eval_every == 0:
            rec = {"stage": "eval", "step": step,
                   "val": evaluate(model, va, a.seq, a.eval_n, 16)}
            if v2:
                rec["val2"] = evaluate(model, v2, a.seq, a.eval_n, 16)
            log(rec)
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    final = {"stage": "final", "opt": a.opt, "lr": a.lr,
             "val": evaluate(model, va, a.seq, a.eval_n * 2, 16),
             "params": nparam, "bytes_seen": seen, "elapsed_s": round(time.time() - t0, 1)}
    if v2:
        final["val2"] = evaluate(model, v2, a.seq, a.eval_n * 2, 16)
    log(final)
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "tile": 1024, "opt": a.opt, "lr": a.lr,
                    "steps": a.steps}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
