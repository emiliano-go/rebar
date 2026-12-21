#!/usr/bin/env python3
"""Matched 1k-step arms for the M1 whitening test (CPU, byte LM).

Both arms start from the shipped intent arm, see the identical batch stream
(one shared offsets file), the same optimizer, schedule, seed and corpus; the
only difference is the attention score map installed by ``whiten.py``:

  base        q k^T / sqrt(hd)
  base_temp   base * exp(log_temp[layer, head])
  white       (q W)(k W)^T / sqrt(hd),  W = Sigma^-1/2 from a running per-head
              key covariance
  white_temp  white * exp(log_temp[layer, head])

Held-out CE/BPB/PPL comes from fixed windows of the corpus' own val split,
scored with the covariance frozen at the end of training (eval mode never
updates it). The same windows are used for every arm, so the comparison is
paired.

Usage:
  python3 train_whitening.py --arm base --seed 0 --steps 1000
  python3 train_whitening.py --arm white_temp --seed 0 --steps 1000
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
sys.path.insert(0, HERE)

from loader import load_arm  # noqa: E402
from whiten import WhitenedAttention, anisotropy  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
CORPUS = "/data/ornith-byte/corpus"
RESULTS = os.path.join(HERE, "results")
BATCHES = os.path.join(HERE, "batches")


def load_bytes(name):
    with open(os.path.join(CORPUS, name), "rb") as f:
        return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8).long()


def batch_offsets(seed, steps, batch, seq, n, path):
    """The exact window offsets both arms of a seed consume, in order."""
    if os.path.exists(path):
        return torch.load(path, weights_only=True)
    g = torch.Generator().manual_seed(seed)
    off = torch.randint(0, n - seq - 1, (steps, batch), generator=g,
                       dtype=torch.long)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(off, path)
    return off


def windows(text, count, seq, start=0, stride=256):
    off = start + torch.arange(count, dtype=torch.long) * stride
    off = off[off + seq + 1 <= text.numel()]
    return text[off[:, None] + torch.arange(seq + 1)[None, :]]


def ce(model, data, batch=8):
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, data.shape[0], batch):
            ids = data[i:i + batch]
            out = model(ids[:, :-1])
            logits = out[0] if isinstance(out, tuple) else out
            tot += float(F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                ids[:, 1:].reshape(-1), reduction="sum"))
            n += ids[:, 1:].numel()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["base", "base_temp", "white", "white_temp"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temp-lr", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--train-windows", type=int, default=32)
    ap.add_argument("--val-windows", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(RESULTS, exist_ok=True)
    train_text = load_bytes("train.txt")
    val_text = load_bytes("val.txt")
    offs = batch_offsets(args.seed, args.steps, args.batch, args.seq,
                         train_text.numel(),
                         os.path.join(
                             BATCHES,
                             f"seed{args.seed}_T{args.seq}_B{args.batch}"
                             f"_S{args.steps}.pt"))
    val_w = windows(val_text, args.val_windows, args.seq)
    tr_w = windows(train_text, args.train_windows, args.seq, start=1_000_000)
    idx = torch.arange(args.seq + 1)

    model, ck = load_arm(CKPT)
    layers = len(model.blocks)
    heads = model.blocks[0].h
    hd = model.d // heads
    mode = "white" if args.arm.startswith("white") else "base"
    temp = args.arm.endswith("_temp")
    patch = WhitenedAttention(layers, heads, hd, mode=mode, temp=temp)
    patch.install(model)
    model.train()
    patch.train()
    for p in model.parameters():
        p.requires_grad_(True)

    groups = [{"params": [p for p in model.parameters() if p.requires_grad],
               "lr": args.lr, "weight_decay": 0.01}]
    if patch.log_temp is not None:
        groups.append({"params": [patch.log_temp], "lr": args.temp_lr,
                       "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))

    out_path = args.out or os.path.join(
        RESULTS, f"{args.arm}_seed{args.seed}_steps{args.steps}.json")
    rec = {"arm": args.arm, "seed": args.seed, "steps": args.steps,
           "batch": args.batch, "seq": args.seq, "lr": args.lr,
           "temp_lr": args.temp_lr if temp else None,
           "layers": layers, "heads": heads, "head_dim": hd,
           "params": sum(p.numel() for p in model.parameters())
                     + (patch.log_temp.numel() if temp else 0),
           "corpus_train_bytes": int(train_text.numel()),
           "corpus_val_bytes": int(val_text.numel()),
           "eval": {}, "trajectory": [], "seconds": None}
    # step-0 eval: the shared starting point, so every delta is measured
    # from the same number rather than from the first logged step.
    model.eval()
    patch.eval()
    v0 = ce(model, val_w)
    rec["trajectory"].append({"step": 0, "val_ce": v0, "train_loss": None})
    print(f"  eval@0: val CE {v0:.4f} BPB {v0/math.log(2):.4f}", flush=True)
    model.train()
    patch.train()
    t_start = time.time()
    t0 = t_start
    losses = []
    for step in range(args.steps):
        scale = lr_at(step)
        opt.param_groups[0]["lr"] = args.lr * scale
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = args.temp_lr * scale
        rows = train_text[offs[step][:, None] + idx[None, :]]
        opt.zero_grad(set_to_none=True)
        out = model(rows[:, :-1])
        logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                              rows[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.grad is not None], 1.0)
        if patch.log_temp is not None:
            torch.nn.utils.clip_grad_norm_([patch.log_temp], 1.0)
        opt.step()
        losses.append(float(loss))
        if (step + 1) % 50 == 0:
            print(f"[{args.arm} s{args.seed}] step {step+1}/{args.steps} "
                  f"loss {sum(losses[-50:])/50:.4f} "
                  f"{(time.time()-t0)/50:.2f}s/step", flush=True)
            t0 = time.time()
        if args.eval_every and (step + 1) % args.eval_every == 0:
            model.eval()
            patch.eval()
            v = ce(model, val_w)
            model.train()
            patch.train()
            rec["trajectory"].append({"step": step + 1, "val_ce": v,
                                      "train_loss": sum(losses[-50:]) / min(50, len(losses))})
            print(f"  eval@{step+1}: val CE {v:.4f} BPB {v/math.log(2):.4f}",
                  flush=True)

    model.eval()
    patch.eval()
    rec["eval"] = {
        "val_ce": ce(model, val_w),
        "train_window_ce": ce(model, tr_w),
        "final_train_loss": sum(losses[-50:]) / min(50, len(losses)),
        "val_bpb": None, "val_ppl": None,
    }
    rec["eval"]["val_bpb"] = rec["eval"]["val_ce"] / math.log(2)
    rec["eval"]["val_ppl"] = math.exp(rec["eval"]["val_ce"])
    if patch.log_temp is not None:
        rec["temperatures"] = patch.log_temp.detach().exp().tolist()
        rec["log_temperatures"] = patch.log_temp.detach().tolist()
    if mode == "white":
        rec["cov_anisotropy"] = patch.covariance_anisotropy()
    rec["seconds"] = time.time() - t_start
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("arm", "seed", "eval", "seconds")},
                     indent=1))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
