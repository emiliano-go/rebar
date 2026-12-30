#!/usr/bin/env python3
"""Mixed-depth SFT for the looped T5 composer (Dory2.0-style recipe).

Teacher pairs come from bench/build_answer_head_pairs.py (open data only).
Training timeline:
  * first warm_frac of steps: k=1 only (protects the T5-initialized encoder);
  * then mixed k in {1..4}, with one_loop_frac of steps forced to k=1;
  * optional --depth-distill phase (Dory): student loop k, same-weight teacher
    k+1 scored on-policy (not enabled by default).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402
from training.looped_composer import LoopConfig, LoopedT5Composer  # noqa: E402


class PairDataset(Dataset):
    def __init__(self, path, tok, max_input, max_target, limit=0):
        self.rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
                    if limit and len(self.rows) >= limit:
                        break
        self.tok = tok
        self.max_input = max_input
        self.max_target = max_target

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        src = self.tok(r["prompt"], truncation=True, max_length=self.max_input)
        tgt = self.tok(r["target"], truncation=True, max_length=self.max_target)
        return {
            "input_ids": src["input_ids"],
            "attention_mask": src["attention_mask"],
            "labels": tgt["input_ids"],
        }


def collate(batch, pad_id):
    def pad(seqs, value):
        m = max(len(s) for s in seqs)
        return [s + [value] * (m - len(s)) for s in seqs]
    return {
        "input_ids": torch.tensor(pad([b["input_ids"] for b in batch], pad_id)),
        "attention_mask": torch.tensor(pad([b["attention_mask"] for b in batch], 0)),
        "labels": torch.tensor(pad([b["labels"] for b in batch], -100)),
    }


def sample_k(step: int, total: int, warm_frac: float, one_loop_frac: float) -> int:
    if step < int(total * warm_frac):
        return 1
    if random.random() < one_loop_frac:
        return 1
    return random.randint(1, 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/answer_head_pairs/train.jsonl")
    ap.add_argument("--val", default="data/answer_head_pairs/val.jsonl")
    ap.add_argument("--out", default="models/answer_head/looped_composer_pilot.pt")
    ap.add_argument("--init-ckpt", default="", help="optional T5 state_dict ckpt (e.g. RL generator)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-input", type=int, default=384)
    ap.add_argument("--max-target", type=int, default=192)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--warm-frac", type=float, default=0.30)
    ap.add_argument("--one-loop-frac", type=float, default=0.10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--use-conditioning", type=int, default=1)
    ap.add_argument("--use-adaptive-delta", type=int, default=0)
    args = ap.parse_args()
    from training import guard
    guard.start("composer", [args.train, args.val], [Path(__file__).with_name("pairs.py"), __file__])
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained("google-t5/t5-small", local_files_only=True)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        "google-t5/t5-small", local_files_only=True)
    if args.init_ckpt and os.path.isfile(args.init_ckpt):
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        missing, unexpected = base.load_state_dict(sd, strict=False)
        print("init from", args.init_ckpt, "missing", len(missing), "unexpected", len(unexpected))
    cfg = LoopConfig(use_conditioning=bool(args.use_conditioning),
                     use_adaptive_delta=bool(args.use_adaptive_delta))
    model = LoopedT5Composer(base, cfg)
    model.to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print("params:", n_params, "device:", args.device)

    ds = PairDataset(args.train, tok, args.max_input, args.max_target, args.max_rows)
    val_ds = PairDataset(args.val, tok, args.max_input, args.max_target, 64) if os.path.isfile(args.val) else None
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    steps_per_epoch = max(1, len(dl) // args.grad_accum)
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(10, int(total * 0.06))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        return args.lr * max(0.05, 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup))))

    step = 0
    t0 = time.time()
    model.train()
    for epoch in range(args.epochs):
        for bi, batch in enumerate(dl):
            if step >= total:
                break
            k = sample_k(step, total, args.warm_frac, args.one_loop_frac)
            batch = {key: v.to(args.device) for key, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(args.device == "cuda")):
                loss = model.loss(batch["input_ids"], batch["attention_mask"], batch["labels"], k=k)
                loss = loss / args.grad_accum
            loss.backward()
            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for g in optim.param_groups:
                    g["lr"] = lr_at(step)
                optim.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1:
                    print("step %d/%d k=%d loss=%.4f lr=%.2e %.1fs" % (
                        step, total, k, float(loss) * args.grad_accum,
                        optim.param_groups[0]["lr"], time.time() - t0), flush=True)

    # validation loss at k=1 and k=4
    model.eval()
    if val_ds is not None:
        for kval in (1, 4):
            vdl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=lambda b: collate(b, tok.pad_token_id))
            losses = []
            with torch.no_grad():
                for batch in vdl:
                    batch = {key: v.to(args.device) for key, v in batch.items()}
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(args.device == "cuda")):
                        losses.append(float(model.loss(batch["input_ids"], batch["attention_mask"],
                                                       batch["labels"], k=kval)))
            print("val k=%d loss=%.4f" % (kval, sum(losses) / max(1, len(losses))), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    print("saved", out, "steps", step, "wall", round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
