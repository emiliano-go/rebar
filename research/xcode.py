"""Train the lean Rebar6 from scratch on any plain-symbol shards, same loop everywhere.

The point is a fair code-versus-prose number. Both corpora go through one loop,
one model, one learning-rate schedule, one eval, so the only difference is the
bytes. Nats per byte is the score; per-position CE excludes EOT/BOS so a corpus
with more document boundaries is not flattered by cheap predictions.

Usage:
  xcode.py --train /data/ornith-byte/plain/code-train --val /data/ornith-byte/plain/code-val \
           --val2 /data/ornith-byte/plain/val-ts --steps 6000
  xcode.py --train /data/ornith-byte/plain/ts-train  --val /data/ornith-byte/plain/val-ts \
           --val2 /data/ornith-byte/plain/code-val --steps 6000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REBAR = str(Path(__file__).resolve().parent)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, REBAR)
from v6 import Rebar6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402
from textshards import PlainDataset  # noqa: E402

DEV = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
VOCAB = 260
EOT = 256


def build(d=256, layers=8, emb_std=0.02, anchor="block64", levels=0, gdn2=False):
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES["lean"])
    # the slow clock is off in every arm that produced a number before §91;
    # it is opt-in here so those arms stay bit-identical
    kw["levels"] = levels
    kw["gdn2"] = gdn2
    model = Rebar6(d=d, layers=layers, heads=d // 32, tile=1024, **kw).to(DEV)
    # unset for the default so the mask cache key and the tensors stay identical
    # to every arm that trained before the knob existed (report §75, §76)
    if anchor != "block64":
        for blk in model.blocks:
            blk.anchor_mode = anchor
        model.anchor_mode = anchor
    if emb_std > 0:
        # The head is tied to the embedding, and nn.Embedding initialises with
        # std 1.0, so a fresh model starts at 233 nats instead of ln(260)=5.56.
        torch.nn.init.normal_(model.emb.weight, std=emb_std)
    return model


def forward(model, ids):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    lg = out[0] if isinstance(out, tuple) else out
    return lg.float()


def window_batch(ds, idxs, seq):
    sym = np.stack([ds[i][0] for i in idxs])
    nxt = np.stack([ds[i][2] for i in idxs])
    return (torch.from_numpy(sym).long().to(DEV), torch.from_numpy(nxt).long().to(DEV))


def ce(logits, tgt):
    """Per-position cross entropy, shape (B*T,)."""
    return F.cross_entropy(logits[:, :-1].contiguous().view(-1, VOCAB),
                           tgt[:, :-1].contiguous().view(-1), reduction="none")


def nats_per_byte(lg, tgt):
    loss = ce(lg, tgt)
    nxt = tgt[:, :-1].contiguous().view(-1)
    is_byte = nxt < 256
    all_ce = float(loss.mean())
    byte_ce = float(loss[is_byte].mean()) if bool(is_byte.any()) else float("nan")
    bits = byte_ce / math.log(2)
    return {"ce_all": round(all_ce, 4), "ce_byte": round(byte_ce, 4),
            "bits_per_byte": round(bits, 4), "n_byte": int(is_byte.sum())}


@torch.no_grad()
def evaluate(model, ds, seq, n, batch):
    """Fixed windows: the first n of the val set, in shard order, so runs compare."""
    model.eval()
    tot = {"ce_all": 0.0, "ce_byte": 0.0, "n": 0}
    for i in range(0, min(n, len(ds)), batch):
        idxs = list(range(i, min(i + batch, n)))
        ids, tgt = window_batch(ds, idxs, seq)
        r = nats_per_byte(forward(model, ids), tgt)
        w = len(idxs)
        tot["ce_all"] += r["ce_all"] * w
        tot["ce_byte"] += r["ce_byte"] * w
        tot["n"] += w
    model.train()
    out = {"ce_all": round(tot["ce_all"] / tot["n"], 4),
           "ce_byte": round(tot["ce_byte"] / tot["n"], 4),
           "windows": tot["n"]}
    out["bits_per_byte"] = round(out["ce_byte"] / math.log(2), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--val2", default="", help="second val set, for transfer")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--emb_std", type=float, default=0.02,
                    help="embedding init std; 0 keeps torch's default 1.0")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--log")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--levels", type=int, default=0,
                    help="slow-clock levels; 0 = off. Level 1 needs 4 tiles "
                         "(4096 bytes), level 2 needs 16, level 3 needs 64")
    ap.add_argument("--gdn2", type=int, default=0)
    ap.add_argument("--anchor", choices=("block64", "row"), default="block64",
                    help="mask geometry; row is the stationary band of report §76")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(emb_std=a.emb_std, anchor=a.anchor, levels=a.levels, gdn2=bool(a.gdn2))
    nparam = sum(p.numel() for p in model.parameters())
    tr = PlainDataset(a.train, seq_len=a.seq)
    va = PlainDataset(a.val, seq_len=a.seq)
    v2 = PlainDataset(a.val2, seq_len=a.seq) if a.val2 else None
    print(f"params {nparam} train_windows {len(tr)} val_windows {len(va)} "
          f"seq {a.seq} batch {a.batch}", flush=True)

    def log(rec):
        print(json.dumps(rec), flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps(rec) + "\n")

    log({"stage": "init", "params": nparam, "train": a.train, "val": a.val,
         "val2": a.val2, "train_windows": len(tr), "val_windows": len(va),
         "seq": a.seq, "batch": a.batch, "lr": a.lr, "steps": a.steps,
         "emb_std": a.emb_std, "anchor": a.anchor,
         "levels": a.levels, "gdn2": a.gdn2})

    base = evaluate(model, va, a.seq, a.eval_n, 16)
    log({"stage": "eval", "step": 0, "val": base,
         **({"val2": evaluate(model, v2, a.seq, a.eval_n, 16)} if v2 else {})})

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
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
        opt.step()
        if step % 200 == 0:
            rec = {"stage": "train", "step": step, "loss": round(float(loss), 4),
                   "lr": lr, "bytes_seen": seen, "elapsed_s": round(time.time() - t0, 1)}
            if model.slow is not None:
                # which levels actually fired, and how far each memory has grown
                rec["mem"] = model.slow.norms()
            log(rec)
        if step % a.eval_every == 0:
            rec = {"stage": "eval", "step": step, "val": evaluate(model, va, a.seq, a.eval_n, 16)}
            if v2:
                rec["val2"] = evaluate(model, v2, a.seq, a.eval_n, 16)
            log(rec)
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    final = {"stage": "final", "val": evaluate(model, va, a.seq, a.eval_n * 2, 16),
             "params": nparam, "bytes_seen": seen, "train": a.train, "val_root": a.val,
             "elapsed_s": round(time.time() - t0, 1)}
    if v2:
        final["val2"] = evaluate(model, v2, a.seq, a.eval_n * 2, 16)
    log(final)
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "tile": 1024, "train": a.train, "steps": a.steps}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
