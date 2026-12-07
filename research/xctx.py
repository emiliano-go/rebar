"""Can the model learn to use a distant byte when the mask allows it?

The mask is a per-64-row staircase, not a plain causal band: ``v2.TILE`` is 64, so
every block call takes ``RebarBlock._attn_mask``'s anchored branch with ``anchor =
64*(i//64)`` and a row only sees back to its own block anchor (report §75). Reach
therefore sawtooths between ``window`` and ``window+64`` by row and grows with
depth by multi-hop: one layer reaches 190 bytes, eight reach 1,023. A failure to
use a distant byte here is a *learned* limit above that geometric floor, and
``--anchor row`` swaps the staircase for a uniform ``window``-byte band.

Task: one key, filler, then a request to repeat the key.

    KEY kkkkkkkk\n <D bytes of filler> Q\n kkkkkkkk\n

Only the 8 echoed bytes are supervised. D is drawn per example, so the model
cannot memorise a fixed distance. Two arms differ only in the training
distribution of D and are evaluated on the same five distance buckets.

Usage:
  xctx.py --dmax 64  --steps 6000 --log /data/ornith-byte/runs/ctx_short.jsonl
  xctx.py --dmax 704 --steps 6000 --log /data/ornith-byte/runs/ctx_far.jsonl

Past one tile the mask is not the only limit: ``v6.forward`` carries only the
last ``win_kv`` (default 128) keys across a join, so with ``--seq 2048`` and
``--dmax 1900`` the same task measures the *carried window* instead. ``--win_kv
1024`` carries a whole tile and is the arm that says whether the 1,280-byte wall
of report §65 is a property of the architecture or of that one buffer size.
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

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6 import Rebar6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402

DEV = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
VOCAB = 260
PAD = 257
KEYLEN = 8
LETTERS = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz ", dtype=np.uint8)
EVAL_D = (32, 96, 192, 384, 704, 1024, 1536, 1900)


def gen_one(d, rng):
    """Returns (bytes, answer_pos)."""
    key = b"".join(chr(int(rng.integers(97, 123))).encode() for _ in range(KEYLEN))
    filler = b"".join(chr(int(x)).encode() for x in rng.choice(LETTERS, size=d))
    buf = b"KEY " + key + b"\n" + filler + b"Q\n"
    ans_pos = len(buf)
    buf += key + b"\n"
    return buf, ans_pos


def gen_batch(bs, dmax, rng, seq):
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    apos = torch.zeros(bs, dtype=torch.long)
    for b in range(bs):
        d = int(rng.integers(16, dmax + 1))
        txt, ap = gen_one(d, rng)
        assert len(txt) <= seq, f"example {len(txt)} > seq {seq} (d={d})"
        ids[b, : len(txt)] = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        # logits at p predict byte p+1, so the echoed bytes at [ap, ap+8) are
        # supervised from positions [ap-1, ap+7)
        mask[b, ap - 1: ap - 1 + KEYLEN] = True
        apos[b] = ap
    return ids, mask, apos


def build(window, d=256, layers=8, emb_std=0.02, win_kv=128, anchor="block64",
          levels=0, gdn2=False):
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES["lean"])
    # the slow clock is the one channel whose per-token cost does not grow with
    # distance: four delta-rule memories updated every 64/256/1024/4096 bytes,
    # read as a gated sum broadcast to every token of a tile (report §85)
    kw["levels"], kw["gdn2"] = levels, gdn2
    model = Rebar6(d=d, layers=layers, heads=d // 32, window=window, tile=1024, **kw).to(DEV)
    # how many keys the previous tile carries forward; see v6.forward
    model.win_kv = win_kv
    # leave the attribute unset for the default so the mask cache key and the
    # tensors stay identical to every arm that trained before it existed
    if anchor != "block64":
        for blk in model.blocks:
            blk.anchor_mode = anchor
        model.anchor_mode = anchor
    if emb_std > 0:
        torch.nn.init.normal_(model.emb.weight, std=emb_std)
    return model


def forward(model, ids):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    return (out[0] if isinstance(out, tuple) else out).float()


def answer_loss(lg, ids, mask):
    tgt = ids[:, 1:].contiguous()
    return F.cross_entropy(lg[:, :-1].contiguous().view(-1, VOCAB), tgt.view(-1),
                           reduction="none")[mask[:, :-1].contiguous().view(-1)].mean()


@torch.no_grad()
def evaluate(model, seq, n_per, rng_seed=7):
    """Exact 8-byte echo per distance, one distance at a time."""
    model.eval()
    rng = np.random.default_rng(rng_seed)
    out = {}
    for d in EVAL_D:
        if d + 32 > seq:
            continue
        trials = min(n_per, 32)
        hit = 0
        byts = 0
        for _ in range(trials):
            txt, ap = gen_one(d, rng)
            row = torch.full((1, seq), PAD, dtype=torch.long)
            row[0, : len(txt)] = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
            row = row.to(DEV)
            lg = forward(model, row)
            pred = lg[0, ap - 1: ap - 1 + KEYLEN].argmax(-1)
            oracle = row[0, ap: ap + KEYLEN]
            hit += int(bool((pred == oracle).all()))
            byts += int((pred == oracle).sum())
        out[str(d)] = round(hit / trials, 4)
        out["byte_" + str(d)] = round(byts / (trials * KEYLEN), 4)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--win_kv", type=int, default=128)
    ap.add_argument("--anchor", choices=("block64", "row"), default="block64")
    ap.add_argument("--levels", type=int, default=0)
    ap.add_argument("--gdn2", type=int, default=0)
    ap.add_argument("--dmax", type=int, default=704)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=768)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--emb_std", type=float, default=0.02)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--log")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(a.window, emb_std=a.emb_std, win_kv=a.win_kv, anchor=a.anchor,
                  levels=a.levels, gdn2=bool(a.gdn2))
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params {nparam} window {a.window} win_kv {a.win_kv} anchor {a.anchor} "
          f"levels {a.levels} gdn2 {a.gdn2} seq {a.seq} batch {a.batch} dmax {a.dmax}",
          flush=True)

    def log(rec):
        print(json.dumps(rec), flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps(rec) + "\n")

    log({"stage": "init", "params": nparam, "window": a.window, "win_kv": a.win_kv,
         "anchor": a.anchor, "levels": a.levels, "gdn2": a.gdn2,
         "seq": a.seq, "batch": a.batch, "dmax": a.dmax,
         "lr": a.lr, "steps": a.steps, "emb_std": a.emb_std})

    base = evaluate(model, a.seq, a.eval_n)
    log({"stage": "eval", "step": 0, "acc": base})

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ids, mask, _apos = gen_batch(a.batch, a.dmax, rng, a.seq)
        ids, mask = ids.to(DEV), mask.to(DEV)
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = answer_loss(forward(model, ids), ids, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            rec = {"stage": "train", "step": step, "loss": round(float(loss), 4),
                   "lr": lr, "elapsed_s": round(time.time() - t0, 1)}
            if model.slow is not None:
                rec["mem"] = model.slow.norms()
            log(rec)
        if step % a.eval_every == 0:
            log({"stage": "eval", "step": step, "acc": evaluate(model, a.seq, a.eval_n)})
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    # read before evaluate(): the eval re-runs the forward and would overwrite
    # the diagnostic with a batch-1 memory built from scratch
    mem_final = model.slow.norms() if model.slow is not None else None
    final = {"stage": "final", "acc": evaluate(model, a.seq, a.eval_n * 2),
             "params": nparam, "window": a.window, "win_kv": a.win_kv,
             "levels": a.levels, "gdn2": a.gdn2, "mem": mem_final,
             "elapsed_s": round(time.time() - t0, 1)}
    log(final)
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "window": a.window, "win_kv": a.win_kv, "tile": 1024,
                    "levels": a.levels, "gdn2": a.gdn2,
                    "steps": a.steps, "acc": final["acc"]}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
