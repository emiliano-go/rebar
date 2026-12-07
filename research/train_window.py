"""Rebar: give the model a longer reach than it was trained with.

Continues a checkpoint at a wider attention window and a matching sequence, so
the weights learn to *use* the bytes they can already address. The knob
(window) is what inference reads; this is what makes a large value honest.

One thing matters and is easy to get wrong: the gate values live outside
``state_dict``. A checkpoint saved without them NaNs on load, because the
recurrent contributions sit at exactly 1.0 and compound. Every save here
carries them across.

    python research/train_window.py --seq 2048 --window 2048 --steps 400

Sequence length and window are separate costs and it is easy to conflate them.
With the two held equal on the 8 GB card that also runs other work: 512 = 424 MB,
1024 = 677 MB, 2048 = 1298 MB, 4096 = 3043 MB. At a fixed 16384 bytes, the
window alone is the whole bill:

    16384 / window  128     606 MB
    16384 / window  512    1355 MB
    16384 / window 1024    2342 MB
    16384 / window 1536    3286 MB
    16384 / window 2048    4270 MB
    16384 / window 4096     OOM

That is with ``--grad-ckpt``, which recomputes each block on the backward pass
instead of holding all eight blocks' sequence-wide intermediates at once.
Without it a 16384 step needs about 6.9 GB and fails here. The price is time:
roughly 23 s a step at 16k against 2.7 s at 2048.
"""

import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")

from v6 import Rebar6  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(path, kw):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    model = Rebar6(d=128, layers=8, **kw).to(DEV)
    model.load_state_dict(ck["model"], strict=False)
    if hasattr(model, "gates"):
        for name, value in (ck.get("gates") or {}).items():
            try:
                model.gates.open_(name, value=value)
            except (AttributeError, KeyError, TypeError):
                continue
    return model, ck


@torch.no_grad()
def bits_per_byte(model, text, seq, chunks=8):
    """Mean CE in bits/byte over held-out text at a fixed length."""
    model.eval()
    total, count = 0.0, 0
    span = len(text) // chunks
    for i in range(chunks):
        chunk = text[i * span:(i + 1) * span][:seq + 1]
        if len(chunk) < 8:
            continue
        ids = torch.tensor([list(chunk)], device=DEV)
        logits = model(ids[:, :-1])
        logits = logits[0] if isinstance(logits, tuple) else logits
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        total += float(loss) / math.log(2) * (len(chunk) - 1)
        count += len(chunk) - 1
    model.train()
    return total / max(1, count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v6_clean.pt")
    ap.add_argument("--out", default="/data/ornith-byte/rebar8_v6_win.pt")
    ap.add_argument("--corpus", default="/data/ornith-byte/corpus/train.txt")
    ap.add_argument("--val", default="/data/ornith-byte/corpus/val.txt")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="recompute blocks on the backward pass: the only way "
                         "a long sequence fits, at about 23 s a 16k step")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)

    kw = dict(levels=4, gdn2=True, use_index=False, exact_every=4,
              moe=True, zp=True, window=a.window)
    model, ck = load(a.ckpt, kw)
    model.grad_ckpt = bool(a.grad_ckpt)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)

    with open(a.corpus, "rb") as fh:
        corpus = fh.read()
    with open(a.val, "rb") as fh:
        val = fh.read()

    # the reach this checkpoint was trained with, as best we know it
    trained = int((ck.get("arm_kw") or {}).get("window", 128))
    before = bits_per_byte(model, val, min(1024, a.seq))
    print(json.dumps({"event": "start", "seq": a.seq, "window": a.window,
                      "steps": a.steps, "trained_window": trained,
                      "bpb_before": round(before, 3)}), flush=True)

    started = time.perf_counter()
    history = []
    for step in range(1, a.steps + 1):
        off = random.randrange(0, max(1, len(corpus) - a.seq * a.batch - 2))
        span = corpus[off:off + a.seq * a.batch + 1]
        ids = torch.tensor([list(span)], device=DEV)
        logits = model(ids[:, :-1])
        logits = logits[0] if isinstance(logits, tuple) else logits
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % a.eval_every == 0 or step == a.steps:
            bpb = bits_per_byte(model, val, min(1024, a.seq))
            row = {"event": "step", "step": step,
                   "loss": round(float(loss.detach()), 3),
                   "bpb": round(bpb, 3),
                   "elapsed_s": round(time.perf_counter() - started),
                   "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20)
                   if torch.cuda.is_available() else None}
            history.append(row)
            print(json.dumps(row), flush=True)

        if step % a.save_every == 0 or step == a.steps:
            save = {"model": model.state_dict(),
                    "arm_kw": dict(kw),
                    "gates": ck.get("gates") or {},
                    "steps": step,
                    "window": a.window,
                    "grad_ckpt": bool(a.grad_ckpt),
                    "trained_from": os.path.basename(a.ckpt)}
            tmp = a.out + ".tmp"
            torch.save(save, tmp)
            os.replace(tmp, a.out)

    print(json.dumps({"event": "done", "out": a.out,
                      "bpb_before": round(before, 3),
                      "bpb_after": history[-1]["bpb"] if history else None,
                      "elapsed_s": round(time.perf_counter() - started)}),
          flush=True)


if __name__ == "__main__":
    main()
