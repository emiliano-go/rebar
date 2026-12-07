"""Thinking corpus: does emitting intermediate steps buy depth a byte model lacks?

Why this exists: the trace corpus (xtrace.py) is a synthetic graph walk, and
every "thinking" mechanism measured against it was really being measured against
a lookup table of edges. This is a different, denser task with an oracle chain
of thought: n-digit addition written least-significant-digit first, so column i
is position i, and the carry from column i into column i+1 is the serial
dependency.

    ADD 4
    A 4719        digits LSB first, so this is the number 9174
    B 3826
    S 4           S m = the first m carry-chain results are given
    0:5
    1:3
    Q
    ANS 5512      digits LSB first, so the answer 2155

The task is verifiable by construction (the generator asserts against Python
integer addition), it has no copy shortcut for the low digits, and it has a real
depth k = n: column i+1 cannot be read until the carry out of column i is known.

The knob that makes this a thinking experiment is --scratch:
    none        no S block. The model must carry the whole chain in its hidden
                state. This is the "latent thinking" arm.
    full        all n results are in the prompt. The answer's digits are then a
                copy of the scratch digits, and the serial chain is gone.
    m (int<n)   the first m results are given, the other n-m must be computed.
Emitting the answer is the emitted-thinking arm: every scratch digit is in the
prompt at its own position, so the model reads instead of chaining.

--pad K inserts K irrelevant P lines between the scratch block and the answer.
That is the reach test applied to thinking: our measured influence dies at 16-32
bytes (xreach.py, report 52), so scratch digits farther than that from the answer
position should stop helping. If pad hurts, emitted thinking here is copying, and
its budget is set by reach rather than by the chain length.

Every arm is scored identically: greedy exact match on the n answer digits.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from v6 import Rebar6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402

DEV = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
VOCAB = 260
PAD = 257
DIGITS = b"0123456789"


def add_chain(a_digits, b_digits):
    """Oracle: returns (result_digits, carries) for LSB-first digit lists."""
    n = len(a_digits)
    out, carry = [], 0
    for i in range(n):
        t = a_digits[i] + b_digits[i] + carry
        out.append(t % 10)
        carry = t // 10
    return out, carry


def gen_one(n, rng, scratch="none", pad=0, cot=False):
    """One example. Returns (bytes, answer_pos, sup_start, meta).

    sup_start is the first byte the model must produce. With cot=False that is
    the answer's first digit (the scratch, if any, is given in the prompt). With
    cot=True it is the 'S' of the scratch header, so the model writes the whole
    carry chain itself before answering.
    """
    a = rng.integers(0, 10, size=n).tolist()
    b = rng.integers(0, 10, size=n).tolist()
    res, carry_out = add_chain(a, b)

    # the generator is the oracle: check it against integer arithmetic
    av = sum(d * 10**i for i, d in enumerate(a))
    bv = sum(d * 10**i for i, d in enumerate(b))
    rv = sum(d * 10**i for i, d in enumerate(res)) + carry_out * 10**n
    assert av + bv == rv, (a, b, res)

    m = {"none": 0, "full": n, "half": n // 2}.get(scratch, None)
    m = int(scratch) if m is None else m
    assert 0 <= m <= n, f"scratch {scratch} out of range for n={n}"

    ans = bytes(DIGITS[d] for d in res)
    buf = bytearray(b"ADD %d\n" % n)
    buf += b"A " + bytes(DIGITS[d] for d in a) + b"\n"
    buf += b"B " + bytes(DIGITS[d] for d in b) + b"\n"
    if cot:
        sup_start = len(buf)
        buf += b"S %d\n" % n
        for i in range(n):
            buf += b"%d:%d\n" % (i, res[i])
    else:
        if m:
            buf += b"S %d\n" % m
            for i in range(m):
                buf += b"%d:%d\n" % (i, res[i])
        for i in range(pad):
            buf += b"P %d\n" % (i % 10)
        sup_start = None
    buf += b"Q\nANS "
    answer_pos = len(buf)
    buf += ans + b"\n"
    if sup_start is None:
        sup_start = answer_pos
    return bytes(buf), answer_pos, sup_start, {"n": n, "m": m, "carry": carry_out,
                                               "ans": ans, "cot": cot}


def gen_batch(bs, kmax, rng, seq, scratch, pad, cot=False):
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    apos = torch.zeros(bs, dtype=torch.long)
    ns = torch.zeros(bs, dtype=torch.long)
    for b in range(bs):
        n = int(rng.integers(1, kmax + 1))
        txt, ap, ss, _meta = gen_one(n, rng, scratch, pad, cot)
        assert len(txt) <= seq, f"example {len(txt)} > seq {seq} (n={n} pad={pad})"
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[b, : len(t)] = t
        # logits at p predict byte p+1, so supervised bytes [ss, ap+n) are read
        # from positions [ss-1, ap+n-1)
        mask[b, ss - 1: ap - 1 + n] = True
        apos[b] = ap
        ns[b] = n
    return ids, mask, apos, ns


def build(seq, d=256, layers=8):
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES["lean"])
    model = Rebar6(d=d, layers=layers, heads=d // 32, tile=1024, **kw).to(DEV)
    return model


def forward(model, ids):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    lg = out[0] if isinstance(out, tuple) else out
    return lg.float()


def answer_loss(lg, ids, mask):
    tgt = ids[:, 1:].contiguous()
    return F.cross_entropy(lg[:, :-1].contiguous().view(-1, VOCAB), tgt.view(-1),
                           reduction="none")[mask[:, :-1].contiguous().view(-1)].mean()


@torch.no_grad()
def evaluate(model, kmax, seq, n_per, scratch, pad, cot=False, rng_seed=999):
    """Exact match on the n answer digits, greedy, one n at a time.

    With cot=True the model writes the scratch block itself: bytes from sup_start
    on are decoded autoregressively from its own predictions, and the answer is
    read at the oracle offset. A wrong scratch line shifts nothing (the offset is
    fixed), so it simply costs the answer.
    """
    model.eval()
    rng = np.random.default_rng(rng_seed)
    out = {}
    for n in range(1, kmax + 1):
        ids = torch.full((n_per, seq), PAD, dtype=torch.long)
        apos = torch.zeros(n_per, dtype=torch.long)
        ss = torch.zeros(n_per, dtype=torch.long)
        for b in range(n_per):
            txt, ap, s0, _m = gen_one(n, rng, scratch, pad, cot)
            assert len(txt) <= seq
            t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
            ids[b, : len(t)] = t
            apos[b] = ap
            ss[b] = s0
        # the format is fixed width for a fixed n, so these are constant
        ap, s0 = int(apos[0]), int(ss[0])
        assert bool((apos == ap).all()) and bool((ss == s0).all()), "ragged offsets"
        ids = ids.to(DEV)
        gen = ids.clone()
        if cot:
            total = int((ids != PAD).sum(1).max())
            for j in range(s0, total):
                if j == 0:
                    continue
                pred = forward(model, gen)[:, j - 1].argmax(-1)
                gen[:, j] = pred
        else:
            lg = forward(model, gen)
            ar = torch.arange(n_per, device=DEV)
            for j in range(n):
                gen[ar, ap + j] = lg[ar, ap + j - 1].argmax(-1)
        ok = (gen[:, ap: ap + n] == ids[:, ap: ap + n]).all(1)
        out[n] = float(ok.float().mean())
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    # Annealing length and floor, so "more steps" can be separated from "a longer
    # schedule". The default is a cosine over the whole run, which is what every
    # arm before this used; --anneal K with --lr_floor F anneals by step K and
    # then holds at lr*F, so an arm can run long without a late anneal.
    ap.add_argument("--anneal", type=int, default=0)
    ap.add_argument("--lr_floor", type=float, default=0.0)
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--scratch", default="none")
    ap.add_argument("--pad", type=int, default=0)
    ap.add_argument("--cot", action="store_true")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--out")
    ap.add_argument("--log")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.sample:
        rng = np.random.default_rng(a.seed)
        for _ in range(a.sample):
            n = int(rng.integers(1, a.kmax + 1))
            txt, pos, _s0, meta = gen_one(n, rng, a.scratch, a.pad, a.cot)
            print("---", meta, "len", len(txt), "anspos", pos)
            print(txt.decode("latin1"))
        return

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(a.seq)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params {nparam} scratch={a.scratch} pad={a.pad} cot={a.cot} "
          f"kmax={a.kmax} seq={a.seq}", flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps({"stage": "init", "params": nparam, "scratch": a.scratch,
                                "pad": a.pad, "cot": a.cot, "kmax": a.kmax,
                                "lr": a.lr, "batch": a.batch,
                                "anneal": a.anneal or a.steps,
                                "lr_floor": a.lr_floor,
                                "steps": a.steps}) + "\n")

    base = evaluate(model, a.kmax, a.seq, a.eval_n, a.scratch, a.pad, a.cot)
    print("init acc", {k: round(v, 4) for k, v in base.items()}, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    t0 = time.time()
    tok = 0
    for step in range(1, a.steps + 1):
        ids, mask, _apos, _ns = gen_batch(a.batch, a.kmax, rng, a.seq, a.scratch, a.pad, a.cot)
        ids, mask = ids.to(DEV), mask.to(DEV)
        tok += int(mask.sum())
        lr = a.lr * (a.lr_floor + (1 - a.lr_floor) * 0.5 * (
            1 + math.cos(math.pi * min(step, a.anneal or a.steps)
                         / (a.anneal or a.steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = answer_loss(forward(model, ids), ids, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            rec = {"stage": "train", "step": step, "loss": round(float(loss), 4),
                   "lr": lr, "answer_bytes": tok, "elapsed_s": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if step % a.eval_every == 0:
            acc = evaluate(model, a.kmax, a.seq, a.eval_n, a.scratch, a.pad, a.cot)
            rec = {"stage": "eval", "step": step, "acc": acc,
                   "mean": sum(acc.values()) / len(acc)}
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    acc = evaluate(model, a.kmax, a.seq, a.eval_n * 2, a.scratch, a.pad, a.cot)
    rec = {"stage": "final", "acc": acc, "mean": sum(acc.values()) / len(acc),
           "init": base, "params": nparam, "scratch": a.scratch, "pad": a.pad,
           "cot": a.cot, "answer_bytes": tok, "elapsed_s": round(time.time() - t0, 1)}
    print(json.dumps(rec), flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "tile": 1024, "steps": a.steps, "acc": acc,
                    "scratch": a.scratch, "pad": a.pad, "cot": a.cot,
                    "kmax": a.kmax}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
