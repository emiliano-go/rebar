"""Agentic corpus: does the model use a tool's reply, or compute on its own?

Why this exists: xcode.py measures language and xthink.py measures arithmetic,
but nothing here measures a tool loop, which is what "agentic" means in
practice: decide an action, receive an observation, act on the observation.
This file is that loop in its smallest honest form.

    CMP 3
    A 471
    B 382
    T 500
    Q
    CALL add 471 382
    RET 0853
    ANS >

The model must (1) copy A and B into the call's arguments and (2) answer a
predicate about the returned sum. Neither half is a copy of one field: the
label depends on comparing the reply with T, so the reply must be read.

The measurement that separates tool use from pretending: --refflip rewrites the
RET digits to a value on the other side of T while keeping the correct label as
the target. A model that reads the reply now answers wrong; a model that
ignores the reply and computes the sum itself still answers right. So

    acc at flip 0   how well the task is done at all
    acc at flip 1   how much of that came from the reply

For a binary label, acc at flip 1 = 1 - acc at flip 0 means the model reads the
reply completely, 1.0 means it ignores it completely, and 0.5 means half of the
answers come from each path.

--tool 0 is the control: no CALL and no RET, the model must produce the same
predicate by resolving the carry chain itself. That is the latent-thinking arm
for a one-byte answer, and it is cheap: the predicate only needs the top column
and the carry into it, but that carry depends on every lower column.

Answer positions are fixed width for a fixed n (RET is always n+1 digits), so
the offsets are constant across a batch and the batch decodes in parallel.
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
from xthink import (DEV, VOCAB, PAD, DIGITS, add_chain, answer_loss,  # noqa: E402
                    build, forward)


def pad_digits(v, w):
    s = str(v).rjust(w, "0")
    assert len(s) == w, (v, w)
    return s.encode()


def gen_one(n, rng, tool=1, flip=0.0):
    """One example. Returns (bytes, ans_pos, spans, call_start, ret_start, ret_len, meta).

    spans are byte ranges the model must produce; the RET digits are never in
    them because those bytes are the tool's, not the model's.
    """
    a = rng.integers(0, 10, size=n).tolist()
    b = rng.integers(0, 10, size=n).tolist()
    av = sum(d * 10 ** i for i, d in enumerate(a))
    bv = sum(d * 10 ** i for i, d in enumerate(b))
    sv = av + bv
    res, carry = add_chain(a, b)
    assert sum(d * 10 ** i for i, d in enumerate(res)) + carry * 10 ** n == sv, (a, b, res)
    w = n + 1
    med = 10 ** n - 1
    tv = max(1, med + int(rng.integers(-2, 3)))
    lab = b">" if sv >= tv else b"<"
    sc = max(0, tv - 1) if lab == b">" else tv
    assert (sc >= tv) != (sv >= tv), (sv, tv, sc)
    corrupt = bool(flip > 0 and rng.random() < flip)
    used = pad_digits(sc if corrupt else sv, w)
    ad = bytes(DIGITS[d] for d in a)
    bd = bytes(DIGITS[d] for d in b)
    buf = (b"CMP %d\nA " % n) + ad + b"\nB " + bd + b"\nT " + pad_digits(tv, w) + b"\nQ\n"
    call_start = len(buf)
    ret_start = ret_len = 0
    if tool:
        buf += b"CALL add " + ad + b" " + bd + b"\n"
        ret_start = len(buf)
        line = b"RET " + used + b"\n"
        ret_len = len(line)
        buf += line
    buf += b"ANS "
    ans_pos = len(buf)
    buf += lab + b"\n"
    spans = []
    if tool:
        spans.append((call_start, ret_start))
    spans.append((ans_pos, ans_pos + 1))
    return buf, ans_pos, spans, call_start, ret_start, ret_len, {
        "n": n, "label": lab, "sum": sv, "thresh": tv, "corrupt": corrupt, "tool": tool}


def gen_batch(bs, kmax, rng, seq, tool, flip=0.0):
    """Greedy: the model writes the call itself, then answers from the reply."""
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    apos = torch.zeros(bs, dtype=torch.long)
    rstart = torch.zeros(bs, dtype=torch.long)
    for bi in range(bs):
        n = int(rng.integers(1, kmax + 1))
        txt, ap, spans, _cs, rs, _rl, _m = gen_one(n, rng, tool, flip)
        assert len(txt) <= seq, f"example {len(txt)} > seq {seq} (n={n})"
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[bi, : len(t)] = t
        for lo, hi in spans:
            mask[bi, lo - 1: hi - 1] = True
        apos[bi] = ap
        rstart[bi] = rs
    return ids, mask, apos, rstart


@torch.no_grad()
def evaluate(model, kmax, seq, n_per, tool, flip, seed=999):
    """Greedy: the model writes the call itself, then answers from the reply."""
    model.eval()
    rng = np.random.default_rng(seed)
    out = {}
    for n in range(1, kmax + 1):
        ids = torch.full((n_per, seq), PAD, dtype=torch.long)
        apos = torch.zeros(n_per, dtype=torch.long)
        cstart = torch.zeros(n_per, dtype=torch.long)
        rstart = torch.zeros(n_per, dtype=torch.long)
        rlen = torch.zeros(n_per, dtype=torch.long)
        for bi in range(n_per):
            txt, ap, _spans, cs, rs, rl, _m = gen_one(n, rng, tool, flip)
            assert len(txt) <= seq
            t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
            ids[bi, : len(t)] = t
            apos[bi] = ap
            cstart[bi] = cs
            rstart[bi] = rs
            rlen[bi] = rl
        ap, cs, rs, rl = (int(apos[0]), int(cstart[0]), int(rstart[0]), int(rlen[0]))
        assert bool((apos == ap).all()) and bool((rstart == rs).all()), "ragged offsets"
        assert bool((cstart == cs).all()), "ragged call offset"
        assert bool((rlen == rl).all()), "ragged reply length"
        ids = ids.to(DEV)
        gen = ids.clone()
        if tool:
            for j in range(cs, rs):
                gen[:, j] = forward(model, gen)[:, j - 1].argmax(-1)
        gen[:, rs: rs + rl] = ids[:, rs: rs + rl]
        gen[:, ap] = forward(model, gen)[:, ap - 1].argmax(-1)
        ok = gen[:, ap] == ids[:, ap]
        out[n] = float(ok.float().mean())
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--tool", type=int, default=1)
    ap.add_argument("--refflip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--out")
    ap.add_argument("--log")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.sample:
        rng = np.random.default_rng(a.seed)
        for n in range(1, a.kmax + 1):
            txt, ap_, spans, call, ret, rl, _m = gen_one(n, rng, a.tool, a.refflip)
            print("---", "n", n, "anspos", ap_, "spans", spans, "call", call, "ret", ret, "rl", rl)
            print(txt.decode("latin1"))
        return

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(a.seq)
    nparam = sum(p.numel() for p in model.parameters())

    def log(rec):
        print(json.dumps(rec), flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps(rec) + "\n")

    log({"stage": "init", "params": nparam, "tool": a.tool, "kmax": a.kmax,
         "lr": a.lr, "batch": a.batch, "steps": a.steps, "seed": a.seed})
    init = evaluate(model, a.kmax, a.seq, min(a.eval_n, 16), a.tool, 0.0)
    print("init acc", init, flush=True)
    flip = evaluate(model, a.kmax, a.seq, min(a.eval_n, 16), a.tool, a.refflip)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
    t0 = time.time()
    abytes = 0
    for step in range(1, a.steps + 1):
        ids, mask, _apos, rstart = gen_batch(a.batch, a.kmax, rng, a.seq, a.tool, 0.0)
        abytes += int(mask.sum())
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
            log({"stage": "train", "step": step, "loss": round(float(loss.detach()), 4),
                 "lr": lr, "answer_bytes": abytes, "elapsed_s": round(time.time() - t0, 1)})
        if step % a.eval_every == 0:
            acc = evaluate(model, a.kmax, a.seq, a.eval_n, a.tool, 0.0)
            acc_flip = evaluate(model, a.kmax, a.seq, a.eval_n, a.tool, a.refflip)
            log({"stage": "eval", "step": step, "acc": acc,
                 "mean": round(sum(acc.values()) / len(acc), 4),
                 "acc_flip": acc_flip,
                 "mean_flip": round(sum(acc_flip.values()) / len(acc_flip), 4)})
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    acc = evaluate(model, a.kmax, a.seq, a.eval_n, a.tool, 0.0)
    acc_flip = evaluate(model, a.kmax, a.seq, a.eval_n, a.tool, a.refflip)
    final = {"stage": "final", "acc": acc, "mean": round(sum(acc.values()) / len(acc), 4),
             "acc_flip": acc_flip,
             "mean_flip": round(sum(acc_flip.values()) / len(acc_flip), 4),
             "init": init, "params": nparam, "tool": a.tool, "kmax": a.kmax,
             "answer_bytes": abytes, "elapsed_s": round(time.time() - t0, 1)}
    log(final)
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "tile": 1024, "steps": a.steps, "acc": acc,
                    "tool": a.tool, "kmax": a.kmax}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
