#!/usr/bin/env python3
"""Fixed-width addition: chain length varies, geometry cannot.

Why this exists. Section 68 trained addition at `n <= 4` and scored 1.000 there,
then exactly 0.000 at `n = 5..8` with the first column at chance. That result
cannot tell a carry-chain limit from a format change, because widening the
problem also moves the answer position (26 -> 28 -> 34) and lengthens both
operand lines. xthink.py's layout makes width and geometry the same axis.

Here the width is fixed and the *number of significant columns* varies instead:

    ADD 8
    A 47000000     sig 3: only columns 0..2 are nonzero
    B 05200000
    Q
    ANS 52200000

Every example is the same number of bytes whatever `sig` is, so operand offsets
and the answer position never move. The only thing that changes is how many
columns have to be carried, which is exactly the variable the earlier result
could not isolate. Digits beyond `sig` are zero, and a zero column is trivial
(0+0+carry), so a model that has the rule scores every column; one that has
memorised a fixed column count falls off as `sig` grows.

Scored greedily and autoregressively: the model writes its own digits and eats
them, because section 68 showed teacher-forcing the answer prefix flatters a
column-by-column task. Reported per `sig` and per column, so a failure shows
which column broke.

    python xwide.py --check                  # layout invariants, no training
    python xwide.py --sample 3               # eyeball the bytes
    python xwide.py --steps 6000 --sig rand --out ... --log ...
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from xthink import DEV, PAD, VOCAB, build, forward  # noqa: E402

DIGITS = b"0123456789"


def gen_one(width, sig, rng, carry_row=False):
    """LSB-first digits, `sig` nonzero columns, fixed total width.

    The printed answer is the low `width` digits; a carry out of the top column
    is dropped, which is a well-defined task and keeps every example the same
    number of bytes.

    `carry_row` prints the true carry into each column on a `C` line before the
    question. Every answer digit then follows from column `i` alone, so the task
    is a lookup and not a serial chain: it is the positive control for the arms
    without the row. If a model fails at high `sig` even with the carries
    written out, the failure is not about carrying.
    """
    assert 1 <= sig <= width, (sig, width)
    # digits 1..9 inside the significant span, so `sig` bounds the carry chain
    # rather than leaving columns that happen to be 0+0 and trivial
    a = rng.integers(1, 10, size=sig).tolist() + [0] * (width - sig)
    b = rng.integers(1, 10, size=sig).tolist() + [0] * (width - sig)
    res, into, carry = [], [], 0
    for i in range(width):
        into.append(carry)
        t = a[i] + b[i] + carry
        res.append(t % 10)
        carry = t // 10

    av = sum(d * 10 ** i for i, d in enumerate(a))
    bv = sum(d * 10 ** i for i, d in enumerate(b))
    rv = sum(d * 10 ** i for i, d in enumerate(res))
    assert av + bv == rv + carry * 10 ** width, ("oracle mismatch", a, b, res, carry)

    buf = bytearray(b"ADD %d\n" % width)
    buf += b"A " + bytes(DIGITS[d] for d in a) + b"\n"
    buf += b"B " + bytes(DIGITS[d] for d in b) + b"\n"
    if carry_row:
        # the row is sufficient on its own: column i of the answer is a function
        # of (a[i], b[i], into[i]) and nothing else
        assert [((a[i] + b[i] + into[i]) % 10) for i in range(width)] == res
        buf += b"C " + bytes(DIGITS[d] for d in into) + b"\n"
    buf += b"Q\nANS "
    apos = len(buf)
    buf += bytes(DIGITS[d] for d in res) + b"\n"
    return bytes(buf), apos, {"width": width, "sig": sig, "res": bytes(
        DIGITS[d] for d in res), "carry": carry}


def draw(width, sig_mode, rng, carry_row=False):
    sig = width if sig_mode == "max" else int(rng.integers(1, width + 1))
    return gen_one(width, sig, rng, carry_row)


def make_batch(bs, width, sig_mode, rng, seq, carry_row=False):
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    sigs = []
    for b in range(bs):
        txt, apos, meta = draw(width, sig_mode, rng, carry_row)
        assert len(txt) <= seq, (len(txt), seq)
        ids[b, : len(txt)] = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        mask[b, apos - 1: apos - 1 + width] = True
        sigs.append(meta["sig"])
    return ids, mask, sigs


@torch.no_grad()
def evaluate(model, width, sig_mode, n_per, seed=999, carry_row=False):
    """Per-sig exact match and per-column accuracy, autoregressively."""
    model.eval()
    rng = np.random.default_rng(seed)
    out = {}
    for sig in range(1, width + 1):
        ids_rows, apos = [], None
        for _ in range(n_per):
            txt, ap, _meta = gen_one(width, sig, rng, carry_row)
            ids_rows.append(torch.frombuffer(bytearray(txt), dtype=torch.uint8).long())
            apos = ap
        assert len({len(t) for t in ids_rows}) == 1, "ragged examples"
        span = max(len(t) for t in ids_rows)
        ids = torch.full((len(ids_rows), span), PAD, dtype=torch.long)
        for b, t in enumerate(ids_rows):
            ids[b, : len(t)] = t
        ids = ids.to(DEV)
        gen = ids.clone()
        ok = torch.zeros(ids.shape[0], width, dtype=torch.bool, device=ids.device)
        for j in range(width):
            pred = forward(model, gen)[:, apos + j - 1].argmax(-1)
            ok[:, j] = pred == ids[:, apos + j]
            gen[:, apos + j] = pred
        out[sig] = {"exact": float(ok.all(1).float().mean()),
                    "col": [round(v, 4) for v in ok.float().mean(0).tolist()]}
    model.train()
    return out


def check_layout(width=8):
    """Every invariant the design rests on, checked against the generator."""
    ok = True

    def say(name, cond, detail=""):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else "  " + str(detail)))
        ok = ok and bool(cond)

    rng = np.random.default_rng(0)
    for carry in (0, 1):
        lens, aps, gaps = set(), set(), set()
        for sig in range(1, width + 1):
            for _ in range(20):
                txt, apos, meta = gen_one(width, sig, rng, bool(carry))
                lens.add(len(txt))
                aps.add(apos)
                gaps.add(apos - (txt.index(b"A ") + 2))
                assert txt.count(b"\n") == 5 + carry, txt
            say("carry %d sig %d: oracle sum is exact" % (carry, sig), True)
        say("carry %d: every example is the same length regardless of sig" % carry,
            len(lens) == 1, lens)
        say("carry %d: the answer position never moves" % carry, len(aps) == 1, aps)
        say("carry %d: the operand-to-answer gap never moves" % carry,
            len(gaps) == 1, gaps)

        txt, _ap, _m = gen_one(width, width, rng, bool(carry))
        say("carry %d: a full-width example prints width digits per line" % carry,
            len(txt.splitlines()[1]) == width + 2, txt.splitlines()[1])
        zeros = [gen_one(width, 1, np.random.default_rng(i), bool(carry))[0] for i in range(5)]
        say("carry %d: sig 1 still prints the same number of bytes" % carry,
            len({len(z) for z in zeros}) == 1, [len(z) for z in zeros])
        say("carry %d: high columns are zero digits, not spaces" % carry,
            all(z.splitlines()[1][2 + 1:].isdigit() for z in zeros))

        if carry:
            # the printed row really is the carry chain of the two operand lines
            bad = []
            for sig in range(1, width + 1):
                txt, _ap, _m = gen_one(width, sig, np.random.default_rng(sig), True)
                lines = txt.decode("latin1").splitlines()
                a = [int(c) for c in lines[1][2:]]
                b = [int(c) for c in lines[2][2:]]
                c = [int(ch) for ch in lines[3][2:]]
                want, k = [], 0
                for i in range(width):
                    want.append(k)
                    k = (a[i] + b[i] + k) // 10
                if c != want:
                    bad.append((sig, c, want))
            say("carry 1: the C line equals the carry chain of A and B", not bad, bad[:2])

    # the earlier layout, for contrast: width moved the answer position
    from xthink import gen_one as nar
    positions = [nar(n, np.random.default_rng(1), "none", 0, False)[1] for n in (4, 5, 8)]
    say("the xthink layout did move it with width (the confound)",
        len(set(positions)) == 3, positions)
    print("\nlayout invariants ok" if ok else "\nLAYOUT CHECK FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--sig", default="rand", choices=["rand", "max"])
    ap.add_argument("--carry", type=int, default=0,
                    help="1 prints the true carry into each column before Q (positive control)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--log")
    a = ap.parse_args()

    if a.check:
        sys.exit(0 if check_layout(a.width) else 1)
    if a.sample:
        rng = np.random.default_rng(a.seed)
        for _ in range(a.sample):
            txt, apos, meta = draw(a.width, a.sig, rng, a.carry)
            print("---", meta, "len", len(txt), "anspos", apos)
            print(txt.decode("latin1"))
        return

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(a.seq)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params {nparam} width={a.width} sig={a.sig} carry={a.carry} seq={a.seq}", flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps({"stage": "init", "params": nparam, "width": a.width,
                                "sig": a.sig, "carry": a.carry, "steps": a.steps,
                                "batch": a.batch, "seq": a.seq, "lr": a.lr}) + "\n")

    base = evaluate(model, a.width, a.sig, a.eval_n, carry_row=a.carry)
    print("init exact", {k: round(v["exact"], 3) for k, v in base.items()}, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ids, mask, _sigs = make_batch(a.batch, a.width, a.sig, rng, a.seq, a.carry)
        ids, mask = ids.to(DEV), mask.to(DEV)
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        lg = forward(model, ids)
        tgt = ids[:, 1:].contiguous()
        loss = F.cross_entropy(lg[:, :-1].contiguous().view(-1, VOCAB), tgt.view(-1),
                               reduction="none")[mask[:, :-1].contiguous().view(-1)].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            rec = {"stage": "train", "step": step, "loss": round(float(loss), 4),
                   "lr": lr, "elapsed_s": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if step % a.eval_every == 0:
            ev = evaluate(model, a.width, a.sig, a.eval_n, carry_row=a.carry)
            rec = {"stage": "eval", "step": step, "per_sig": ev,
                   "mean_exact": sum(v["exact"] for v in ev.values()) / len(ev)}
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    ev = evaluate(model, a.width, a.sig, a.eval_n * 2, carry_row=a.carry)
    rec = {"stage": "final", "per_sig": ev, "init": base,
           "mean_exact": sum(v["exact"] for v in ev.values()) / len(ev),
           "params": nparam, "width": a.width, "sig": a.sig, "carry": a.carry,
           "elapsed_s": round(time.time() - t0, 1)}
    print(json.dumps(rec), flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256,
                    "layers": 8, "heads": 8, "tile": 1024, "width": a.width,
                    "sig": a.sig, "carry": a.carry, "per_sig": ev}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
