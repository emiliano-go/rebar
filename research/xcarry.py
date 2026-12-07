"""Emitted thinking: the model writes the carry chain, then reads it back.

Why this exists. xthink.py's scratch block prints the *result digits* of each
column, so its "chain of thought" is the answer written twice: the arm trained
with `--scratch full` can score by copying, and did (report 68). That cannot
separate a serial computation from a copy. xwide.py fixed the geometry and
showed a fixed layout is solved at any chain length up to its width (report 70),
but it kept the intermediate state latent.

Here the written intermediate is the carry into each column, which is not part
of the answer:

    ADD 16
    A 4719382074619203     digits least significant first
    B 3826271845304827
    C 1000100010001000     carry *into* column i, written by the model in gen
    Q
    ANS 7535553819913020

Writing the carry converts each serial step from a ten-way decision (the result
digit) into a two-way one (does the column overflow), and makes the answer
column-local given the row. That is the smallest scratchpad that offloads a
serial chain instead of restating an answer.

Three arms, identical examples and identical scoring:
    none    no C row. The whole chain is latent. This is the baseline.
    given   the true C row is in the prompt. Positive control: every answer
            digit is now a function of its own column, so a failure here is not
            about carrying.
    gen     the model writes the C row itself, then answers from its own write.
            This is the emitted-thinking arm, and the only one a user can run.

The scoring case that matters is the flip. The carry row in context is inverted
(0<->1) before the answer is decoded, and the answer is scored against what the
corrupted row implies. A model that reads its own write follows the corruption;
one that recomputes from the operands stays correct. Both numbers are reported,
so "the model wrote a chain" and "the model used the chain it wrote" are separate
claims.

Reach is the cap on this mechanism, and the layout sets it. Every carry digit
sits (width + 7) bytes before the answer digit that uses it, the same for every
column, so a wider number is a longer reach requirement and nothing else: width
16 asks for 23 bytes, width 32 for 39. Our measured influence dies at 16-32
bytes (report 52), and section 80 found width 32 exact, which is what "reach
follows the trained distance" predicts for a fixed trained distance. The reach
question is therefore asked across widths, not across columns.

    REBAR_DEV=cpu python xcarry.py --check --width 16
    REBAR_DEV=cpu python xcarry.py --sample 3 --width 4
    python xcarry.py --width 16 --mode gen --steps 8000 --out ... --log ...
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
ZERO = ord("0")
ONE = ord("1")


def column_sums(a, b, width):
    """Carry into each column and the result digits, least significant first."""
    into, res, carry = [], [], 0
    for i in range(width):
        into.append(carry)
        t = int(a[i]) + int(b[i]) + carry
        res.append(t % 10)
        carry = t // 10
    return into, res, carry


def value(digits):
    return sum(int(d) * 10 ** i for i, d in enumerate(digits))


def gen_one(width, rng, mode):
    """One example. Returns (bytes, answer_pos, prompt_len, meta).

    prompt_len is the number of bytes the model is given. For `gen` everything
    from prompt_len on is written by the model, and answer_pos is still fixed
    because every written field has a fixed width.
    """
    # 1..9 in every column, so no column is a trivial 0+0 and carries are live
    a = rng.integers(1, 10, size=width).tolist()
    b = rng.integers(1, 10, size=width).tolist()
    return render(a, b, mode)


def render(a, b, mode):
    """The bytes for explicit operand digits, so a single column can be perturbed."""
    assert mode in ("none", "given", "gen"), mode
    width = len(a)
    assert len(b) == width
    into, res, carry_out = column_sums(a, b, width)

    assert value(a) + value(b) == value(res) + carry_out * 10 ** width, (a, b, res)
    assert all(c in (0, 1) for c in into)

    buf = bytearray(b"ADD %d\n" % width)
    buf += b"A " + bytes(DIGITS[d] for d in a) + b"\n"
    buf += b"B " + bytes(DIGITS[d] for d in b) + b"\n"
    crow = b"C " + bytes(DIGITS[d] for d in into) + b"\n"
    row = None
    if mode == "given":
        row = len(buf) + 2
        buf += crow
    prompt_len = len(buf)
    if mode == "gen":
        row = len(buf) + 2
        buf += crow
    buf += b"Q\nANS "
    apos = len(buf)
    buf += bytes(DIGITS[d] for d in res) + b"\n"

    meta = {"width": width, "mode": mode, "res": bytes(DIGITS[d] for d in res),
            "into": bytes(DIGITS[d] for d in into), "carry_out": carry_out,
            "prompt": prompt_len, "ans": apos, "row": row}
    return bytes(buf), apos, prompt_len, meta


def carry_gaps(width):
    """Distance in bytes from each written carry digit to its answer digit.

    The carry row and the answer row are printed in the same order and are the
    same length, so every carry digit sits the same distance from its use:
    `width + 7` bytes at the first column, and the same at the last. This was
    originally written `width + 7 - i`, which decremented and made the layout
    look like a distance gradient; section 80 measured the offsets in the
    rendered bytes and the distance is a constant. Nothing per column can be
    learned from index, so the reach question is asked across widths (4, 16,
    32), not across columns.
    """
    return [width + 7] * width


def make_batch(bs, width, mode, rng, seq):
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    for j in range(bs):
        txt, apos, plen, _meta = gen_one(width, rng, mode)
        assert len(txt) <= seq, (len(txt), seq, width)
        ids[j, : len(txt)] = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        start = plen if mode == "gen" else apos
        mask[j, start - 1: apos - 1 + width] = True
    return ids, mask


def operands(ids, width):
    """Read the two operand rows back out of a batch, as digit values."""
    body = len(b"ADD %d\n" % width)
    ia = body + 2
    ib = ia + width + 3
    a = (ids[:, ia: ia + width] - ZERO).long()
    b = (ids[:, ib: ib + width] - ZERO).long()
    return a, b


@torch.no_grad()
def decode(model, ids, first, last):
    """Feed the model its own bytes for positions [first, last)."""
    gen = ids.clone()
    for p in range(first, last):
        gen[:, p] = forward(model, gen)[:, p - 1].argmax(-1)
    return gen


@torch.no_grad()
def evaluate(model, width, mode, n_per, seq, seed=999):
    """Exact match and per-column accuracy, autoregressively, plus the flip test."""
    model.eval()
    rng = np.random.default_rng(seed)
    rows, aps, plens, rows_at = [], set(), set(), set()
    for _ in range(n_per):
        txt, apos, plen, meta = gen_one(width, rng, mode)
        rows.append(torch.frombuffer(bytearray(txt), dtype=torch.uint8).long())
        aps.add(apos)
        plens.add(plen)
        rows_at.add(-1 if meta["row"] is None else meta["row"])
    assert len(aps) == 1 and len(plens) == 1 and len(rows_at) == 1, (aps, plens, rows_at)
    apos, plen = aps.pop(), plens.pop()
    row = rows_at.pop()

    ids = torch.full((n_per, seq), PAD, dtype=torch.long)
    for j, t in enumerate(rows):
        ids[j, : len(t)] = t
    ids = ids.to(DEV)

    gen = decode(model, ids, plen if mode == "gen" else apos, apos + width)
    ok = gen[:, apos: apos + width] == ids[:, apos: apos + width]
    out = {"exact": float(ok.all(1).float().mean()),
           "col": [round(v, 4) for v in ok.float().mean(0).tolist()],
           "gaps": carry_gaps(width), "flip": None,
           "row_exact": None, "row_col": None, "destroy": None}

    if mode == "gen" and row >= 0:
        # In `gen` the row above the answer is the model's own write, so `exact`
        # is a conjunction: it can only be 1.0 if the write and the read both
        # worked, and a low value cannot say which failed. Score the write
        # separately, against the carry the operands actually imply.
        wrote = gen[:, row: row + width] == ids[:, row: row + width]
        out["row_exact"] = float(wrote.all(1).float().mean())
        out["row_col"] = [round(v, 4) for v in wrote.float().mean(0).tolist()]

    if row >= 0:
        # Destruction, not inversion. Section 79 measured the flip on the same
        # layout: an inverted row puts 62% of columns in a third state that is
        # neither the truth nor the row's implication, so flip-exact 0.0 is
        # compatible with reading the row and with ignoring it. Digits 2..9
        # cannot be a carry, so they remove the row's information instead of
        # contradicting it.
        #
        # This control is clean only on `given`, where it overwrites the true
        # row: the drop from 1.000 to ~0.138 is attributable to the row being
        # read. On `gen` the row in context is the model's own write, so if the
        # write is already wrong the overwrite destroys nothing and the result
        # is uninformative. There `row_exact` is the attribution: write correct
        # and answer correct means both steps worked, write correct and answer
        # wrong means the read failed, write wrong means nothing downstream is
        # measurable yet. Note also that `flip` returns n = 0 on `gen` whenever
        # the write is not a clean 0/1 row, which is exactly the case where a
        # corruption control is most wanted.
        ctx = gen.clone()
        noise = np.random.default_rng(7).integers(2, 10, size=(n_per, width))
        ctx[:, row: row + width] = torch.from_numpy(noise).to(DEV).long() + ZERO
        hit = decode(model, ctx, apos, apos + width)[:, apos: apos + width] \
            == ids[:, apos: apos + width]
        out["destroy"] = {"exact": float(hit.all(1).float().mean()),
                          "col": [round(v, 4) for v in hit.float().mean(0).tolist()]}

    if row >= 0:
        # invert the carry row that is now in context, keeping only the examples
        # whose row is a clean 0/1 write
        ctx = gen.clone()
        written = ctx[:, row: row + width].clone()
        clean = ((written == ZERO) | (written == ONE)).all(1)
        ctx[:, row: row + width] = torch.where(
            written == ZERO, torch.full_like(written, ONE),
            torch.where(written == ONE, torch.full_like(written, ZERO), written))
        keep = clean.nonzero().flatten()
        if keep.numel():
            sub = ctx[keep]
            a_d, b_d = operands(sub, width)
            c_d = (sub[:, row: row + width] != ZERO).long()
            implied = (a_d + b_d + c_d) % 10
            got = decode(model, sub, apos, apos + width)[:, apos: apos + width] - ZERO
            hit = got == implied
            out["flip"] = {"n": int(keep.numel()),
                           "exact": float(hit.all(1).float().mean()),
                           "col": [round(v, 4) for v in hit.float().mean(0).tolist()]}
        else:
            out["flip"] = {"n": 0, "exact": None, "col": None}
    model.train()
    return out


def check_layout(widths=(4, 16, 32)):
    """Every invariant the design rests on, checked against the generator."""
    ok = True

    def say(name, cond, detail=""):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else "  " + str(detail)),
              flush=True)
        ok = ok and bool(cond)

    rng = np.random.default_rng(0)
    for width in widths:
        for mode in ("none", "given", "gen"):
            lens, aps, plens, gaps_a, gaps_c = set(), set(), set(), set(), set()
            row_at = set()
            for _ in range(20):
                txt, apos, plen, meta = gen_one(width, rng, mode)
                lens.add(len(txt))
                aps.add(apos)
                plens.add(plen)
                gaps_a.add(apos - (txt.index(b"A ") + 2))
                if meta["row"] is not None:
                    gaps_c.add(apos - meta["row"])
                    row_at.add(txt.index(b"C ") + 2 == meta["row"])
            say("%d %s: the recorded row offset is where the C line starts"
                % (width, mode), row_at <= {True}, row_at)
            say("%d %s: one length, one answer position, one prompt length" % (width, mode),
                len(lens) == 1 and len(aps) == 1 and len(plens) == 1, (lens, aps, plens))
            say("%d %s: the operand-to-answer gap is constant" % (width, mode),
                len(gaps_a) == 1, gaps_a)
            if mode != "none":
                say("%d %s: the carry-to-answer gap is constant" % (width, mode),
                    len(gaps_c) == 1, gaps_c)
                say("%d %s: that gap is width+7 and carry_gaps agrees" % (width, mode),
                    gaps_c == {width + 7} and set(carry_gaps(width)) == {width + 7},
                    (gaps_c, carry_gaps(width)[:3]))

        for mode in ("none", "given", "gen"):
            txt, apos, plen, _m = gen_one(width, np.random.default_rng(1), mode)
            lines = txt.decode("latin1").splitlines()
            a = [int(c) for c in lines[1][2:]]
            b = [int(c) for c in lines[2][2:]]
            into, res, _co = column_sums(a, b, width)
            ans_line = lines[-1]
            say("%d %s: the answer line is the true sum" % (width, mode),
                [int(ch) for ch in ans_line[4:]] == res, (ans_line, res))
            if mode != "none":
                c = [int(ch) for ch in lines[3][2:]]
                say("%d %s: the written row is the carry chain of A and B" % (width, mode),
                    c == into, (c, into))
                say("%d %s: carries are binary, so the row is not an answer" % (width, mode),
                    set(c) <= {0, 1}, set(c))
                copy_hit = sum(1 for i in range(width) if c[i] == res[i])
                say("%d %s: reading the row as the answer is wrong on most columns"
                    % (width, mode), copy_hit <= width // 2, (copy_hit, width))
            say("%d %s: the answer needs the carry (a+b without it differs somewhere)"
                % (width, mode),
                any((a[i] + b[i]) % 10 != res[i] for i in range(width)))

    print("\nlayout invariants ok" if ok else "\nLAYOUT CHECK FAILED", flush=True)
    return ok


def check_dependency(widths=(4, 6)):
    """The depth claim, checked by perturbing one operand digit at a time.

    Without the row, answer digit i is a function of the whole prefix a[0..i],
    b[0..i]: that is the serial chain this corpus claims to have. With the row
    printed, the digit of column i follows from (a[i], b[i], row[i]) alone, which
    is what makes the row a usable intermediate state rather than a restated
    answer. Neither layout may read a *later* operand digit.

    The row is held fixed while a digit is perturbed, because a row that is
    recomputed from the perturbation is a different example. Holding it fixed is
    also the case the flip test measures: operands and row that disagree.
    """
    ok = True

    def say(name, cond, detail=""):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else "  " + str(detail)),
              flush=True)
        ok = ok and bool(cond)

    def implied(a, b, row):
        """The digit each column implies, given a printed carry row."""
        return [(a[i] + b[i] + row[i]) % 10 for i in range(len(a))]

    for width in widths:
        rng = np.random.default_rng(3)
        future, live, local_bad, row_bad = 0, 0, [], []
        for _ in range(60):
            a = rng.integers(1, 10, size=width).tolist()
            b = rng.integers(1, 10, size=width).tolist()
            into, res, carry_out = column_sums(a, b, width)
            for j in range(width):
                a2 = list(a)
                a2[j] = 1 + (a[j] % 9)          # a different digit, still 1..9
                _i2, res2, _c2 = column_sums(a2, b, width)
                for i in range(width):
                    if j > i:
                        future += res2[i] != res[i]
                    elif j < i:
                        live += res2[i] != res[i]
            # a fixed row plus one column decides that column, and only it
            base = implied(a, b, into)
            if base != res:
                row_bad.append((width, base, res))
            for j in range(width):
                a2 = list(a)
                a2[j] = 1 + (a[j] % 9)
                moved = [k for k in range(width) if implied(a2, b, into)[k] != base[k]]
                if moved != [j]:
                    local_bad.append((width, j, moved))
        say("%d: no answer digit reads a later operand digit" % width, future == 0, future)
        say("%d: earlier operand digits do move later answer digits" % width, live > 0, live)
        say("%d: a fixed row plus its own column decides every column" % width,
            not local_bad, local_bad[:3])
        say("%d: the printed row reproduces the answer it explains" % width,
            not row_bad, row_bad[:1])

        # an off-by-one row is a different corpus, so the check above can see it
        a = rng.integers(1, 10, size=width).tolist()
        b = rng.integers(1, 10, size=width).tolist()
        into, res, carry_out = column_sums(a, b, width)
        shifted = into[1:] + [carry_out]
        say("%d: the carry-out row is not the carry-in row" % width, shifted != into)
        say("%d: reading the shifted row gives the wrong answer" % width,
            implied(a, b, shifted) != res)

        # the row really is where the offset says it is
        txt, apos, _plen, meta = render(a, b, "given")
        say("%d: the recorded row offset points at the carry digits" % width,
            txt[meta["row"]: meta["row"] + width] == meta["into"]
            and txt[apos: apos + width] == meta["res"])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--mode", default="gen", choices=["none", "given", "gen"])
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--log")
    a = ap.parse_args()

    if a.check:
        sys.exit(0 if (check_layout() and check_dependency()) else 1)
    if a.sample:
        rng = np.random.default_rng(a.seed)
        for _ in range(a.sample):
            txt, apos, plen, meta = gen_one(a.width, rng, a.mode)
            print("---", meta, "len", len(txt), "prompt", plen, "anspos", apos)
            print(txt.decode("latin1"))
        return

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(a.seq)
    nparam = sum(p.numel() for p in model.parameters())
    print("params %d width=%d mode=%s seq=%d gap=%d"
          % (nparam, a.width, a.mode, a.seq, carry_gaps(a.width)[0]), flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps({"stage": "init", "params": nparam, "width": a.width,
                                "mode": a.mode, "steps": a.steps, "batch": a.batch,
                                "seq": a.seq, "lr": a.lr}) + "\n")

    base = evaluate(model, a.width, a.mode, a.eval_n, a.seq)
    print("init exact %.4f" % base["exact"], flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
    t0 = time.time()
    tok = 0
    for step in range(1, a.steps + 1):
        ids, mask = make_batch(a.batch, a.width, a.mode, rng, a.seq)
        ids, mask = ids.to(DEV), mask.to(DEV)
        tok += int(mask.sum())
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
                   "lr": lr, "supervised_bytes": tok,
                   "elapsed_s": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if step % a.eval_every == 0:
            ev = evaluate(model, a.width, a.mode, a.eval_n, a.seq)
            print(json.dumps({"stage": "eval", "step": step, "exact": ev["exact"],
                              "col": ev["col"]}), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps({"stage": "eval", "step": step, **ev}) + "\n")
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    ev = evaluate(model, a.width, a.mode, a.eval_n * 2, a.seq)
    rec = {"stage": "final", "width": a.width, "mode": a.mode, "params": nparam,
           "exact": ev["exact"], "col": ev["col"], "flip": ev["flip"],
           "row_exact": ev["row_exact"], "row_col": ev["row_col"],
           "destroy": ev["destroy"],
           "gaps": ev["gaps"], "init": base["exact"], "supervised_bytes": tok,
           "elapsed_s": round(time.time() - t0, 1)}
    print(json.dumps(rec), flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "tile": 1024, "width": a.width, "mode": a.mode,
                    "exact": ev["exact"], "col": ev["col"]}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
