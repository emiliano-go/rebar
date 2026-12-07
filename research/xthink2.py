"""Thinking scored as depth: does more serial compute at fixed weights solve a
deeper problem?

Report §84 said "thinking" was never scored as thinking. A loop fixed at ten
passes, supervising only the final answer, with no compute-matched control,
measures compute. The definition that cannot move is this: with every parameter
frozen, does accuracy rise as the number of serial passes rises, and by more
than a static arm given the same FLOPs?

Corpus: two tasks, one depth knob each.

    hops (default)  Apply one table k times to a symbol. The whole table is 12
                    bytes in the prompt, so the task fits inside the 16-32 byte
                    reach the model actually has (report §52) and difficulty is
                    depth alone: k chained lookups, no copy shortcut, and the
                    answer is re-derived by a second loop before use.

        HOP 3
        X 7
        T 3415062817ab      T[i] is the image of i
        Q
        ANS 1

                    A one-pass model must simulate k lookups inside one forward.
                    A k-pass model needs one lookup per pass, so accuracy should
                    form a diagonal in (k, passes) -- and a broken diagonal is
                    the falsifier, not a tuning problem.

    add             The carry chain from xthink.py: column i+1 cannot be read
                    until the carry out of column i is known, so depth = n. The
                    generator and its oracle assertion are imported, not copied.

Arms, all scored identically (greedy exact match, per depth, per pass count):

    static    n_passes 1 always. The control every thinking claim needs: same
              data, same steps, same parameters, one pass.
    recur     n_passes sampled from {1,2,4} per step, then scored at 1,2,4,8 on
              one checkpoint. Depth randomisation is the literature's ingredient
              (S8/S16): a stack trained at a single fixed depth cannot be run
              deeper, and cannot be run at its own depth without relearning.
    pause     k filler positions before the question, k sampled from {0,1,2,4}.
              The cheap form: serial compute without reapplying the stack, paid
              for in sequence positions instead of in passes.
    latent    K continuous thoughts (Coconut): the hidden state at the end of the
              prefix is projected and written into the input embedding of a
              placeholder position, so no vocabulary entry is emitted. Needs
              v6.forward(emb_override=...); the projection is zero-initialised,
              so K>0 begins bit-identical to K=0 and can only move by learning.

FLOP ledger: every record carries fpasses, forward applications per example, so a
recur arm at 4 passes is compared with a static arm trained for 4x the steps
rather than with one that was not.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from v6 import Rebar6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402
from xthink import gen_one as add_one  # noqa: E402

DEV = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
VOCAB = 260
PAD = 257
NSYM = 12
SYM = b"0123456789ab"
FILL = b"~"


def hops_one(k, rng, given=0, emit=False):
    """One k-hop table application. Returns (bytes, answer_pos, pause_pos, meta).

    The table is a random derangement over NSYM symbols: no structure to exploit,
    and no fixed point, so no hop can be skipped.
    """
    for _attempt in range(200):
        f = rng.permutation(NSYM)
        while bool((f == np.arange(NSYM)).any()):
            f = rng.permutation(NSYM)
        # a single-byte start keeps every offset fixed for a fixed k, so the eval
        # can read one answer position for the whole batch, not per example
        x0 = int(rng.integers(0, 10))
        chain = [x0]
        for _ in range(k):
            chain.append(int(f[chain[-1]]))
        # a cycle can land back on x0, and then the answer is in the prompt
        if k == 0 or chain[-1] != x0:
            break
    else:
        raise RuntimeError(f"no non-copyable table for k={k}")
    v = x0  # independent re-derivation of the answer
    for _ in range(k):
        v = int(f[v])
    assert v == chain[-1], (chain, v)

    buf = bytearray(b"HOP %d\nX %d\nT " % (k, x0))
    buf += bytes(SYM[i] for i in f)
    buf += b"\n"
    if given:
        buf += b"S %d\n" % given
        for j in range(1, given + 1):
            buf += bytes([SYM[chain[j]]]) + b"\n"
    pause_pos = len(buf)
    buf += b"Q\nANS "
    answer_pos = len(buf)
    if emit:
        # the answer region is the whole chain, so the model has to write each
        # hop and read its own bytes back to reach the next one
        buf += bytes(SYM[c] for c in chain[1:]) + b"\n"
    else:
        buf += bytes([SYM[v]]) + b"\n"
    return bytes(buf), answer_pos, pause_pos, {"k": k, "given": given,
                                               "ans": bytes([SYM[v]]),
                                               "n": k if emit else 1}


def example(task, kmax, rng, given, pause, fade=None):
    """Bytes, answer_pos, pause_pos, answer_len, depth for one example.

    Fillers go immediately before the question, so the pause arm and the latent
    arm use the same positions and differ only in what fills them.
    """
    if task in ("hops", "hops_emit"):
        k = int(rng.integers(1, kmax + 1))
        g = max(0, k - fade) if fade is not None else min(given, k)
        txt, ap, pp, meta = hops_one(k, rng, g, task == "hops_emit")
        if pause:
            txt = txt[:pp] + FILL * pause + txt[pp:]
            ap += pause
        return txt, ap, pp, meta["n"], k
    n = int(rng.integers(1, kmax + 1))
    txt, ap, _s0, _meta = add_one(n, rng, "none", 0, False)
    pp = ap - len(b"Q\nANS ")
    if pause:
        txt = txt[:pp] + FILL * pause + txt[pp:]
        ap += pause
    return txt, ap, pp, n, n


def gen_batch(bs, kmax, rng, seq, task, given, pause, fade=None):
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    apos = torch.zeros(bs, dtype=torch.long)
    ppos = torch.zeros(bs, dtype=torch.long)
    nan = torch.zeros(bs, dtype=torch.long)
    dep = torch.zeros(bs, dtype=torch.long)
    for b in range(bs):
        txt, ap, pp, n, d = example(task, kmax, rng, given, pause, fade)
        assert len(txt) <= seq, f"example {len(txt)} > seq {seq} ({task} depth {d})"
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[b, : len(t)] = t
        # logits at p predict byte p+1, so the n answer bytes are read from the
        # n positions before them
        mask[b, ap - 1: ap - 1 + n] = True
        apos[b], ppos[b], nan[b], dep[b] = ap, pp, n, d
    return ids, mask, apos, ppos, nan, dep


def build(task, seq, arm, d=256, layers=8):
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES["lean"])
    model = Rebar6(d=d, layers=layers, heads=d // 32, tile=1024, **kw).to(DEV)
    model.n_passes = 1
    if arm == "latent":
        proj = nn.Linear(d, d)
        nn.init.zeros_(proj.weight)
        nn.init.zeros_(proj.bias)
        model.latent_proj = proj.to(DEV)
    return model


def load_ckpt(path, seq=128):
    """A checkpoint and a model built to match it.

    The layer count is counted off the state dict rather than trusted from the
    metadata: an early save wrote a fixed 8, so a 16-layer checkpoint claims to
    have 8 and will not load.
    """
    ck = torch.load(path, map_location=DEV)
    nblk = 1 + max(int(k.split(".")[1]) for k in ck["model"]
                   if k.startswith("blocks."))
    model = build(ck["task"], seq, ck["arm"], d=ck.get("d", 256),
                  layers=nblk)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def nparams(model):
    return sum(p.numel() for p in model.parameters())


def logits_of(model, ids, emb=None):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=None, emb_override=emb)
    lg = out[0] if isinstance(out, tuple) else out
    return lg.float()


_HOOK = {"fn": None}


def hidden_tap(model):
    """Capture the pre-norm final hidden state of the last tile."""
    st = {}

    def hook(_m, inputs, _out):
        st["h"] = inputs[0]

    _HOOK["fn"] = model.norm.register_forward_hook(hook)
    return st


def run_latent(model, ids, ppos, plen, tap):
    """K continuous thoughts at positions ppos..ppos+plen-1. Returns (logits, fpasses).

    Thought 1 is projected from the last prefix position, thought j+1 from the
    position just filled, so each thought depends on the one before it and the
    gradient reaches every pass. plen=0 is one ordinary forward, which is why the
    arm can be compared with static at that setting.
    """
    if plen == 0:
        return logits_of(model, ids), 1
    e = model.emb(ids)
    for j in range(plen):
        n = ppos + j
        logits_of(model, ids[:, :n], e[:, :n])
        thought = model.latent_proj(tap["h"][:, -1:])
        e = torch.cat([e[:, :n], thought, e[:, n + 1:]], dim=1)
    return logits_of(model, ids, e), plen + 1


def recur_pass_logits(model, ids, passes):
    """Logits from every pass, last one included.

    Deep supervision: with the answer scored at each pass, the arm is trained to
    answer whenever it stops, which is the recipe the literature uses for a loop
    that must be useful at more than its trained depth. The per-pass hidden state
    is the last block's output, so no model change is needed.
    """
    hs = []

    def post(_m, _inputs, output):
        hs.append(output[0] if isinstance(output, tuple) else output)

    handle = model.blocks[-1].register_forward_hook(post)
    model.n_passes = passes
    lg = logits_of(model, ids)
    handle.remove()
    model.n_passes = 1
    if len(hs) != passes:
        raise RuntimeError(f"expected {passes} pass states, captured {len(hs)}")
    return [lg] + [F.linear(model.norm(h), model.emb.weight).float() for h in hs[:-1]]


def masked_ce(lg, ids, mask):
    tgt = ids[:, 1:].contiguous()
    return F.cross_entropy(lg[:, :-1].contiguous().view(-1, VOCAB), tgt.view(-1),
                           reduction="none")[mask[:, :-1].contiguous().view(-1)].mean()


def stage_passes(step, arm):
    """Depth curriculum: one pass first, so the format is learned before depth is
    demanded; then wider. Sampling replaces a fixed depth, which is the point."""
    if arm == "recur":
        if step < 1500:
            return [1]
        if step < 3500:
            return [1, 2]
        return [1, 2, 4]
    if arm == "pause":
        if step < 1500:
            return [0]
        if step < 3500:
            return [0, 1, 2]
        return [0, 1, 2, 4]
    if arm == "latent":
        if step < 1500:
            return [0]
        if step < 3500:
            return [0, 1]
        return [0, 1, 2]
    return [0]


@torch.no_grad()
def evaluate(model, arm, task, kmax, seq, n_per, given, levels, seed=999):
    """exact = {level: {depth: acc}} on freshly generated examples."""
    model.eval()
    rng = np.random.default_rng(seed)
    tap = hidden_tap(model) if arm == "latent" else None
    out = {}
    for lev in levels:
        per = {}
        for d in range(1, kmax + 1):
            ids = torch.full((n_per, seq), PAD, dtype=torch.long)
            apos = torch.zeros(n_per, dtype=torch.long)
            ppos = torch.zeros(n_per, dtype=torch.long)
            ok_n = 0
            for b in range(n_per):
                txt, ap, pp, n, _d = example_fixed(task, d, rng, given, lev, arm)
                assert len(txt) <= seq, f"eval example {len(txt)} > seq {seq}"
                t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
                ids[b, : len(t)] = t
                apos[b], ppos[b] = ap, pp
                ok_n = n
            ids = ids.to(DEV)
            ap, pp = int(apos[0]), int(ppos[0])
            assert bool((apos == ap).all()), "ragged answer offsets"
            def fwd(g):
                if arm == "latent":
                    return run_latent(model, g, pp, lev, tap)[0]
                return logits_of(model, g)  # static, pause, recur

            model.n_passes = lev if arm == "recur" else 1
            gen = ids.clone()
            ar = torch.arange(n_per, device=DEV)
            for j in range(ok_n):
                # the forward is re-run per byte, so answer byte j conditions on
                # the bytes already emitted. Without this every byte is scored
                # against the gold prefix and a written-out answer is free.
                lg = fwd(gen)
                gen[ar, ap + j] = lg[ar, ap + j - 1].argmax(-1)
            hit = (gen[:, ap: ap + ok_n] == ids[:, ap: ap + ok_n]).all(1)
            per[d] = round(float(hit.float().mean()), 4)
        out[lev] = per
    model.n_passes = 1
    if tap is not None:
        _HOOK["fn"].remove()
    return out


def example_fixed(task, depth, rng, given, lev, arm):
    """One example at a fixed depth, with `lev` passes/fillers/thoughts.

    For pause the level is the filler count in the bytes; for latent the fillers
    are placeholders that the forward overwrites; for recur the bytes carry none.
    """
    fill = lev if arm in ("pause", "latent") else 0
    if task in ("hops", "hops_emit"):
        g = min(given, depth)
        txt, ap, pp, meta = hops_one(depth, rng, g, task == "hops_emit")
        if fill:
            txt = txt[:pp] + FILL * fill + txt[pp:]
            ap += fill
        return txt, ap, pp, meta["n"], depth
    txt, ap, _s0, _meta = add_one(depth, rng, "none", 0, False)
    pp = ap - len(b"Q\nANS ")
    if fill:
        txt = txt[:pp] + FILL * fill + txt[pp:]
        ap += fill
    return txt, ap, pp, depth, depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hops",
                    choices=["hops", "add", "hops_emit"])
    ap.add_argument("--arm", default="static",
                    choices=["static", "recur", "pause", "latent"])
    ap.add_argument("--layers", type=int, default=8,
                    help="sequential depth; one composition step per layer is "
                         "the ceiling the hops arms are measuring")
    ap.add_argument("--given", type=int, default=0)
    ap.add_argument("--eval_levels", default="")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_floor", type=float, default=0.0,
                    help="fraction of --lr kept when the cosine reaches the "
                         "end; 0 decays to nothing, 0.3 keeps a third alive "
                         "so the stages that widen the task can still learn")
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--ksched", default="",
                    help="training depth allowed per stage, e.g. 1,2,4; empty "
                         "means constant --kmax. Eval always covers 1..--kmax")
    ap.add_argument("--fade", default="",
                    help="hint fade per stage, in reads the model must do "
                         "itself, e.g. 0,1,2,9; empty means constant --given. "
                         "Eval always runs at given=0")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--deep_sup", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log")
    ap.add_argument("--out")
    a = ap.parse_args()

    levels = ([int(v) for v in a.eval_levels.split(",")] if a.eval_levels
              else {"static": [1], "recur": [1, 2, 4, 8],
                    "pause": [0, 1, 2, 4, 8],
                    "latent": [0, 1, 2, 4]}[a.arm])

    ksched = [int(v) for v in a.ksched.split(",")] if a.ksched else []
    fade = [int(v) for v in a.fade.split(",")] if a.fade else []

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(a.task, a.seq, a.arm, layers=a.layers)
    p = nparams(model)
    print(f"params {p} task={a.task} arm={a.arm} kmax={a.kmax} "
          f"levels={levels} seq={a.seq}", flush=True)

    def rec(obj, stage_key=None):
        print(json.dumps(obj), flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps(obj) + "\n")

    rec({"stage": "init", "params": p, "task": a.task, "arm": a.arm,
         "kmax": a.kmax, "seq": a.seq, "lr": a.lr, "batch": a.batch,
         "steps": a.steps, "given": a.given, "levels": levels,
         "deep_sup": a.deep_sup, "ksched": ksched, "fade": fade})

    base = evaluate(model, a.arm, a.task, a.kmax, a.seq, a.eval_n, a.given, levels)
    rec({"stage": "init_eval", "acc": base})

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                            lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    t0 = time.time()
    ans_bytes = 0
    fpasses = 0
    tap = hidden_tap(model) if a.arm == "latent" else None

    def save(acc):
        if a.out:
            torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256,
                        "layers": a.layers, "heads": 8, "tile": 1024,
                        "acc": acc,
                        "task": a.task, "arm": a.arm, "kmax": a.kmax,
                        "levels": levels, "given": a.given, "ksched": ksched,
                        "fade": fade},
                       a.out)

    for step in range(1, a.steps + 1):
        lev = int(rng.choice(stage_passes(step, a.arm)))
        km = (ksched[min(len(ksched) - 1, (step - 1) * len(ksched)
                        // a.steps)] if ksched else a.kmax)
        fd = (fade[min(len(fade) - 1, (step - 1) * len(fade)
                      // a.steps)] if fade else None)
        ids, mask, _ap, ppos, _nan, _dep = gen_batch(
            a.batch, km, rng, a.seq, a.task, a.given,
            lev if a.arm in ("pause", "latent") else 0, fd)
        ids, mask = ids.to(DEV), mask.to(DEV)
        ans_bytes += int(mask.sum())
        lr = a.lr * (a.lr_floor + (1 - a.lr_floor) * 0.5
                     * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        deep = None
        if a.arm == "latent":
            lg, fp = run_latent(model, ids, int(ppos[0]), lev, tap)
        elif a.arm == "recur" and a.deep_sup and lev > 1:
            per = recur_pass_logits(model, ids, lev)
            lg, deep, fp = per[0], per[1:], lev
        else:
            model.n_passes = lev if a.arm == "recur" else 1
            lg, fp = logits_of(model, ids), (lev if a.arm == "recur" else 1)
        fpasses += a.batch * fp
        loss = masked_ce(lg, ids, mask)
        if deep:
            loss = loss + sum(masked_ce(e, ids, mask) for e in deep) / len(deep)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.n_passes = 1
        if step % 100 == 0:
            rec({"stage": "train", "step": step, "loss": round(float(loss), 4),
                 "level": lev, "kmax_train": km, "fade": fd,
                 "fpasses": fpasses,
                 "lr": round(lr, 6),
                 "answer_bytes": ans_bytes,
                 "elapsed_s": round(time.time() - t0, 1)})
        if step % a.eval_every == 0:
            acc = evaluate(model, a.arm, a.task, a.kmax, a.seq, a.eval_n,
                           a.given, levels)
            rec({"stage": "eval", "step": step, "acc": acc,
                 "mean": round(float(np.mean([v for d in acc.values()
                                              for v in d.values()])), 4)})
            save(acc)
        if (time.time() - t0) / 60 > a.minutes:
            rec({"stage": "timeout", "step": step})
            break

    acc = evaluate(model, a.arm, a.task, a.kmax, a.seq, a.eval_n * 2, a.given, levels)
    rec({"stage": "final", "acc": acc, "init": base, "params": p,
         "fpasses": fpasses, "answer_bytes": ans_bytes,
         "elapsed_s": round(time.time() - t0, 1)})
    if a.out:
        save(acc)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
