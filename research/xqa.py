"""Question answering over a context, with the question's wording held out.

Why this file exists (TALK-ANSWER-THINK.md section 3): nothing in rebar/ asks a
question whose answer has to be found in a context. xtalk.py asks about a
payload that is in the prompt but is never framed as a question; xagent.py asks
a predicate about a value the model can compute; xctx.py retrieves a byte with
no question at all. This is the smallest corpus that carries all four parts:

    0x01 A1
    B3
    A2
    B1
    where A now
    0x04 12          <- scratch block, only with --scratch 1
    0x02 2
    0x03

Entity A moved to place 1, then place 2; B moved to 3, then 1. The question
asks where A is. The answer is A's last place, which is deliberately NOT the
last place in the context: xqa_check.py measures how often copying the final
fact would be right and asserts it stays near chance (1/6), so the task cannot
be won by echoing the tail.

Two knobs, each with a reason in the note:

    phrasing    Five templates carry the same question. Four are trained and one
                is never seen. xtalk.py trained a single template and read 1.000
                on it against 0.109 on a paraphrase, so a paraphrase number is
                only meaningful when paraphrases are in the training mix.

    scratch     With --scratch 1 the model first writes the filtered list of the
                queried entity's places, then answers with the last element.
                That is the intervention 2112.00114 predicts will help: the
                intermediate becomes addressable in the sequence. The list is
                scored on its own (scratch_exact) so that a bad list cannot be
                read as a bad answer.

Scored four ways, none of them the training condition alone: honest (trained
phrasing), unseen (the held-out template), swap (the question asks about a
different entity, so a correct answer must change), absent (no question bytes,
so a model that learned the question must collapse and a model that learned
"echo the tail" does not).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xthink import DEV, VOCAB, PAD, build, forward, answer_loss

MARK_Q, MARK_A, MARK_E, MARK_S = 1, 2, 3, 4
NFACT = 0       # 0 = draw 1..3 per episode; N forces every entity to N moves
ENTS = b"ABCDEF"
DIST = b"GHIJKLMNOPQRSTUVWXYZ"   # never asked: there only to be scanned past
NDIST = 0       # how many of DIST to place, each with the same move count
REQUERY = 0     # 1 = restate the question one line before the answer
PLACES = b"123456"
TEMPLATES = (b"where %c now\n", b"%c at?\n", b"loc %c\n",
             b"which for %c\n", b"last %c\n")
TRAIN_TPL = (0, 1, 2, 3)
HELD_TPL = 4


def episode(rng, scratch, mode="honest"):
    """One episode: `mode` decides which template and which entity is asked.

    Returns (txt, apos, sstart, slen, meta). apos is the index of the answer
    byte; sstart/slen locate the scratch list (slen 0 without scratch).
    """
    nfact = NFACT or int(rng.integers(1, 4))
    e = int(rng.integers(0, len(ENTS)))
    others = [x for x in range(len(ENTS)) if x != e]
    rng.shuffle(others)
    # Every entity moves the same number of times. Unequal counts leak the
    # answer: with the asked entity moving more often than the others, "pick
    # the busy entity" answers the question without reading it, and a
    # 200-step smoke scored 1.0 on the absent control before this changed.
    # Equal counts make the question the only way to know who is being asked.
    # Distractors carry exactly the same number of moves as the entities that
    # can be asked. Unequal counts would leak: "answer for the entity with the
    # fewest moves" would be right without reading the question, which is the
    # same shortcut that scored 1.0 on `absent` before the counts were equalised.
    factents = ENTS + DIST[:NDIST]
    facts = [(x, int(rng.integers(0, len(PLACES))))
             for x in range(len(factents)) for _ in range(nfact)]

    if mode == "swap":
        asked = others[0]
    else:
        asked = e

    order = list(range(len(facts)))
    rng.shuffle(order)
    facts = [facts[i] for i in order]
    # and the answer must not be the final fact's place, or the tail can be
    # echoed for free: the last line is never about the entity being asked
    if facts[-1][0] == asked:
        j = max(i for i, f in enumerate(facts) if f[0] != asked)
        facts[-1], facts[j] = facts[j], facts[-1]

    places_of = {x: [] for x in range(len(factents))}
    for ent, pl in facts:
        places_of[ent].append(pl)
    ans = places_of[asked][-1]

    tpl = HELD_TPL if mode == "unseen" else int(rng.choice(TRAIN_TPL))
    q = b"" if mode == "absent" else (TEMPLATES[tpl] % ENTS[asked])

    buf = bytearray()
    buf.append(MARK_Q)
    place_pos = {}
    for ent, pl in facts:
        buf += factents[ent:ent + 1] + PLACES[pl:pl + 1] + b"\n"
        place_pos[ent] = len(buf) - 2       # the place byte itself
    q_pos = len(buf)
    buf += q
    if REQUERY and mode != "absent":
        # The question restated immediately before the answer. The query is
        # then at the distance it has in the 2-line context while the fact
        # stays as far as it ever was, which separates "the query decays
        # before the answer slot" from "the fact cannot be reached".
        buf += q
    sstart = slen = 0
    if scratch:
        buf.append(MARK_S)
        sstart = len(buf)
        for pl in places_of[asked]:
            buf += PLACES[pl:pl + 1]
        slen = len(buf) - sstart
        assert slen == len(places_of[asked]) and slen >= 1
    buf.append(MARK_A)
    apos = len(buf)
    buf += PLACES[ans:ans + 1] + bytes([MARK_E])
    return bytes(buf), apos, sstart, slen, {
        "answer": ans, "asked": asked, "tpl": tpl, "nfact": nfact,
        "ndist": NDIST, "nents": len(factents),
        "mode": mode, "places": places_of[asked],
        # Bytes from the question's own entity byte back to the matching place
        # byte: how far the readout has to reach to answer. -1 without a query.
        "dist": (q_pos + q.index(ENTS[asked:asked + 1]) - place_pos[asked]) if q else -1}


def gen_batch(bs, rng, seq, scratch, mode="honest"):
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    apos = torch.zeros(bs, dtype=torch.long)
    sstart = torch.zeros(bs, dtype=torch.long)
    slen = torch.zeros(bs, dtype=torch.long)
    dist = torch.zeros(bs, dtype=torch.long)
    for b in range(bs):
        txt, ap, ss, sl, m = episode(rng, scratch, mode)
        assert len(txt) <= seq, "example %d > seq %d" % (len(txt), seq)
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[b, :len(t)] = t
        if sl:
            mask[b, ss - 1:ss + sl - 1] = True
        mask[b, ap - 1:ap + 1] = True
        apos[b], sstart[b], slen[b] = ap, ss, sl
        dist[b] = m["dist"]
    return ids, mask, apos, sstart, slen, dist


@torch.no_grad()
def evaluate(model, seq, n_per, scratch, mode, seed=17, by_dist=False):
    """Exact match, greedy, teacher-forced readout at each row's own offset."""
    model.eval()
    rng = np.random.default_rng(seed)
    ids, _m, apos, sstart, slen, dist = gen_batch(n_per, rng, seq, scratch, mode)
    ids = ids.to(DEV)
    gen = ids.clone()
    if scratch:
        # The answer is read from the model's OWN scratch list, not the oracle's.
        # With the true list in the input the answer is a copy of the byte just
        # before the marker, which reads 1.000 in every mode including absent
        # and says nothing at all.
        for j in range(int(slen.max())):
            lg = forward(model, gen)
            live = slen > j
            pos = sstart + j
            nxt = lg[torch.arange(n_per, device=DEV), pos - 1].argmax(-1)
            gen[live, pos[live]] = nxt[live]
    lg = forward(model, gen)
    rows = torch.arange(n_per, device=DEV, dtype=torch.long)
    got = lg[rows, apos - 1].argmax(-1).cpu()
    want = gen.cpu()[rows.cpu(), apos] if DEV == "cpu" else \
        gen[rows, apos].cpu()
    ok = got == want
    out = {"answer": round(float(ok.float().mean()), 4), "n": n_per}
    if by_dist:
        # Per-distance accuracy: {dist: [hits, n]}, so a run can be read as a
        # reach curve instead of one average over a distribution of distances.
        dd = dist.tolist()
        oo = ok.tolist()
        bins = {}
        for k, hit in zip(dd, oo):
            b = bins.setdefault(k, [0, 0])
            b[0] += int(hit)
            b[1] += 1
        out["bins"] = {str(k): v for k, v in sorted(bins.items())}
    if scratch:
        hits, tot = 0, 0
        for b in range(n_per):
            sl = int(slen[b])
            if sl == 0:
                continue
            ss = int(sstart[b])
            g = gen[b, ss:ss + sl]
            w = ids[b, ss:ss + sl]
            hits += int((g == w).all())
            tot += 1
        out["scratch"] = round(hits / tot, 4) if tot else None
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--scratch", type=int, default=0)
    ap.add_argument("--nfact", type=int, default=0,
                    help="moves per entity; 0 draws 1..3 (--nfact 1 is the single-fact rung)")
    ap.add_argument("--ndistractor", type=int, default=0,
                    help="extra never-asked entities, each with the same move count")
    ap.add_argument("--requery", type=int, default=0,
                    help="1 = restate the question one line before the answer, so the "
                         "query is near the readout while the fact stays far")
    ap.add_argument("--anneal", type=int, default=0,
                    help="1 = widen the fact block in three stages (0, half, full "
                         "ndistractors) instead of starting at the hard width, so a "
                         "shortcut learned early is not the only solution on offer")
    ap.add_argument("--anneal_start", type=int, default=0,
                    help="first-stage width for --anneal; the middle stage is the "
                         "midpoint to --ndistractor. Used as the control that asks "
                         "whether the ramp must start below the wall or merely "
                         "below the target width")
    ap.add_argument("--d", type=int, default=256,
                    help="width; 256 is the rung every earlier cell used, and 512 is "
                         "3.98x params at the same tokens (the scaling question)")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    global NFACT, NDIST, REQUERY
    NFACT = a.nfact
    NDIST = a.ndistractor
    REQUERY = a.requery

    def log(rec):
        if not a.log:
            return
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")

    if a.sample:
        rng = np.random.default_rng(a.seed)
        for mode in ("honest", "unseen", "swap", "absent"):
            for _ in range(a.sample):
                txt, ap_, ss, sl, m = episode(rng, a.scratch, mode)
                print(mode, repr(txt))
        return

    torch.manual_seed(a.seed)
    model = build(a.seq, a.d, a.layers)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(a.seed)
    print("params %d d=%d layers=%d scratch=%d seq=%d answer-space=%d nfact=%d ndist=%d"
          % (nparam, a.d, a.layers, a.scratch, a.seq, len(PLACES), a.nfact, a.ndistractor))
    log({"stage": "init", "params": nparam, "scratch": a.scratch, "seq": a.seq,
         "batch": a.batch, "steps": a.steps, "lr": a.lr,
         "d": a.d, "layers": a.layers,
         "nfact": a.nfact, "ndist": a.ndistractor, "requery": a.requery})

    def eval_all(n, ndist):
        """Eval at a fixed width. A staged-widening arm changes the training
        width as it goes, so the measured width is passed in explicitly or the
        trajectory records a different task at every eval."""
        global NDIST
        NDIST = ndist
        return {m: evaluate(model, a.seq, n, a.scratch, m)
                for m in ("honest", "unseen", "swap", "absent")}

    init = eval_all(min(a.eval_n, 16), a.ndistractor)
    print("init", init, flush=True)
    log({"stage": "eval", "step": 0, **{"acc_" + k: v for k, v in init.items()}})

    t0 = time.time()
    answer_bytes = 0
    for step in range(1, a.steps + 1):
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        if a.anneal:
            stage = 0 if step <= a.steps / 3 else (1 if step <= 2 * a.steps / 3 else 2)
            mid = (a.anneal_start + a.ndistractor) // 2
            NDIST = (a.anneal_start, mid, a.ndistractor)[stage]
        ids, mask, _ap, _ss, _sl, _d = gen_batch(a.batch, rng, a.seq, a.scratch)
        ids = ids.to(DEV)
        mask = mask.to(DEV)
        lg = forward(model, ids)
        loss = answer_loss(lg, ids, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        answer_bytes += int(mask.sum())
        if step % 100 == 0:
            log({"stage": "train", "step": step, "loss": round(float(loss.detach()), 4),
                 "lr": round(lr, 7), "elapsed_s": round(time.time() - t0, 1)})
        if a.eval_every and step % a.eval_every == 0:
            ev = eval_all(a.eval_n, a.ndistractor)
            print(step, ev, flush=True)
            log({"stage": "eval", "step": step,
                 **{"acc_" + k: v for k, v in ev.items()}})
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit at step %d" % step, flush=True)
            break

    fin = eval_all(a.eval_n, a.ndistractor)
    print("final", fin, flush=True)
    log({"stage": "final", "acc": fin, "init": init, "params": nparam,
         "scratch": a.scratch, "answer_bytes": answer_bytes,
         "nfact": a.nfact, "ndist": a.ndistractor, "requery": a.requery,
         "anneal": a.anneal, "lr0": a.lr,
         "elapsed_s": round(time.time() - t0, 1)})
    if a.out:
        torch.save({"model": model.state_dict(),
                    "args": {"seq": a.seq, "scratch": a.scratch}}, a.out)


if __name__ == "__main__":
    main()
