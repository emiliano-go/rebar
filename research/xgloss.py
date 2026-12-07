"""Answer a question with a sentence, not with a byte.

Why this file exists: xqa.py answers with one symbol chosen out of a closed set,
so 1.000 there means "it picked the right byte". It does not mean it can say
anything. This asks the same kind of question and requires a composed string:

    0x01
    C cold
    F slow
    A big
    E warm
    B fast
    D small
    0x02 what is B
    0x02 B is fast
    0x03

The context gives each of six entities one adjective. The question names an
entity. The answer joins them with a connective that appears NOWHERE in the
context: the two slots are copied, the middle three bytes " is " are not, so
the answer string is not a substring of the prompt and cannot be found by
copying a span. Four phrasings are trained and a fifth is held out, because
xtalk.py read 1.000 on the phrasing it saw and 0.109 on a paraphrase.

Scored three ways, because "it wrote a sentence" and "it wrote the right
sentence" are different claims:

    full       the whole answer string, exact
    skeleton   the connective bytes " is ", so this is "can it emit text at all"
    slot       the adjective, so this is "did it find the entity"

Floors, computed in xgloss_check.py rather than assumed:

    fixed-entity guess   1/6 = 0.1667. Emitting "<E0> is <w0>" is right only
                         when E0 is the entity asked, and then it is right
                         about the adjective too, so there is no partial credit
    informationless      the same 0.1667: any constant string scores 1/6

That is a cleaner floor than xqa.py's 0.3056, where a single byte could
coincide with a fixed guess. Here the whole 8-10 byte string must match.

shortcut: the training loop and jsonl logging are copied from xqa.py (~45
lines) instead of extracted into a shared harness. The ceiling is a third copy;
the upgrade path is a shared rebar/trainutil.py with log/lr/loop, worth doing
when a third corpus needs it.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xthink import DEV, PAD, VOCAB, answer_loss, build, forward  # noqa: E402

MARK_Q, MARK_A, MARK_E = 1, 2, 3
ENTS = b"ABCDEF"
WORDS = (b"big", b"small", b"fast", b"slow", b"warm", b"cold")
JOIN = b" is "
TEMPLATES = (b"mean %c\n", b"what is %c\n", b"%c means\n", b"def %c\n",
             b"gloss %c\n")
TRAIN_TPL = (0, 1, 2, 3)
HELD_TPL = 4
MODES = ("honest", "unseen", "swap", "absent")


def episode(rng, mode="honest"):
    """One question about a six-entry glossary, and the sentence that answers it.

    Repeated draws of an entity are impossible by construction: every entity
    appears exactly once, so "the last entry for the name" is never a question
    and the entity cannot be identified by counting its entries (that leak cost
    xqa.py a 1.0 on its absent control).
    """
    words = [int(x) for x in rng.integers(0, len(WORDS), size=len(ENTS))]
    order = [int(x) for x in rng.permutation(len(ENTS))]
    e = int(rng.integers(0, len(ENTS)))
    others = [x for x in range(len(ENTS)) if x != e]
    if mode == "swap":
        asked = others[int(rng.integers(0, len(others)))]
    else:
        asked = e
    tpl = HELD_TPL if mode == "unseen" else TRAIN_TPL[int(rng.integers(0, len(TRAIN_TPL)))]

    buf = bytearray([MARK_Q])
    for i in order:
        buf += ENTS[i:i + 1] + b" " + WORDS[words[i]] + b"\n"
    if mode != "absent":
        buf += TEMPLATES[tpl] % ENTS[asked]
    buf += bytes([MARK_A])
    apos = len(buf)
    ans = ENTS[asked:asked + 1] + JOIN + WORDS[words[asked]]
    buf += ans + bytes([MARK_E])
    return bytes(buf), apos, len(ans), {
        "answer": ans, "asked": asked, "words": words, "tpl": tpl,
        "mode": mode, "ent_word": WORDS[words[asked]]}


def gen_batch(bs, rng, seq, mode="honest"):
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    apos = torch.zeros(bs, dtype=torch.long)
    alen = torch.zeros(bs, dtype=torch.long)
    for b in range(bs):
        txt, ap, al, _m = episode(rng, mode)
        assert len(txt) <= seq, "example %d > seq %d" % (len(txt), seq)
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[b, :len(t)] = t
        mask[b, ap - 1:ap + al] = True
        apos[b] = ap
        alen[b] = al
    return ids, mask, apos, alen


@torch.no_grad()
def evaluate(model, seq, n_per, mode, seed=17):
    """Greedy reading of the answer positions from the true prefix.

    full/skeleton/slot are separate because a model that emits " is " reliably
    and picks the wrong adjective is a different failure from one that cannot
    write the connective.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    full = skel = slot = 0
    for _ in range(n_per):
        txt, ap, al, m = episode(rng, mode)
        ids = torch.full((1, seq), PAD, dtype=torch.long)
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[0, :len(t)] = t
        lg = forward(model, ids.to(DEV))
        got = lg[0, ap - 1:ap - 1 + al].argmax(-1).cpu()
        want = torch.frombuffer(bytearray(m["answer"]), dtype=torch.uint8).long()
        full += int(bool((got == want).all()))
        skel += int(bool((got[1:5] == want[1:5]).all()))
        slot += int(bool((got[5:] == want[5:]).all()))
    model.train()
    return {"full": round(full / n_per, 4), "skeleton": round(skel / n_per, 4),
            "slot": round(slot / n_per, 4), "n": n_per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--log", default="/data/ornith-byte/runs/xgloss.jsonl")
    ap.add_argument("--out", default="/data/ornith-byte/runs/xgloss.pt")
    a = ap.parse_args()

    if a.seed >= 0:
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
    model = build(a.seq)
    nparam = sum(p.numel() for p in model.parameters())
    logf = open(a.log, "a")

    def log(rec):
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    rng = np.random.default_rng(a.seed)
    init = {m: evaluate(model, a.seq, 8, m) for m in MODES}
    log({"stage": "init", "params": nparam, "steps": a.steps, "seq": a.seq,
         "batch": a.batch, "acc": init})
    print("params %d seq %d" % (nparam, a.seq), flush=True)
    if a.steps == 0:
        return

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time()
    abytes = 0
    for step in range(1, a.steps + 1):
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        ids, mask, _ap, _al = gen_batch(a.batch, rng, a.seq)
        ids = ids.to(DEV)
        mask = mask.to(DEV)
        lg = forward(model, ids)
        loss = answer_loss(lg, ids, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        abytes += int(mask.sum())
        if step % 100 == 0:
            log({"stage": "train", "step": step, "loss": round(float(loss.detach()), 4),
                 "lr": round(lr, 6), "elapsed_s": round(time.time() - t0, 1)})
        if a.eval_every and step % a.eval_every == 0:
            acc = {m: evaluate(model, a.seq, a.eval_n, m) for m in MODES}
            log({"stage": "eval", "step": step, "acc": acc})
        if (time.time() - t0) / 60.0 > a.minutes:
            print("time budget hit at step %d" % step, flush=True)
            break

    acc = {m: evaluate(model, a.seq, a.eval_n, m) for m in MODES}
    log({"stage": "final", "acc": acc, "answer_bytes": abytes, "params": nparam,
         "elapsed_s": round(time.time() - t0, 1)})
    print(json.dumps({"final": acc}), flush=True)
    torch.save({"model": model.state_dict(), "args": vars(a)}, a.out)
    logf.close()


if __name__ == "__main__":
    main()
