"""Score a skill-step checkpoint the way a user would use it.

`evaluate` in xtalk.py gives the answer the true name, which flatters any arm
that has a name step: it measures "execute once told which task". The question a
user asks is "a phrasing I never trained, and nothing else" -- so this reader
two-passes the model:

    pass 1  read the name it writes for itself
    pass 2  rewrite the row with THAT name and score the answer

The gap between pass 2 and the teacher-forced number is the cost of naming. The
reader also scores the answer under a wrong name, so a name that is decoration
rather than a route shows up as no difference at all.

Works for both label styles because it splices bytes, not words: `--name_set`
arms carry one control byte per skill, the older arms carry the spelling, and a
rewrite is `assemble` again with a different `skill` argument. Each task is
scored on its own batch, matching `evaluate`, because 6 tasks x n rows in one
forward is what ran a 384-row batch out of memory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtalk as X                      # noqa: E402
from v6 import Rebar6                   # noqa: E402
from runwide import ARM_OVERRIDES      # noqa: E402
import mbhead                          # noqa: E402

DEV = "cuda"


def load_arm(ckpt: str) -> Rebar6:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = Rebar6(d=256, layers=8, heads=8, tile=1024,
                  **ARM_OVERRIDES["lean"]).to(DEV).eval()
    # a multi-byte arm carries head parameters, so the strict load needs the head
    # built first; skipping it would make this reader stop scoring the newest arm
    # rather than report it
    if int(ck.get("multi_byte", 1)) > 1:
        mbhead.build(model, int(ck["multi_byte"]))
    model.load_state_dict(ck["model"], strict=True)
    # the row format is a property of the checkpoint: score it the way it trained
    X.SKILL = bool(ck.get("skill_step", False))
    X.SKILL_CONST = bool(ck.get("skill_const", False))
    X.NAME_SET = bool(ck.get("name_set", False))
    # the label width is part of the row format too: an arm trained on a label
    # repeated 5 times must be scored against 5-byte labels, or the prefix it
    # sees at scoring time is a pattern it never trained on
    X.NAME_REP = int(ck.get("name_rep", 1))
    return model


def read_name(lg, b, s0, n):
    """Greedy decode at the name span: its predictions sit one byte before it."""
    pred = lg[b, s0 - 1:s0 - 1 + n].argmax(-1)
    return bytes(int(x) for x in pred)


def answer_rows(model, rows, seq):
    """Teacher-force each row and require the whole answer plus terminator."""
    ids = torch.full((len(rows), seq), X.PAD, dtype=torch.long)
    apos = torch.zeros(len(rows), dtype=torch.long)
    for b, row in enumerate(rows):
        ids[b, :len(row)] = torch.frombuffer(bytearray(row),
                                            dtype=torch.uint8).long()
        apos[b] = row.index(X.MARK_A) + 1
    lg = X.forward(model, ids.to(DEV))
    hit = 0
    for b in range(len(rows)):
        ap = int(apos[b])
        end = int((ids[b] == X.MARK_E).nonzero()[0])
        oracle = ids[b, ap:end + 1]
        pred = lg[b, ap - 1:ap - 1 + len(oracle)].argmax(-1)
        hit += int(bool((pred == oracle.to(pred.device)).all()))
    return hit


def score(ckpt: str, n: int = 64, seq: int = 128, seed: int = 11,
          mode: str = "unseen") -> dict:
    """The reading itself, so verify_s113 can call it instead of copying it."""
    model = load_arm(ckpt)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not bool(ck.get("skill_step", False)):
        raise SystemExit("checkpoint has no skill step; nothing to read")
    mix = tuple(ck.get("phrasing_mix", (0,)))
    held = int(ck.get("phrasing_held_out", 1))
    phr = held if mode == "unseen" else mix[0]
    labels = {t: X.skill_label(t) for t in X.TASKS}

    rng = np.random.default_rng(seed)
    hit = {"true": 0, "own": 0, "wrong": 0}
    name_hit = total = 0
    for task in X.TASKS:
        n_sk = len(labels[task])
        specs = [(task, rng, phr, "honest", None) for _ in range(n)]
        ids, _m, _ap, spos, _sl = X.build_rows_spans(specs, seq)
        lg = X.forward(model, ids.to(DEV))
        own = [read_name(lg, b, int(spos[b]), n_sk) for b in range(n)]
        del lg
        name_hit += sum(int(o == labels[task]) for o in own)
        total += n

        # rebuild each row with a chosen name; a different name can differ in
        # length, so the row is assembled again instead of edited in place
        def build(pick):
            out = []
            for b, (t, r, p, _mo, _pl) in enumerate(specs):
                payload = X.draw_payload(t, r)
                out.append(X.assemble(X.PHRASE[t][p] % payload, pick(b),
                                      X.solve(t, payload))[0])
            return out

        other = [u for u in X.TASKS if u != task][0]
        hit["true"] += answer_rows(model, build(lambda b, t=task: labels[t]), seq)
        hit["own"] += answer_rows(model, build(lambda b: own[b]), seq)
        hit["wrong"] += answer_rows(model, build(
            lambda b, s=labels[other]: s), seq)

    out = {"ckpt": os.path.basename(ckpt), "mode": mode, "phrasing": phr,
           "rows": total, "name_acc": round(name_hit / total, 4),
           "ans_true_name": round(hit["true"] / total, 4),
           "ans_own_name": round(hit["own"] / total, 4),
           "ans_wrong_name": round(hit["wrong"] / total, 4),
           "label_set": "closed" if X.NAME_SET else "spelled"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--n", type=int, default=64, help="rows per task")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--mode", default="unseen")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = score(a.ckpt, n=a.n, seq=a.seq, seed=a.seed, mode=a.mode)
    print(json.dumps(out), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write(json.dumps(out) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
