"""Can it talk? Not "does it chat" -- can it *select a skill from an instruction*.

The three components of talking, and where this model stands:

  segmentation  a delimiter the model can see. Bytes 0x01 / 0x02 / 0x03 are
                free vocabulary (vocab is 260 = all 256 bytes + EOT + BOS) and
                do not occur in ASCII prose or in the code corpus, so they are
                clean turn markers rather than a new token type.
  stopping      it must end its answer. EOT is already trained.
  conditioning  given the instruction, run the skill it names. This is the part
                that does not exist, and it is the only part worth measuring.

Dialogue SFT is the wrong first step here and the literature says why rather
than merely that it is expensive: LIMA's superficial-alignment result is that
about 1k curated examples align a model *because the response distribution is
already in it*, and SmolLM2's smallest member is 16x this model with data
curation as its lever. A model trained on 49 MB of TinyStories has a
continuation distribution, not a response distribution.

So: six skills this report has already measured, one template, and a control
that decides the question.

    0x01 <instruction> 0x02 <answer> 0x03

Loss only on the answer and its terminator. Four modes per task:

  honest   the instruction that belongs with the answer (phrasing 0, seen)
  unseen   the same task in the phrasing held out and never trained
  swap     another task's instruction over the same payload, targeting that
           task's answer, so reading the instruction scores and continuing a
           format scores zero
  absent   the payload with no instruction, so only a prior over tasks can score

Read the three numbers together rather than one alone. `swap` near `honest`
means the answer follows the instruction rather than the surface. `swap` high
with `unseen` far under `honest` means the conditioning is to the literal
wording and not to the task. `absent` near zero means there is no default skill
at all, so the instruction is doing all of the work.

Scored teacher-forced, the same metric as xctx.py: the argmax at each answer
position must equal the answer byte and the terminator must land. Reach is not
a confound: everything here fits inside one 64-byte tile at seq 128.

Usage:
  xtalk.py --steps 8000 --batch 32 --seq 128 --eval_n 32 \
      --log /data/ornith-byte/runs/talk1.jsonl --out /data/ornith-byte/runs/talk1.pt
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
import mbhead  # noqa: E402

DEV = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
VOCAB = 260
PAD = 257
MARK_Q, MARK_A, MARK_E = 1, 2, 3
MARK_S = 4          # the skill name, between the instruction and the answer
SKILL = False       # --skill_step: supervise the skill name, not just the answer
SKILL_CONST = False  # --skill_const: control, one fixed name so the span is empty
NAME_SET = False    # --name_set: the name is one byte indexing TASKS, not text
# 5..10 are control bytes no payload, instruction or answer ever contains, so a
# one-byte name can never be mistaken for content. Six tasks, six labels.
NAME0 = 5
NAME_REP = 1        # --name_rep: repeat the label byte, to match a spelled name's supervision
LOWER = b"abcdefghijklmnopqrstuvwxyz"
TASKS = ("repeat", "upper", "reverse", "count", "add", "double")
# every task but `add` takes a letter payload, so only these have a sibling whose
# instruction can name the same payload; `add` is the sole digit task
LETTER_TASKS = ("repeat", "upper", "reverse", "count", "double")

# Phrasing 0 is trained and 1 is held out by default, which is the arm §109 read.
# --phrasing_mix trains on several and holds one out, so the old single-wording
# arm and the new family arm stay directly comparable.
PHRASE = {
    "repeat": (b"say %s", b"echo %s", b"copy %s", b"print %s", b"write %s",
               b"repeat %s", b"restate %s", b"replay %s"),
    "upper": (b"up %s", b"shout %s", b"caps %s", b"yell %s", b"upper %s",
              b"loud %s", b"shouting %s", b"big %s"),
    "reverse": (b"back %s", b"flip %s", b"mirror %s", b"invert %s", b"turn %s",
                b"undo %s", b"swap %s", b"reverse %s"),
    "count": (b"len %s", b"size %s", b"count %s", b"chars %s", b"tally %s",
              b"length %s", b"howmany %s", b"measure %s"),
    "add": (b"sum %s", b"plus %s", b"add %s", b"total %s", b"combine %s",
            b"sumup %s", b"addsum %s", b"addall %s"),
    "double": (b"twice %s", b"dup %s", b"two %s", b"pair %s", b"twin %s",
               b"doubled %s", b"times2 %s", b"twiceup %s"),
}


def solve(task, payload):
    if task == "repeat":
        return payload
    if task == "upper":
        return payload.upper()
    if task == "reverse":
        return payload[::-1]
    if task == "count":
        return str(len(payload)).encode()
    if task == "double":
        return payload + payload
    if task == "add":
        a, b = payload.split(b" ")
        return str(int(a) + int(b)).encode()
    raise ValueError(task)


def draw_payload(task, rng):
    if task == "add":
        return b"%d %d" % (int(rng.integers(10, 100)), int(rng.integers(10, 100)))
    n = int(rng.integers(4, 9))
    return bytes(LOWER[int(x)] for x in rng.integers(0, 26, size=n))


def assemble(instr, skill, ans):
    """One row, plus where the skill name starts and how long it is.

    `skill` is None when the skill step is off, so with the flag off every row
    is byte-identical to the ones this file produced before it existed.
    """
    head = bytes([MARK_Q]) + instr
    if skill is None:
        s0, slen = 0, 0
    else:
        head = head + bytes([MARK_S]) + skill
        s0, slen = len(head) - len(skill), len(skill)
    row = head + bytes([MARK_A]) + ans + bytes([MARK_E])
    return row, s0, slen


def skill_label(task):
    """The name written into the row, or None when the skill step is off.

    `SKILL_CONST` is the control arm: every row carries the same name, so the
    span is still supervised and still costs the same steps, but it says nothing
    about which task the row is in. Whatever `--skill_step` gains that survives
    this is a gain from having a supervised span, not from identifying the task.
    """
    if not SKILL:
        return None
    if SKILL_CONST:
        task = "repeat"
    # --name_set closes the question: the name is one byte choosing among
    # len(TASKS) symbols instead of 3..7 free bytes that can spell a non-name.
    # A closed set is also what a classifier head would give, but expressed in
    # the interface the rest of this file already scores, so the mask, the span
    # and `evaluate` need no change.
    if NAME_SET:
        # NAME_REP lets a closed-set label carry as many supervised bytes as a
        # spelled one (5 on average), so "one byte is enough" and "one byte is
        # too little supervision" stop being the same experiment.
        return bytes([NAME0 + TASKS.index(task)]) * NAME_REP
    return task.encode()


def example(task, rng, phr=0, payload=None):
    """Returns (row_bytes, skill_start, skill_len) for one example."""
    payload = draw_payload(task, rng) if payload is None else payload
    return assemble(PHRASE[task][phr] % payload, skill_label(task),
                    solve(task, payload))


def build_rows_spans(specs, seq):
    """specs: list of (task, rng, phr, mode, payload).

    'swap' keeps the payload and gives another task's instruction, so the target
    is *that* task's answer: a model that reads the instruction scores, a model
    that continues a format scores zero. 'absent' keeps the payload and drops
    the instruction, so the target is still this task's answer and only a prior
    over tasks can produce it. Both were previously unpredictable by
    construction, which made them report 0.0 for any model.

    Returns the skill span as well, because with --skill_step the name carries
    its own label and its own score; `build_rows` drops it for the callers that
    only need the three tensors.
    """
    ids = torch.full((len(specs), seq), PAD, dtype=torch.long)
    mask = torch.zeros((len(specs), seq), dtype=torch.bool)
    apos = torch.zeros(len(specs), dtype=torch.long)
    spos = torch.zeros(len(specs), dtype=torch.long)
    slen = torch.zeros(len(specs), dtype=torch.long)
    for b, (task, rng, phr, mode, payload) in enumerate(specs):
        name = skill_label(task)
        if mode == "absent":
            payload = draw_payload(task, rng) if payload is None else payload
            row, s0, s_len = assemble(payload, name, solve(task, payload))
        elif mode == "swap":
            if task not in LETTER_TASKS:
                raise ValueError(
                    "swap needs a letter task: %r is the only digit task and "
                    "has no sibling that takes its payload" % (task,))
            payload = draw_payload(task, rng) if payload is None else payload
            other = LETTER_TASKS[(LETTER_TASKS.index(task) + 1
                                  + int(rng.integers(0, 4))) % len(LETTER_TASKS)]
            name = skill_label(other)
            row, s0, s_len = assemble(PHRASE[other][phr] % payload, name,
                                      solve(other, payload))
        else:
            row, s0, s_len = example(task, rng, phr, payload)
        a = row.index(MARK_A) + 1          # first answer byte
        e = row.index(MARK_E)              # the terminator
        apos[b] = a
        spos[b] = s0
        slen[b] = s_len
        # position p predicts ids[p+1], so masking a-1 .. e-1 predicts exactly
        # the answer bytes and then the terminator; e+1 would also train a
        # prediction of the pad after the terminator, which evaluate never scores.
        # A skill name gets its own span rather than extending this one, so the
        # marker between them stays unpredicted exactly as it is without the step
        if s0:
            mask[b, s0 - 1: s0 - 1 + s_len] = True
        mask[b, a - 1:e] = True
        ids[b, : len(row)] = torch.frombuffer(bytearray(row), dtype=torch.uint8).long()
    return ids, mask, apos, spos, slen


def build_rows(specs, seq):
    """(ids, mask, apos) — the three tensors every existing caller unpacks."""
    ids, mask, apos, _spos, _slen = build_rows_spans(specs, seq)
    return ids, mask, apos


def build(window, d=256, layers=8, emb_std=0.02):
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES["lean"])
    model = Rebar6(d=d, layers=layers, heads=d // 32, window=window, tile=1024, **kw).to(DEV)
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
def evaluate(model, seq, n_per, seed=11, train_phr=(0,), held_out=1):
    """Teacher-forced exact per task per mode.

    Every mode's target is determined by its own prompt, so the four numbers are
    comparable. `swap` covers the five letter tasks: `add` has no sibling task
    that takes a digit payload, so a swap there would not be an instruction.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    out = {}
    for mode in ("honest", "unseen", "swap", "absent"):
        tot = hit = sk_tot = sk_hit = 0
        for task in (LETTER_TASKS if mode == "swap" else TASKS):
            phr = held_out if mode == "unseen" else train_phr[0]
            eff = "honest" if mode == "unseen" else mode
            specs = [(task, rng, phr, eff, None) for _ in range(n_per)]
            ids, _mask, apos, spos, slen = build_rows_spans(specs, seq)
            ids = ids.to(DEV)
            lg = forward(model, ids)
            ids_c = ids.cpu()
            for b in range(n_per):
                ap = int(apos[b])
                end = int((ids_c[b] == MARK_E).nonzero()[0])
                oracle = ids_c[b, ap: end + 1]          # answer + terminator
                pred = lg[b, ap - 1: ap - 1 + len(oracle)].argmax(-1)
                tot += 1
                hit += int(bool((pred == oracle.to(pred.device)).all()))
                s0, n_sk = int(spos[b]), int(slen[b])
                if s0:                     # the name is scored where it is written
                    sp = lg[b, s0 - 1: s0 - 1 + n_sk].argmax(-1)
                    sk_tot += 1
                    sk_hit += int(bool((sp == ids_c[b, s0: s0 + n_sk]
                                        .to(sp.device)).all()))
        out[mode] = round(hit / tot, 4)
        out["n_" + mode] = tot
        if sk_tot:
            out["skill_" + mode] = round(sk_hit / sk_tot, 4)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--emb_std", type=float, default=0.02)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--log")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true",
                    help="score --out with the current metric and stop, so a "
                         "repaired control can be read against an existing arm")
    ap.add_argument("--phrasing_mix", default="0",
                    help="comma list of instruction phrasings to train on; a "
                         "single entry reproduces the arm §109 read")
    ap.add_argument("--phrasing_held_out", type=int, default=1,
                    help="phrasing index only the `unseen` mode scores")
    ap.add_argument("--skill_step", action="store_true",
                    help="write the skill name between the instruction and the "
                         "answer and supervise it, so identifying the task earns "
                         "credit even when the answer is wrong; off by default")
    ap.add_argument("--skill_const", action="store_true",
                    help="control for --skill_step: write one fixed name on "
                         "every row, so the supervised span carries no "
                         "information about which task the row is in")
    ap.add_argument("--name_rep", type=int, default=1,
                    help="with --name_set, write the label byte this many "
                         "times; 5 matches the supervised bytes a spelled name "
                         "gets, which separates closedness from supervision")
    ap.add_argument("--name_set", action="store_true",
                    help="with --skill_step, write the name as one byte "
                         "indexing TASKS (a closed 6-way choice) instead of its "
                         "spelling, so naming is one byte to get right rather "
                         "than 3..7")
    ap.add_argument("--multi_byte", type=int, default=1,
                    help="predict this many bytes per forward call, adding "
                         "(K-1)*d depth vectors behind the tied output head; 1 "
                         "adds nothing and leaves the arm byte-identical")
    ap.add_argument("--mb_w", type=float, default=0.5,
                    help="with --multi_byte, weight of the nearest extra offset, "
                         "decayed by offset; a choice, so it is written into the "
                         "checkpoint rather than buried in the head")
    a = ap.parse_args()

    train_phr = tuple(int(v) for v in a.phrasing_mix.split(",") if v.strip())
    if a.phrasing_held_out in train_phr:
        raise SystemExit(
            "--phrasing_held_out %d is inside --phrasing_mix %s, so unseen "
            "would score a wording that was trained"
            % (a.phrasing_held_out, a.phrasing_mix))
    used = train_phr + (a.phrasing_held_out,)
    if max(used) >= min(len(p) for p in PHRASE.values()):
        raise SystemExit("phrasing index out of range: %s" % (used,))

    global SKILL, SKILL_CONST, NAME_SET, NAME_REP
    SKILL = bool(a.skill_step)
    SKILL_CONST = bool(a.skill_const)
    NAME_SET = bool(a.name_set)
    NAME_REP = max(1, int(a.name_rep))
    if SKILL_CONST and not SKILL:
        raise SystemExit("--skill_const only means something with --skill_step")
    if NAME_SET and not SKILL:
        raise SystemExit("--name_set only means something with --skill_step")
    ev = dict(train_phr=train_phr, held_out=a.phrasing_held_out)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build(a.window, emb_std=a.emb_std)
    MB = max(1, int(a.multi_byte))
    MB_W = float(a.mb_w)
    mb_param = mbhead.build(model, MB, MB_W) if MB > 1 else 0
    nparam = sum(p.numel() for p in model.parameters())

    def log(rec):
        print(json.dumps(rec), flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps(rec) + "\n")

    if a.eval_only:
        if not a.out:
            raise SystemExit("--eval_only needs --out to point at a checkpoint")
        ck = torch.load(a.out, map_location=DEV)
        # the head's parameters live in the checkpoint, so the flag has to name
        # the width it was trained at rather than whatever this call defaults to
        if int(ck.get("multi_byte", 1)) != MB:
            raise SystemExit("--multi_byte %d but the checkpoint trained %d"
                             % (MB, int(ck.get("multi_byte", 1))))
        model.load_state_dict(ck["model"])
        # a checkpoint that recorded its own phrasings is scored under them, so a
        # mix arm cannot be read with the single-wording default and report a
        # wording it was trained on as `unseen`
        if "phrasing_mix" in ck:
            ev = dict(train_phr=tuple(ck["phrasing_mix"]),
                      held_out=ck["phrasing_held_out"])
        # the skill step changes what the row contains, so a checkpoint that
        # named its skills must be scored with the step on or every mode reads
        # as if the name were absent
        if "skill_step" in ck:
            SKILL = bool(ck["skill_step"])
        # the control arm writes a fixed name, so scoring it with the real names
        # on would compare the written span against bytes the row never contains
        SKILL_CONST = bool(ck.get("skill_const", False))
        NAME_SET = bool(ck.get("name_set", False))
        NAME_REP = int(ck.get("name_rep", 1))
        log({"stage": "final", "eval_only": True, "ckpt": a.out,
             "phrasing_used": ev,
             "acc": evaluate(model, a.seq, a.eval_n, **ev),
             "params": nparam, "elapsed_s": 0.0})
        return

    log({"stage": "init", "params": nparam, "window": a.window, "seq": a.seq,
         "batch": a.batch, "lr": a.lr, "steps": a.steps, "emb_std": a.emb_std,
         "tasks": list(TASKS), "marks": [MARK_Q, MARK_A, MARK_E],
         "phrasing_train": train_phr[0], "phrasing_mix": list(train_phr),
         "phrasing_held_out": a.phrasing_held_out, "skill_step": SKILL,
         "skill_const": SKILL_CONST, "name_set": NAME_SET,
         "name_rep": NAME_REP, "multi_byte": MB, "mb_param": mb_param,
         "mb_w": MB_W})

    log({"stage": "eval", "step": 0, "acc": evaluate(model, a.seq,
                                                    min(a.eval_n, 16), **ev)})

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        # one phrasing draws nothing, so the single-wording arm reproduces
        # exactly; a mix draws one wording per example
        specs = [(TASKS[i % 6], rng,
                  train_phr[0] if len(train_phr) == 1
                  else int(train_phr[int(rng.integers(0, len(train_phr)))]),
                  "honest", None) for i in range(a.batch)]
        ids, mask, _ = build_rows(specs, a.seq)
        ids, mask = ids.to(DEV), mask.to(DEV)
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        lg = forward(model, ids)
        loss = answer_loss(lg, ids, mask)
        mb_aux = None
        if MB > 1:
            # Offset 1 IS the trunk head, so the auxiliary term carries only the
            # extra offsets and the loss above is untouched: the arm differs
            # from the K=1 arm by what the model is asked to say, not by what
            # the next-byte target is.
            aux, mb_aux = model.mb.loss(mbhead.hidden(model), model.emb.weight,
                                        ids, mask)
            loss = loss + aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            rec = {"stage": "train", "step": step,
                   "loss": round(float(loss.detach()), 4), "lr": lr,
                   "elapsed_s": round(time.time() - t0, 1)}
            if mb_aux is not None:
                rec["mb_aux"] = mb_aux
            log(rec)
        if step % a.eval_every == 0:
            log({"stage": "eval", "step": step, "acc": evaluate(model, a.seq, a.eval_n, **ev)})
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    final = {"stage": "final", "acc": evaluate(model, a.seq, a.eval_n, **ev),
             "params": nparam, "elapsed_s": round(time.time() - t0, 1)}
    log(final)
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "window": a.window, "win_kv": 128, "tile": 1024,
                    "steps": a.steps, "acc": final["acc"],
                    "phrasing_mix": list(train_phr),
                    "phrasing_held_out": a.phrasing_held_out,
                    "skill_step": SKILL, "skill_const": SKILL_CONST,
                    "name_set": NAME_SET, "name_rep": NAME_REP,
                    "multi_byte": MB, "mb_w": MB_W}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
