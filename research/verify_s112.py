"""Verify §112: a predicted skill name is the route to a reworded instruction.

The section's whole claim rests on a measurement this file has to make for
itself, because `evaluate` cannot make it: the answer it scores sits behind a
prefix that already contains the *true* skill name. So every arm here is read
three ways at once,

  label        -- the model's own greedy name for this instruction
  answer_true  -- the answer with the true name in the prefix (what §109-§111 report)
  answer_self  -- the answer with the name the model wrote itself
  answer_wrong -- the answer with a same-length name from another task

and the checks are built so that a plateau, a teacher-forcing artefact and a
decorative label each fail a specific one of them.

The control arm is identical in every respect except that its supervised span
always contains the same name, which makes "a supervised span helps" and "the
task name helps" separable.
"""

import json
import math
import os
import sys

import numpy as np
import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
import xtalk as x  # noqa: E402

REPORT = os.path.join(REBAR, "..", "report.md")
RUNS = "/data/ornith-byte/runs"
N = 96

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


def load(path):
    ck = torch.load(path, map_location=x.DEV)
    x.SKILL = bool(ck.get("skill_step", False))
    x.SKILL_CONST = bool(ck.get("skill_const", False))
    model = x.build(128, emb_std=0.02)
    model.load_state_dict(ck["model"])
    return model, ck


def se(p, n):
    return math.sqrt(p * (1.0 - p) / n)


def sd2(p1, p2, n=576):
    """The standard error of a difference between two proportions.

    Variances add; standard errors do not. Adding the two SEs directly would
    widen every bound below by about 5x and pass a claim that is wrong.
    """
    return math.sqrt(se(p1, n) ** 2 + se(p2, n) ** 2)


@torch.no_grad()
def pipeline(model, n_per=96, seed=11, train_phr=0, held=4, wrong=True):
    """Every mode, read as label / answer_true / answer_self / answer_wrong.

    The splices are batched: one forward per task carries all n_per rows with
    their own predicted names written in, then one more with a foreign name.
    Done per row it is 96x the work and overran the suite's timeout.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    out = {}
    for mode in ("honest", "unseen", "swap", "absent"):
        phr = held if mode == "unseen" else train_phr
        eff = "honest" if mode == "unseen" else mode
        tasks = x.LETTER_TASKS if mode == "swap" else x.TASKS
        lab = lab_n = a_true = a_self = w_hit = w_n = 0
        for task in tasks:
            specs = [(task, rng, phr, eff, None) for _ in range(n_per)]
            ids, _m, apos, spos, slen = x.build_rows_spans(specs, 128)
            ids_c = ids.cpu()
            ids = ids.to(x.DEV)
            lg = x.forward(model, ids)
            rows_self, rows_wrong = ids.clone(), ids.clone()
            ends, foreign = [], []
            for b in range(n_per):
                ap = int(apos[b])
                ends.append((ap, int((ids_c[b] == x.MARK_E).nonzero()[0])))
                s0, n_sk = int(spos[b]), int(slen[b])
                alts = [t for t in tasks
                        if t != task and len(x.skill_label(t)) == n_sk]
                # drawn for every row that has a name, whatever `wrong` says, so
                # that both arms are scored on the same payloads
                pick = alts[int(rng.integers(0, len(alts)))] if alts else None
                if not s0:
                    foreign.append(None)
                    continue
                rows_self[b, s0:s0 + n_sk] = lg[b, s0 - 1:s0 - 1 + n_sk].argmax(-1)
                if not wrong or pick is None:
                    foreign.append(None)
                    continue
                foreign.append(True)
                rows_wrong[b, s0:s0 + n_sk] = torch.tensor(
                    list(x.skill_label(pick)), dtype=ids.dtype, device=ids.device)
            lg_self = x.forward(model, rows_self)
            lg_wrong = x.forward(model, rows_wrong) if any(foreign) else lg
            for b in range(n_per):
                ap, end = ends[b]
                oracle = ids_c[b, ap:end + 1].to(x.DEV)
                sl = slice(ap - 1, ap - 1 + len(oracle))
                a_true += int(bool((lg[b, sl].argmax(-1) == oracle).all()))
                a_self += int(bool((lg_self[b, sl].argmax(-1) == oracle).all()))
                if foreign[b]:
                    w_n += 1
                    w_hit += int(bool((lg_wrong[b, sl].argmax(-1) == oracle).all()))
                s0, n_sk = int(spos[b]), int(slen[b])
                if not s0:
                    continue
                lab_n += 1
                lab += int(bool((lg[b, s0 - 1:s0 - 1 + n_sk].argmax(-1)
                                 == ids_c[b, s0:s0 + n_sk].to(x.DEV)).all()))
        out[mode] = dict(
            n_label=lab_n,
            label=lab / lab_n if lab_n else None,
            answer_true=a_true / (n_per * len(tasks)),
            answer_self=a_self / n_per / len(tasks),
            n_wrong=w_n,
            answer_wrong=w_hit / w_n if w_n else None,
        )
    return out


# ------------------------------------------------ 1. the code, before the model
x.SKILL, x.SKILL_CONST = False, False
row_off, s0_off, _sl = x.example("upper", np.random.default_rng(0), 0,
                                 payload=b"abcd")
check(s0_off == 0, "with the step off there is no skill span")
check(x.MARK_S not in row_off, "with the step off no skill marker may be written")
x.SKILL, x.SKILL_CONST = True, False
row_on, s0_on, sl_on = x.example("upper", np.random.default_rng(0), 0,
                                 payload=b"abcd")
check(bytes(row_on[s0_on:s0_on + sl_on]) == b"upper",
      "with the step on the row must carry the task name")
x.SKILL_CONST = True
row_c, s0_c, sl_c = x.example("upper", np.random.default_rng(0), 0,
                              payload=b"abcd")
check(bytes(row_c[s0_c:s0_c + sl_c]) == b"repeat",
      "the control must write one fixed name, not the task name")
check(x.skill_label("add") == x.skill_label("reverse"),
      "the control must give every task the same name")

# --------------------------------------------------------------- 2. the arms
m, ck = load(os.path.join(RUNS, "talk_skill.pt"))
check(ck.get("skill_step") is True and not ck.get("skill_const"),
      "talk_skill must record the real name, got %r/%r"
      % (ck.get("skill_step"), ck.get("skill_const")))
check(ck.get("steps") == 8000, "talk_skill must record 8,000 steps")
check(ck.get("phrasing_mix") == [0, 1, 2, 3, 5, 6, 7],
      "talk_skill must train seven wordings, got %r" % (ck.get("phrasing_mix"),))
check(ck.get("phrasing_held_out") == 4, "talk_skill must hold out wording 4")
res = pipeline(m, N)

hon, uns, ab, sw = res["honest"], res["unseen"], res["absent"], res["swap"]
check(abs(hon["label"] - 1.0) <= 0.0005, "the trained cue's name must read 1.0000")
check(abs(hon["answer_self"] - 1.0) <= 0.0005,
      "the trained cue must answer from its own name, got %.4f"
      % hon["answer_self"])
check(hon["answer_wrong"] == 0.0,
      "a wrong name on a trained cue must break the answer, got %.4f"
      % hon["answer_wrong"])

check(abs(uns["answer_true"] - 0.9983) <= 0.0005,
      "unseen with the true name must read 0.9983, got %.4f" % uns["answer_true"])
check(abs(uns["label"] - 0.3698) <= 0.001,
      "unseen label accuracy must read 0.3698, got %.4f" % uns["label"])
check(abs(uns["answer_self"] - 0.6476) <= 0.001,
      "unseen from the model's own name must read 0.6476, got %.4f"
      % uns["answer_self"])
check(uns["answer_wrong"] == 0.0,
      "a wrong name on the held-out cue must break the answer, got %.4f"
      % uns["answer_wrong"])
check(ab["label"] > 1.0 / 6, "even an instruction-free row names a skill above chance")
check(ab["answer_true"] < 0.1,
      "with no instruction the answer must stay near zero, got %.4f"
      % ab["answer_true"])

# ------------------------------------- 3. the gain is real and it is not the 0.99
BASE = 0.4635          # talk_mix8, same steps, same seven wordings, no name
check(uns["answer_self"] > BASE + 5 * sd2(BASE, uns["answer_self"]),
      "the pipeline must beat the unlabelled arm by far more than noise: %.4f "
      "against %.4f" % (uns["answer_self"], BASE))
check(uns["answer_true"] - uns["answer_self"] > 0.3,
      "teacher-forcing the name must inflate the score by more than 0.3, got "
      "%.4f" % (uns["answer_true"] - uns["answer_self"]))
check(uns["label"] < uns["answer_self"],
      "naming the task must be the harder half, or the story is wrong: %.4f "
      "label against %.4f answer" % (uns["label"], uns["answer_self"]))
check(uns["answer_self"] < uns["answer_true"] - 3 * sd2(uns["answer_true"], uns["answer_self"]),
      "the inflation must be larger than the noise on the teacher-forced read")

# ------------------------------------------------------- 4. the budget control
sixteen = json.loads(open(os.path.join(RUNS, "talk_mix8_16k_read.jsonl")).readlines()[-1])
u16 = sixteen["acc"]["unseen"]
check(sixteen["acc"]["n_unseen"] == 576,
      "the 16,000-step arm must be read at 576 draws")
check(abs(u16 - 0.5000) <= 0.0005,
      "the 16,000-step arm must read 0.5000, got %.4f" % u16)
check(abs(u16 - BASE) <= 2 * sd2(BASE, u16),
      "doubling the budget must stay inside two standard errors of the 8,000-step "
      "arm: %.4f against %.4f" % (u16, BASE))
check(u16 - BASE < 0.25 * (uns["answer_self"] - BASE),
      "doubling the budget must buy less than a quarter of what the name buys: "
      "%.4f against %.4f" % (u16 - BASE, uns["answer_self"] - BASE))

# ------------------------------------------------------- 5. the constant control
mc, ckc = load(os.path.join(RUNS, "talk_skillconst.pt"))
check(ckc.get("skill_const") is True, "the control must record a fixed name")
resc = pipeline(mc, N, wrong=False)
uc = resc["unseen"]
check(abs(uc["label"] - 1.0) <= 0.0005,
      "a fixed name must be predictable every time, got %.4f" % uc["label"])
check(abs(uc["answer_self"] - 0.4826) <= 0.001,
      "the control must read 0.4826, got %.4f" % uc["answer_self"])
check(uc["answer_self"] < uns["answer_self"] - 0.12,
      "a fixed name must not carry the gain: %.4f against %.4f"
      % (uc["answer_self"], uns["answer_self"]))
check(abs(uc["answer_self"] - BASE) <= 3 * sd2(BASE, uc["answer_self"]),
      "the control must land near the unlabelled arm, got %.4f against %.4f"
      % (uc["answer_self"], BASE))
check(abs(uc["answer_true"] - uc["answer_self"]) <= 0.0005,
      "a constant name must make the two columns identical, got %.4f and %.4f"
      % (uc["answer_true"], uc["answer_self"]))

# ------------------------------------------------------------------ 6. the probe
probe = open(os.path.join(RUNS, "probe_skill.out")).read()
within = float(probe.split("cosine    within")[1].split()[0])
between = float(probe.split("between")[1].split()[0])
held = float(probe.split("centroids (from")[1].split(":")[1].split("=")[1])
check(abs(within - 0.7120) <= 0.0005, "probe within must read 0.7120, got %s" % within)
check(abs(between - 0.1366) <= 0.0005, "probe between must read 0.1366, got %s" % between)
check(abs(held - 0.3194) <= 0.0005, "probe held-out must read 0.3194, got %s" % held)
check(between > 0.05,
      "the answer-decision state must be more skill-mixed than the unlabelled "
      "arms' 0.002, got %s" % between)
check(held > 1.0 / 6, "the held-out name must still be placed above chance")
check(held < 0.5119, "and below the trained mean, got %s" % held)

# ------------------------------------------------------------------- 7. the prose
doc = open(REPORT, encoding="utf-8").read()
start = doc.index("### 112.")
end = doc.index("\n- **G8", start) if "\n- **G8" in doc[start:] else len(doc)
body = doc[start:end]
for phrase in ("0.9983", "0.6476", "0.3698", "0.4635", "0.4826",
               "name is the route and not decoration",
               "teacher-forced", "0.3194"):
    check(phrase in body, "the section must state %r" % (phrase,))
check(doc.count("### 112.") == 1, "the section must appear exactly once")
check("§112 runs it" in doc, "§111 must point at the arm that closes its confound")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
