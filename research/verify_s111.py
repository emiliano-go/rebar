"""Verify §111: the wording curve saturates, and the margin is measured.

Three arms are re-derived by loading their checkpoints. The new arm is scored
under the phrasing list stored inside its own checkpoint, which is both the read
and the proof that a mix arm cannot be silently re-read under the single-wording
default.

The central claim is a bound, not a direction: the seven-wording held-out score
must sit *inside* one combined standard error of the four-wording score and must
not exceed it. A verifier that only asked "did it go up" would pass on noise in
either direction.

Two supporting claims are checked because they are what makes the plateau a
findable fact rather than a shrug: the task prior must rise monotonically with
the number of wordings, and the trained cue must stay free at 1.0000 throughout.
"""

import json
import math
import os
import sys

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
    model = x.build(128, emb_std=0.02)
    model.load_state_dict(torch.load(path, map_location=x.DEV)["model"])
    return model


def score(path, train_phr, held):
    return x.evaluate(load(path), 128, N, train_phr=train_phr, held_out=held)


def close(got, want, tol=0.0005):
    return abs(got - want) <= tol


# ------------------------------------------- 1. the checkpoint carries its list
ck8 = torch.load(os.path.join(RUNS, "talk_mix8.pt"), map_location=x.DEV)
check(ck8.get("phrasing_mix") == [0, 1, 2, 3, 5, 6, 7],
      "the seven-wording arm must record the wordings it trained, got %r"
      % (ck8.get("phrasing_mix"),))
check(ck8.get("phrasing_held_out") == 4,
      "the arm must record that wording 4 was held out")
check(ck8.get("steps") == 8000, "the arm must record 8,000 steps")

# --------------------------------------------- 2. three arms, one probe, one n
a1 = score(os.path.join(RUNS, "talk1.pt"), (0,), 1)
a4 = score(os.path.join(RUNS, "talk_mix.pt"), (0, 1, 2, 3), 4)
a8 = score(os.path.join(RUNS, "talk_mix8.pt"), tuple(ck8["phrasing_mix"]), 4)

for label, acc, want_u, want_ab in (
        ("talk1", a1, 0.0990, 0.0191),
        ("talk_mix", a4, 0.4896, 0.0729),
        ("talk_mix8", a8, 0.4635, 0.0833)):
    check(close(acc["honest"], 1.0), "%s honest must read 1.0000" % label)
    check(close(acc["swap"], 1.0), "%s swap must read 1.0000" % label)
    check(close(acc["unseen"], want_u),
          "%s unseen must read %.4f, got %.4f" % (label, want_u, acc["unseen"]))
    check(close(acc["absent"], want_ab),
          "%s absent must read %.4f, got %.4f" % (label, want_ab, acc["absent"]))
    check(acc["n_honest"] == 6 * N and acc["n_unseen"] == 6 * N,
          "%s must be read at %d draws per mode" % (label, 6 * N))

# --------------------------------------------------- 3. the claim is a bound
se = math.sqrt(a4["unseen"] * (1 - a4["unseen"]) / (6 * N)
               + a8["unseen"] * (1 - a8["unseen"]) / (6 * N))
check(a8["unseen"] <= a4["unseen"],
      "seven wordings must not exceed four on the held-out probe: %.4f vs %.4f"
      % (a8["unseen"], a4["unseen"]))
check(abs(a4["unseen"] - a8["unseen"]) <= se,
      "the four-to-seven difference of %.4f must sit inside one combined "
      "standard error of %.4f" % (abs(a4["unseen"] - a8["unseen"]), se))
check(a4["unseen"] - a1["unseen"] > 5 * se,
      "one wording to four must move the probe by far more than the noise: "
      "%.4f" % (a4["unseen"] - a1["unseen"]))

# ------------------------------------------------- 4. the prior rises, the cue does not
check(a1["absent"] < a4["absent"] < a8["absent"],
      "the task prior must rise monotonically with the number of wordings: "
      "%.4f, %.4f, %.4f" % (a1["absent"], a4["absent"], a8["absent"]))

# ------------------------------------------------------- 5. the family itself
seen = {}
for task in x.TASKS:
    words = x.PHRASE[task]
    check(len(words) == 8, "%s must carry eight wordings, found %d"
          % (task, len(words)))
    check(len(set(words)) == len(words), "%s must not repeat a wording" % task)
    for w in words:
        check(b"%s" in w, "%s wording %r must carry the payload slot" % (task, w))
        first = w.split(b" ")[0]
        check(first not in seen or seen[first] == task,
              "leading word %r is shared by %s and %s"
              % (first, seen.get(first), task))
        seen[first] = task
check(len(seen) == 48, "six skills times eight wordings must give 48 cues, got %d"
      % len(seen))

# ------------------------------------------------------- 6. the flat tail
rows = [json.loads(line) for line in open(os.path.join(RUNS, "talk_mix8.jsonl"))
        if '"eval"' in line]
tail = [r["acc"]["unseen"] for r in rows if r["step"] in (6000, 7000, 8000)]
check(len(tail) == 3, "the arm must have three evals past step 5,000")
check(max(tail) - min(tail) <= 0.04,
      "the tail must be flat: %r" % (tail,))
first = [r["acc"]["unseen"] for r in rows if r["step"] == 1000][0]
check(tail[-1] - first > 0.3,
      "held-out accuracy must climb clear of its step-1,000 value: %.4f" % tail[-1])

# --------------------------------------------------------------- 7. the prose
doc = open(REPORT, encoding="utf-8").read()
body = doc[doc.index("### 111."):doc.index("\n- **G82**", doc.index("### 111."))]
for phrase in ("The wording curve saturates",
               "so the limit is the model and not the family",
               "byte-identical",
               "0.4896",
               "0.4635",
               "Three more wordings, 75% more distinct cue strings",
               "a *floor* for seven wordings",
               "0.0191 \u2192 0.0729 \u2192 0.0833",
               "verify_s111.py"):
    check(phrase in body, "the section must state %r" % (phrase,))
check(doc.count("### 111.") == 1, "the section must appear exactly once")
check("- **G82** (answered by \u00a7111, residual)" in doc,
      "G82 must be recorded as answered with its residual named")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
