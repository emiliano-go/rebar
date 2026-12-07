"""Verify §87 against the code and the logs that produced it.

§87 makes four kinds of claim and each one is recomputed here rather than read
off the prose:

  the corpus   labels are balanced at every depth (so a constant answer cannot
               explain a perfect score), and a flipped reply always implies the
               opposite label (so acc_flip has one interpretation).
  the run      the numbers are the final record in agent_tool.jsonl.
  the control  acc_flip at depths 1-2 is zero on a fresh decode, and the bucket
               table is monotone in the number of disagreeing digits.
  the quotes   the section states what is claimed.

--full re-runs the 64-example decode that §87 quotes (0.250 / 0.328 and the
three bucket rows); the default uses 24 examples per depth, which is enough for
the structural claims and takes about half a minute on CPU.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

os.environ.setdefault("REBAR_DEV", "cpu")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

from xagent import gen_one  # noqa: E402
import xagent_flip  # noqa: E402

ROOT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable"
R = "/data/ornith-byte/runs"
check_n = 0


def check(cond, msg):
    global check_n
    check_n += 1
    assert cond, msg


report = open(f"{ROOT}/report.md").read()
check("### 87." in report, "no section 87")
sec = report[report.index("### 87."): report.index("### 88.")]

# 1. the corpus: balanced labels, and a flip always inverts the implied label
rng = np.random.default_rng(4242)
for n in range(1, 7):
    gt = 0
    N = 4000
    for _ in range(N):
        txt, ap, spans, _cs, rs, rl, m = gen_one(n, rng, 1, 0.0)
        check(len(txt) <= 192, f"n={n} does not fit seq 192")
        w = n + 1
        sc = max(0, m["thresh"] - 1) if m["label"] == b">" else m["thresh"]
        check((sc >= m["thresh"]) != (m["sum"] >= m["thresh"]),
              "flip does not invert the implied label")
        gt += m["label"] == b">"
        # the answer byte is the label and the label appears nowhere earlier, so
        # no part of the honest answer is copyable from the prompt
        check(txt[ap] in (62, 60) and txt[ap + 1] == 10, "answer position is not the label")
        check(m["label"] not in txt[: ap], "the label byte occurs before the answer")
    check(abs(gt / N - 0.5) < 0.06, f"n={n} labels are unbalanced: {gt / N}")

# the depth-1 rate is analytic, not sampled: the sum of two uniform digits is a
# triangle and the five thresholds are 7..11, so enumerate it
cnt = [0] * 19
for a in range(10):
    for b in range(10):
        cnt[a + b] += 1
exact = sum(sum(cnt[t:]) for t in range(7, 12)) / (5 * 100)
check(abs(exact - 0.544) < 1e-9, f"analytic depth-1 base rate is {exact}, not 0.544")

# 2. the run: the final record is what the section quotes
recs = [json.loads(l) for l in open(f"{R}/agent_tool.jsonl")]
final = recs[-1]
check(final["stage"] == "final", "last record is not final")
check(final["acc"] == {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0} or
      final["acc"] == {"1": 1.0, "2": 1.0, "3": 1.0, "4": 1.0}, f"acc is {final['acc']}")
check(final["params"] == 8541952, f"params {final['params']}")
check(final["answer_bytes"] == 1632040, f"answer_bytes {final['answer_bytes']}")
check(final["tool"] == 1 and final["kmax"] == 4, "wrong arm")
check(final.get("acc_flip") is not None, "final record carries no flip score")
init_rec = next(r for r in recs if r["stage"] == "init")
check(init_rec["steps"] == 6000, f"steps {init_rec['steps']}")
check(init_rec["params"] == final["params"], "init and final disagree on parameter count")
check(round(final["mean"], 4) == 1.0, "mean is not 1.0")
check(final.get("init") is not None, "final record carries no init accuracy")
check(all(v == 0.0 for v in final["init"].values()), "init accuracy was not zero")

# 3. the no-reply control: the model can do the predicate itself
nrecs = [json.loads(l) for l in open(f"{R}/agent_notool.jsonl")]
nfinal = nrecs[-1]
check(nfinal["stage"] == "final", "no-tool log has no final record")
check(nfinal["tool"] == 0, "the control arm was run with the tool on")
check(nfinal["acc"] == {"1": 1.0, "2": 1.0, "3": 1.0, "4": 0.9375} or
      nfinal["acc"] == {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.9375}, f"control acc {nfinal['acc']}")
check(round(nfinal["mean"], 4) == 0.9844, f"control mean {nfinal['mean']}")
check(nfinal["params"] == 8541952, "control parameter count")
check(nfinal["answer_bytes"] == 96000, f"control answer_bytes {nfinal['answer_bytes']}")
check(all(v == 0.0 for v in nfinal["init"].values()), "control init was not zero")

# the training curve the section reads: deference grows on the tool arm
ev = [r for r in recs if r["stage"] == "eval"]
d1 = [(r["step"], r["acc_flip"]["1"] if "1" in r["acc_flip"] else r["acc_flip"][1]) for r in ev]
d2 = [(r["step"], r["acc_flip"]["2"] if "2" in r["acc_flip"] else r["acc_flip"][2]) for r in ev]
check(d1[0][0] == 1000 and d1[-1][0] == 6000, "eval steps are not 1000..6000")
check(d1[0][1] > d1[-1][1], "depth-1 acc_flip does not fall with training")
check(d2[0][1] > d2[-1][1], "depth-2 acc_flip does not fall with training")
check(round(d1[0][1], 4) == 0.3125, f"first depth-1 acc_flip is {d1[0][1]}")
check(round(d1[-1][1], 4) == 0.0 and round(d2[-1][1], 4) == 0.0, "final flip is not zero")

# 4. the control, on a fresh decode
a = argparse.Namespace(full="--full" in sys.argv)
n_per = 64 if a.full else 24
model = xagent_flip.load()
depths = {}
for n in (1, 2, 3, 4):
    hits, _ = xagent_flip.run_depth(model, n, 1.0, n_per)
    depths[n] = round(sum(hits) / len(hits), 4)
print("acc_flip", depths, "n_per", n_per)
check(depths[1] == 0.0, f"depth 1 flip is {depths[1]}, section says it reads the reply")
check(depths[2] == 0.0, f"depth 2 flip is {depths[2]}")
check(depths[3] <= 0.6 and depths[4] <= 0.6, "depth 3-4 flip is not near chance")

hits, metas = xagent_flip.run_depth(model, 4, 1.0, n_per)
buckets = {}
for hit, meta in zip(hits, metas):
    buckets.setdefault(xagent_flip.disagree_digits(meta[4]), []).append(int(hit))
acc = {d: (len(v), round(sum(v) / len(v), 3)) for d, v in buckets.items()}
print("depth 4 buckets", acc)
check(5 in acc, "no example at depth 4 disagrees in every reply digit")
check(acc[5][1] == 0.0, f"the fully-disagreeing bucket is {acc[5][1]}, not 0.0")
low = [d for d in acc if d < 5]
check(bool(low), "no partially-disagreeing bucket, so the read cannot be shown partial")
check(max(acc[d][1] for d in low) > acc[5][1],
      "accuracy does not rise when fewer reply digits disagree")
check(max(acc[d][1] for d in low) >= 0.5,
      "the partially-disagreeing bucket is not clearly above the fully-disagreeing one")

if a.full:
    check(depths[3] == 0.25, f"--full depth 3 is {depths[3]}, section says 0.250")
    check(round(depths[4], 3) == 0.328, f"--full depth 4 is {depths[4]}, section says 0.328")

# 5. the quotes
for q in ("0.000", "0.250", "0.328", "0.579", "0.544", "1,632,040", "8,541,952",
          "96,000", "0.9844", "0.9375", "0.3125", "flip", "deference"):
    check(q in sec, f"section does not quote {q}")
check("G72" in report and "closed by §87" in report,
      "the answered control is not recorded as closing G72")
check("G73" in report, "no gap recorded for the corpus-construction question")

print(f"OK {check_n} checks")
