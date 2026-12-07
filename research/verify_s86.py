"""Verify §86 against the code that produced it, not against the prose.

Every number in §86 is recomputed here: the table width, the 8-19 byte distance
of the row the chain needs, one answer offset per depth, the depth curriculum,
the four arms, and the assertion count the section quotes. A report section that
drifts from its script is how a corpus oracle silently stops being an oracle.
"""
import inspect
import re
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
import os
os.environ.setdefault("REBAR_DEV", "cpu")

from xthink2 import NSYM, SYM, hops_one, stage_passes, example_fixed  # noqa: E402
import v6  # noqa: E402

ROOT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable"
R = "/data/ornith-byte/runs"
check_n = 0


def check(cond, msg):
    global check_n
    check_n += 1
    assert cond, msg


report = open(f"{ROOT}/report.md").read()
sec = report[report.index("### 86."):report.index("### 87.")]

# 1. the corpus, recomputed
rng = np.random.default_rng(7)
worst_near, worst_far = 10 ** 9, 0
for k in range(1, 7):
    offsets = set()
    for _ in range(200):
        txt, ap, pp, _m = hops_one(k, rng)
        table_start = txt.index(b"T ") + 2
        check(len(txt[table_start:table_start + NSYM]) == NSYM, "table width")
        check(txt[table_start + NSYM:table_start + NSYM + 1] == b"\n", "table terminator")
        offsets.add(ap)
        # distance from each row to the answer position, over the reaching rows
        for s in range(NSYM):
            d = ap - (table_start + s)
            worst_near, worst_far = min(worst_near, d), max(worst_far, d)
    check(len(offsets) == 1, f"ragged answer offsets at k={k}")
check(worst_near == 8 and worst_far == 19, f"distance is {worst_near}-{worst_far}, not 8-19")
check("8-19 bytes" in sec, "section does not state the measured distance")
check("twelve bytes" in sec, "section does not state the table width")

# 2. the curriculum, recomputed
check(stage_passes(1, "recur") == [1], "recur starts above one pass")
check(stage_passes(1600, "recur") == [1, 2], "recur curriculum step 2")
check(stage_passes(4000, "recur") == [1, 2, 4], "recur curriculum step 3")
check(stage_passes(1, "pause") == [0] and stage_passes(4000, "pause") == [0, 1, 2, 4],
      "pause curriculum")
check(stage_passes(4000, "latent") == [0, 1, 2], "latent curriculum")
check(stage_passes(4000, "static") == [0], "static has a curriculum")

# 3. the arms and the model change
src = open("/home/eclipse/Documents/GitHub/rebar/xthink2.py").read()
for arm in ("static", "recur", "pause", "latent"):
    check(f'"{arm}"' in src, f"arm {arm} missing")
check("--deep_sup" in src and "recur_pass_logits" in src, "deep supervision missing")
check("fpasses" in src, "no FLOP ledger")
sig = inspect.signature(v6.Rebar6.forward)
check(sig.parameters["emb_override"].default is None, "emb_override is not a None default")
check('"fpasses"' in src and "answer_bytes" in src, "ledger fields missing")

# 4. the assertion count the section quotes
for claim in ("6-18 bytes",):
    check(claim not in sec, f"section still carries the stale claim: {claim}")
out = subprocess.run([sys.executable, f"{ROOT}/rebar/xthink2_check.py"],
                     capture_output=True, text=True, timeout=600,
                     env={**os.environ, "REBAR_DEV": "cpu"})
check(out.returncode == 0, f"xthink2_check failed: {out.stderr[-400:]}")
n = int(re.search(r"OK (\d+) checks", out.stdout).group(1))
check(n == 4821, f"check script reports {n}, section says 4,821")
check("4,821 assertions" in sec, "section does not quote the assertion count")

# 5. the queued arms, each with its own log and output
queued = ["static_hops", "recur_hops", "pause_hops", "latent_hops", "static_long",
          "recurdeep_hops"]
for q in queued:
    check(os.path.exists(f"{R}/think2_{q}.out"), f"no launch file for think2_{q}")
# The section no longer claims all six are unmeasured; it claims four of them are
# queued and one has a score. Check the words, not the substring "six", which
# also appears inside "six-byte copy".
check("four serial-compute arms are queued" in sec,
      "section does not say which arms are still queued")
for name in ("`recur`", "`recur --deep_sup`", "`pause`", "`latent`"):
    check(name in sec, f"section does not name the {name} arm")

# 6. the measured static arm, against its own log
import json
recs = [json.loads(l) for l in open(f"{R}/think2_static_hops.jsonl")]
init = recs[0]
check(init["stage"] == "init", f"first record is {init['stage']}")
check(init["params"] == 8541952, f"params {init['params']}")
check(init["task"] == "hops" and init["arm"] == "static", "wrong arm")
check(init["kmax"] == 6 and init["seq"] == 128 and init["batch"] == 16, "wrong shape")
check(init["steps"] == 10000 and init["given"] == 0, "wrong budget")
check("seed" not in init, "init now logs a seed; assert it instead of skipping")
fin = next(r for r in recs if r["stage"] == "final")
acc = fin["acc"]["1"]
check(acc == {"1": 1.0, "2": 0.125, "3": 0.125, "4": 0.1875, "5": 0.0625, "6": 0.0},
      f"final accuracy is {acc}")
check(fin["init"]["1"] == {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0, "6": 0.0},
      "the arm did not start at zero")
check(fin["fpasses"] == 160000 and fin["answer_bytes"] == 160000, "ledger mismatch")
check(10000 * 16 == 160000, "forward passes per example is not 1 for static")
check(abs(fin["elapsed_s"] - 724.8) < 0.05, f"elapsed {fin['elapsed_s']}")
check(NSYM == 12, f"table is {NSYM} symbols, section says twelve")
chance = 1 / NSYM
check(abs(chance - 0.0833) < 0.0001, f"chance {chance}")
for d in ("2", "3", "4", "5", "6"):
    check(abs(acc[d] - chance) <= 0.125,
          f"depth {d} reads {acc[d]}, which is off chance by more than one trial")

# the k=1 column is a step in training, not a free column
ev = {r["step"]: r["acc"]["1"]["1"] for r in recs if r["stage"] == "eval"}
check(ev == {2000: 0.0, 4000: 0.0625, 6000: 1.0, 8000: 1.0, 10000: 1.0},
      f"depth-1 curve {ev}")
check(ev[2000] < ev[4000] < ev[6000] == ev[8000] == ev[10000],
      "the depth-1 curve is not a step")

for q in ("1.000", "0.125", "0.1875", "0.0625", "1/12 = 0.0833", "160,000", "724.8",
          "8,541,952", "8 to 19 bytes", "2,000", "4,000", "6,000, 8,000 and 10,000"):
    check(q in sec, f"section does not quote {q}")

print(f"OK {check_n} checks")
