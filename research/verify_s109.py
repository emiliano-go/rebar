"""Verify §109: the repaired swap control, and what it actually reads.

Four things are checked without trusting the prose.

The two repaired runs are re-read from the persisted logs, so the numbers in the
section are the numbers the tool printed at both draw counts.

The old run is re-read too, to pin the contrast: `swap` and `absent` were 0.0
before the repair, and the section's claim is that those two columns were empty
rather than informative.

Every swap and absent row is re-derived from its own bytes: the target is
recomputed by solving the named task over the payload printed in the row. This
is the load-bearing check of the section — if a row's answer were not determined
by its own prompt, the repaired control would be as empty as the old one and
`swap` = 1.0000 would mean nothing.

The repaired code paths are pinned so the old uninformative shapes cannot come
back silently.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xtalk as x  # noqa: E402

RUNS = "/data/ornith-byte/runs"
REPORT = Path(__file__).resolve().parent.parent / "report.md"

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def finals(path):
    out = {}
    for line in open(path):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("stage") == "final":
            out.update(rec.get("acc", {}))
    return out


# ------------------------------------------------------------------ 1. the runs
RUNS_TO_CHECK = (
    ("talk1_fixed.jsonl",
     {"honest": 1.0, "unseen": 0.0990, "swap": 1.0, "absent": 0.0191,
      "n_honest": 576, "n_unseen": 576, "n_swap": 480, "n_absent": 576}),
    ("talk1_fixed160.jsonl",
     {"honest": 1.0, "unseen": 0.1115, "swap": 1.0, "absent": 0.0115,
      "n_honest": 960, "n_unseen": 960, "n_swap": 800, "n_absent": 960}),
)
for name, want in RUNS_TO_CHECK:
    got = finals("%s/%s" % (RUNS, name))
    for k, v in want.items():
        check(got.get(k) == v,
              "%s: %s must read %r, read %r" % (name, k, v, got.get(k)))

# swap covers the five letter tasks and absent covers all six, which is why the
# two denominators differ
for name, want in RUNS_TO_CHECK:
    got = finals("%s/%s" % (RUNS, name))
    check(got.get("n_swap", 0) > 0 and got.get("n_honest", 0) % got["n_swap"] == 0
          or got.get("n_swap") == got.get("n_honest") * 5 // 6,
          "%s: the swap denominator must be five sixths of the honest one" % name)

# --------------------------------------------------------------- 2. the old run
old = finals("%s/talk1.jsonl" % RUNS)
check(old.get("honest") == 1.0, "the old run's honest arm must read 1.0")
check(old.get("unseen") == 0.1094, "the old run's unseen arm must read 0.1094")
check(old.get("swap") == 0.0,
      "the old swap arm must read 0.0, because its target was undetermined")
check(old.get("absent") == 0.0,
      "the old absent arm must read 0.0, for the same reason")

# --------------------------------------- 3. every row determines its own target
def split_row(ids_row):
    vals = [int(v) for v in ids_row]
    q = vals.index(x.MARK_Q)
    a = vals.index(x.MARK_A)
    e = vals.index(x.MARK_E)
    return bytes(vals[q + 1:a]), bytes(vals[a + 1:e])


def named_task(instr):
    """The skill whose phrasing-0 template the instruction matches, and payload."""
    for t in x.LETTER_TASKS:
        prefix = x.PHRASE[t][0].split(b"%s")[0]
        if instr.startswith(prefix):
            return t, instr[len(prefix):]
    prefix = x.PHRASE["add"][0].split(b"%s")[0]
    if instr.startswith(prefix):
        return "add", instr[len(prefix):]
    return None, None


rng = np.random.default_rng(4404)
for mode in ("honest", "swap", "absent"):
    tasks = x.LETTER_TASKS if mode == "swap" else x.TASKS
    ids, mask, apos = x.build_rows(
        [(t, rng, 0, mode, None) for t in tasks for _ in range(8)], 128)
    for b in range(ids.shape[0]):
        instr, ans = split_row(ids[b])
        check(int(apos[b]) == ids[b].tolist().index(x.MARK_A) + 1,
              "%s row %d: apos must point at the first answer byte" % (mode, b))
        check(int(mask[b].sum()) == len(ans) + 1,
              "%s row %d: the mask must predict the answer and its terminator "
              "and nothing past them" % (mode, b))
        if mode == "absent":
            # no instruction: the payload itself is the whole prompt, and the
            # answer must be some task's solve over exactly that payload
            ok = any(x.solve(t, instr) == ans for t in x.TASKS
                     if t != "add" or b" " in instr)
            check(ok, "%s row %d: no task solves the printed payload to the "
                      "printed answer (%r -> %r)" % (mode, b, instr, ans))
        else:
            t, payload = named_task(instr)
            check(t is not None,
                  "%s row %d: the instruction must name a task (%r)"
                  % (mode, b, instr))
            if t is not None:
                check(x.solve(t, payload) == ans,
                      "%s row %d: %s over %r must give %r, gave %r"
                      % (mode, b, t, payload, x.solve(t, payload), ans))
                if mode == "swap":
                    check(t != "add",
                          "swap row %d: add must never be swapped, it has no "
                          "sibling task" % b)

# a swap row must not be a copy of the honest row: the skill differs from the one
# the payload was drawn for, which is what makes it a control
sw_ids, _sw_mask, _sw_apos = x.build_rows(
    [(t, rng, 0, "swap", None) for t in x.LETTER_TASKS], 128)
hon_ids, _h_mask, _h_apos = x.build_rows(
    [(t, rng, 0, "honest", None) for t in x.LETTER_TASKS], 128)
differs = 0
for b in range(sw_ids.shape[0]):
    t_sw, _p_sw = named_task(split_row(sw_ids[b])[0])
    t_ho, _p_ho = named_task(split_row(hon_ids[b])[0])
    differs += int(t_sw != t_ho)
check(differs >= 4,
      "a swap row must name a different skill from its honest twin, %d of 5 did"
      % differs)

# ------------------------------------------------------------ 4. the code pins
src = (Path(__file__).resolve().parent / "xtalk.py").read_text()
check("LETTER_TASKS = (" in src, "xtalk must name the letter-task family")
check("add" not in x.LETTER_TASKS, "add must not be in the letter family")
check('solve(other, payload)' in src,
      "a swap row must target the foreign task's own answer")
# behaviour, not the string: the row builders now share one assemble() helper,
# so pinning the old inline expression pinned an implementation rather than the
# fact that an absent row still contains the payload it is asked about
_ab_ids, _ab_mask, _ab_ap = x.build_rows(
    [("upper", None, 0, "absent", b"abcd")], 64)
_ab_row = bytes(_ab_ids[0][: int((_ab_ids[0] == x.MARK_E).nonzero()[0]) + 1]
                .tolist())
check(b"abcd" in _ab_row,
      "an absent row must carry the payload it is asked about, got %r"
      % (_ab_row,))
check("--eval_only" in src, "xtalk must expose --eval_only so a repair can be "
                           "re-scored without retraining")
check("target unchanged" not in src,
      "the old, undetermined target must not still be documented")
check("if `swap` scores within 0.1 of" not in src,
      "the falsifier written for the broken target must not still be documented")
check("def build_rows" in src and "elif mode == \"swap\"" in src,
      "both controls must still be built in one place")
check(x.VOCAB == 260 and x.MARK_Q == 1 and x.MARK_A == 2 and x.MARK_E == 3,
      "the mark bytes must be the free symbols 1, 2, 3")

# --------------------------------------------------------------- 5. the prose
doc = REPORT.read_text()
start = doc.index("### 109.")
body = doc[start:doc.index("\n- **G81**", start)]
check(doc.count("### 109.") == 1, "the section must appear once")
PHRASES = (
    "Instruction conditioning exists and is exact",
    "The swap column was 0.0 by construction",
    "1.0000",
    "0.0990",
    "0.1115",
    "0.0191",
    "0.0115",
    "The repair keeps one payload",
    "And it is lexical",
)
for p in PHRASES:
    check(p in body, "the section must state: %r" % p)
check("verify_s109.py" in body, "the section must name its verifier")
check("- **G68** (closed by §109)" in doc,
      "the ledger must record G68 as closed by this section")
check("- **G68** (open, queued, defined by §83)" not in doc,
      "the ledger must not still call G68 open")
check(doc.count("### 109.") == 1 and "### 108." in doc,
      "the new section must sit after the last one")

print("%d checks, %d failed" % (n, len(fails)))
for f in fails[:40]:
    print("  FAIL:", f)
sys.exit(1 if fails else 0)
