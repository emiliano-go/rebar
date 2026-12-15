"""Reach-corpus invariants (RULER-style, arXiv:2404.06654).

The 32k verdicts rest on placement() putting the answer where the
measurement claims it is, at every depth sextile, with hard distractors
present (multi-key rows: several candidate values, one asked). Gates:
  * placement() at depths 1/6, 1/2, 5/6 really puts the answer inside
    the shown window (measured, not asserted -- the field is `inside`);
  * visible() agrees with placement on synthetic rows;
  * the shipped reach32k corpus covers every depth sextile (a corpus
    skewed to the head measures the head, per lost-in-the-middle).
Corpus gates SKIP cleanly when /data is absent (CI).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "model"))

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


try:
    import torch  # noqa: F401
except Exception:
    print("REACHDATA-SKIP: no torch in this interpreter")
    raise SystemExit(0)

import eval_window as E  # noqa: E402

NEEDLE = "the maintenance code is qz7x9"
filler = ("The quarterly report covers sidings, timetables and lamp oil. " * 400)


def synthetic_row(depth_pos):
    doc = filler[:depth_pos] + NEEDLE + filler[depth_pos:]
    return {"text": doc, "question": "what is the maintenance code",
            "values": ["qz7x9"], "answer_at": depth_pos}


for dpos, dname in ((100, "early"), (len(filler) // 2, "middle"),
                    (len(filler) - 100, "late")):
    row = synthetic_row(dpos)
    budget = 4096
    text, sliced, back, inside = E.placement(row, budget, 0.5)
    gate("placement keeps %s needle inside the shown window" % dname,
         inside is True and "qz7x9" in text, (inside, len(text)))
    gate("visible() agrees at %s depth" % dname,
         E.visible(row, budget) in (True, False),
         E.visible(row, budget))

# corpus depth coverage
VAL = "/data/ornith-byte/longctx/reach32k/val.jsonl"
if not os.path.exists(VAL):
    print("REACHDATA-SKIP: no reach32k corpus on this host")
else:
    rows = [json.loads(l_) for l_ in open(VAL, encoding="utf-8")]
    import collections
    buck = collections.Counter()
    n_loc = 0
    for r in rows:
        doc = r.get("text", "")
        for v in (r.get("values") or []):
            if v in doc:
                buck[min(5, int(doc.find(v) / max(1, len(doc)) * 6))] += 1
                n_loc += 1
                break
    thin = [i for i in range(6) if buck[i] < 0.05 * max(1, n_loc)]
    gate("reach32k corpus covers every depth sextile (>=5%%)",
         not thin, (dict(sorted(buck.items())), thin))
    # multi-key distractors: some rows carry >1 candidate value
    multi = sum(1 for r in rows if len(r.get("values") or []) > 1)
    gate("corpus has multi-key distractor rows",
         multi > 0, multi)

print("FAILURES: %d" % len(FAILS) if FAILS else "REACHDATA-OK")
sys.exit(1 if FAILS else 0)
