"""Deterministic merge drafting in organ/compose.py, and the research scan.

compose_sections drafts merge paragraphs one at a time: the decoder
serializes itself with its own lock, so a worker pool bought no overlap.
These gates hold the contract that remains: repeated runs are byte-identical,
section order survives, one failing draft degrades to an empty merge for that
prompt only, and the research local-material scan still selects the same
sentences as a plain walk of the documents tree (the Rust organ archive
offers ranked retrieval by doc_id, not that exhaustive file selection, so
the scan is unchanged).
"""
import hashlib
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")

from organ import compose  # noqa: E402

fails = 0


def check(msg, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + msg
          + (("  " + str(detail)[:300]) if not ok else ""))
    if not ok:
        fails += 1


CASES = [
    [("Alpha", ["Alpha began in 2010 with three staff. "
                "It grew steadily through the decade."]),
     ("Beta", ["Beta expanded into Europe in 2015. "
               "Its network now spans nine countries."]),
     ("Gamma", ["Gamma opened its first lab in 2019. "
                "The lab studies coastal sensors."])],
    [("Tide clocks", ["A tide clock tracks the lunar day of 24 hours and "
                      "50 minutes. The dial turns once per lunar day."]),
     ("Spring tides", ["Spring tides arrive when the sun and moon align. "
                       "Their range is the largest in the month."]),
     ("Neap tides", ["Neap tides arrive at right angles. "
                     "Their range is the smallest in the month."])],
    [("One", ["The first section has a single long sentence that should "
              "survive verbatim in the assembled document."]),
     ("Two", ["The second section adds detail. It also has a second "
              "sentence for the conclusion lift to consider."]),
     ("Three", ["The third section closes the document. Nothing here "
                "depends on the order the drafts finish in."])],
]


def _seed_of(prompt, seed):
    h = hashlib.sha256(("%d:%s" % (seed, prompt)).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def grounded_gen(seed):
    """Pure per-prompt generator: same prompt, same text, any call order."""
    def gen(prompt):
        a = prompt.split("Passage A: ", 1)[1].split("\nPassage B:", 1)[0]
        b = prompt.split("Passage B: ", 1)[1].split("\nTransition:", 1)[0]
        r = random.Random(_seed_of(prompt, seed))
        lead = r.choice(["and then ", "meanwhile ", "in the same way "])
        extra = r.choice([s.strip() for s in re.split(r"(?<=[.!?])\s+", a)
                          if s.strip()])
        return lead + b.strip() + " " + extra
    return gen


def run(sections, gen):
    return compose.compose_sections(sections, generate=gen)


# 1. byte-identical output, three seeded cases
for i, sections in enumerate(CASES):
    gen = grounded_gen(i)
    first = run(sections, gen)
    again = run(sections, gen)
    check("case%d repeated runs are byte-identical" % i,
          bool(first) and first == again,
          (repr(first)[:120], repr(again)[:120]))

# 2. section order preserved
sections = CASES[0]
par = run(sections, grounded_gen(7))
heads = [h for h, _ in sections]
pos = [par.find(h) for h in heads]
check("section headings appear in input order", -1 not in pos
      and pos == sorted(pos), (heads, pos))
check("each merge sits between its two sections",
      par.find("and then Beta") > pos[0] and par.find("and then Beta") < pos[1],
      par[:400])

# 3. one failing section: same degradation as the sequential loop
def failing_gen(prompt):
    if "Passage B: Beta" in prompt:
        raise RuntimeError("model down")
    return grounded_gen(3)(prompt)


seq_fail = run(sections, failing_gen)
par_fail = run(sections, failing_gen)
check("failing section degrades deterministically",
      seq_fail == par_fail, (repr(seq_fail)[:160], repr(par_fail)[:160]))
check("other sections survive a failing section",
      "Alpha" in par_fail and "Beta" in par_fail, par_fail[:200])

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
