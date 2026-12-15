"""Does the pipeline work outside the KJV, or is it tuned to scripture?

The extractor keys on a proper name plus a relation verb. That should transfer to any text with the
same surface pattern, so this builds a synthetic document - invented names, invented facts, filler -
and asks questions about it. It is the cheapest check that what was built is a mechanism and not a
Bible-shaped hack.
"""
import os
import random
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
from rebar_system import RebarSystem

ALPHA = "abcdefghijklmnopqrstuvwxyz"
def name(rng, used):
    while True:
        n = "".join(rng.choice(ALPHA) for _ in range(rng.randint(4, 8))).capitalize()
        if n not in used:
            used.add(n)
            return n

def build(seed=0, n=300, filler=40):
    rng = random.Random(seed)
    used = set()
    names = [name(rng, used) for _ in range(n * 2)]
    facts, qa = [], []
    for i in range(n):
        a, b = names[2 * i], names[2 * i + 1]
        facts.append("And %s begat %s." % (a, b))
        qa.append(("Who did %s beget?" % a, b))
    # interleave filler so facts are not adjacent
    lines = []
    for f in facts:
        lines.append(f)
        for _ in range(filler // 10):
            lines.append(" ".join(rng.choice(ALPHA) for _ in range(3)).capitalize()
                         + " " + " ".join(rng.choice(ALPHA) for _ in range(8)) + ".")
    rng.shuffle(lines)
    return "\n".join(lines).encode(), qa

def main():
    doc, qa = build(n=300)
    print("synthetic document: %.1f MB, %d facts asked" % (len(doc) / 1e6, len(qa)), flush=True)
    S = RebarSystem(doc)
    ok = wrong = abst = 0
    for q, gold in qa[:150]:
        a = S.answer(q)
        if a.abstained:
            abst += 1
        elif a.text and a.text == gold:
            ok += 1
        else:
            wrong += 1
    n = 150
    print("  correct  %3d/%d = %.0f%%" % (ok, n, 100 * ok / n))
    print("  wrong    %3d/%d = %.0f%%" % (wrong, n, 100 * wrong / n))
    print("  abstain  %3d/%d = %.0f%%" % (abst, n, 100 * abst / n))
    print("GENERALIZE-DONE", flush=True)

if __name__ == "__main__":
    main()
