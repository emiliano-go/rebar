#!/usr/bin/env python3
"""The reading path's contract: a copied value, its place, and a refusal that says why.

These gates exist because this module is the first place where a proposed command and a
chosen span meet, and the one thing that must never happen is a value arriving from
somewhere other than the page. So the property is checked over several documents rather
than argued from one example, and both refusals are checked - a document with no span in
the declared width, and a command the validator will not accept - because either one
silently returning a command would be the failure this path exists to prevent.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pointer as P
import spanselect as S

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def main():
    print("the reading path: a value off the page, or a refusal")

    doc = b"the bill for coffee was 47 pounds on 4 may"
    prefix = b"spent "
    suffix = b" pounds on coffee"

    def own47(span):
        return 1.0 if span == b"47" else -1.0

    rd = P.read(doc, prefix, suffix, S.declare(2, 2), own=own47)
    gate("the value comes out of the document, not the template",
         rd.command == b"spent 47 pounds on coffee", rd)
    gate("the evidence points at the value in the document",
         rd.evidence == (doc.find(b"47"), doc.find(b"47") + 2), rd.evidence)
    gate("an accepted command keeps the template's words exactly",
         rd.command == prefix + rd.value + suffix, rd.command)
    gate("nothing is refused when every part holds", rd.refused is None, rd.refused)
    gate("the signals that chose the value are reported", rd.signals == 1, rd.signals)

    seen = {}

    def refuses(orig, prop):
        seen["orig"] = orig
        seen["prop"] = prop
        return False

    bad = P.read(doc, prefix, suffix, S.declare(2, 2), own=own47, gate=refuses)
    gate("a gate that refuses means no command comes back", bad.command is None, bad)
    gate("and the refusal says what it would have written",
         bad.value == b"47" and bad.evidence is not None, bad)
    gate("and the gate was shown the command that was assembled",
         seen.get("prop") == b"spent 47 pounds on coffee", seen)

    told = P.read(doc, prefix, suffix, S.declare(2, 2), own=own47,
                  gate=lambda orig, prop: seen.update(orig=orig) or True,
                  person=b"how much did coffee cost")
    gate("the gate is told the person's words when they differ from the document",
         seen.get("orig") == b"how much did coffee cost", seen.get("orig"))
    gate("and that reading is still a copied value", told.value == b"47", told.value)

    empty = P.read(b"xy", prefix, suffix, S.declare(3, 3), own=own47)
    gate("a document with no span in the width refuses rather than inventing",
         empty.command is None and empty.value is None and empty.refused, empty)

    def own_any(span):
        return 0.0

    stacked = P.read(doc, prefix, suffix, S.declare(2, 2), own=own_any,
                     boundary=lambda span: 0.0 if span == b"47" else -1.0)
    gate("two signals are reported as two", stacked.signals == 2, stacked)

    # The structural claim, over documents rather than one example: whatever the scores
    # prefer, the value is a slice of the page or there is no value.
    bad_span = 0
    for page in (doc, b"", b"a", b"1 22 333 4444", doc * 3):
        for lo, hi in ((1, 1), (2, 3), (1, 8), (4, 6)):
            got = P.read(page, prefix, suffix, S.declare(lo, hi), own=own_any)
            if got.value is not None and got.value not in page:
                bad_span += 1
            if got.command is not None and got.command != prefix + got.value + suffix:
                bad_span += 1
    gate("no reading ever carries a value the page lacks", bad_span == 0, bad_span)

    total = P.computed()
    gate("a computed value is refused as computed, not as a neighbour",
         total.command is None and "computed" in total.refused, total)

    print()
    if FAILS:
        print("POINTER-FAILED: %d gate(s)" % len(FAILS))
        for name in FAILS:
            print("  " + name)
        return 1
    print("POINTER-OK: 0 gate(s) failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
