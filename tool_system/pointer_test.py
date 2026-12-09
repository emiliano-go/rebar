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

    # The record read: a value that is a field of the message above the sentence a question
    # points at. Each gate is a way it could silently read the wrong block - no fields
    # above, a field above but a non-field block in between, the label counted as a value,
    # an anchor outside the page, and the walk unbounded.
    word = S.declare(1, 24, "word")
    page = (b"From: Vera\nSubject: next week\n\n"
            b"Would thursday work? I am free saturday at 6pm, and the room is booked.")
    anchor = page.index(b"Would")
    spans, fields = P.record_spans(page, anchor, word)
    gate("a field above the sentence is offered, and it is the value",
         b"Vera" in spans and fields == 2, sorted(spans)[:8])
    gate("the label is not offered as a value",
         b"Subject" not in spans and b"From" not in spans, sorted(spans)[:8])
    gate("nothing from the body is offered",
         b"thursday" not in spans and b"saturday" not in spans, sorted(spans)[:8])

    plain = b"alpha beta\n\nwe are nearly out of detergent and it is missing"
    flat, flat_fields = P.record_spans(plain, plain.index(b"we are"), word)
    gate("no fields above means no record read",
         flat == set(), (sorted(flat), flat_fields))

    stopped = b"Alpha line\n\nFrom: Bo\n\nbody line here"
    held, held_fields = P.record_spans(stopped, stopped.index(b"body line"), word)
    gate("the walk stops at the first block that is not fields",
         held == {b"Bo"} and held_fields == 1, (sorted(held), held_fields))

    deep = b"From: A\n\nSeen: B\n\nName: C\n\nbody text here"
    near, near_fields = P.record_spans(deep, deep.index(b"body text"), word, max_blocks=1)
    gate("max_blocks bounds the walk", near == {b"C"} and near_fields == 1,
         (sorted(near), near_fields))

    outside = P.record_spans(page, len(page) + 5, word)
    gate("an anchor outside the page reads nothing", outside == (set(), 0), outside)

    gate("a template that says a meeting is with someone declares a person",
         P.role_for(b"schedule a meeting with ") == "person")

    # The bug this gate exists for: the table's entries end in a space and a prefix
    # arrives with one, so stripping both sides is the difference between a declaration
    # and a no-op. Every family came back `thing` and it looked like a rule with nothing
    # to say rather than like a defect.
    gate("the same template without its trailing space is still a person",
         P.role_for(b"schedule a meeting with") == "person")

    gate("the role is read without regard to case",
         P.role_for(b"Schedule A Meeting With ") == "person")

    gate("a template that puts an item on a list declares a thing",
         P.role_for(b"add ") == "thing"
         and P.role_for(b"i spent ") == "thing")

    gate("a template with nothing to say declares the default",
         P.role_for(b"") == "thing")

    # The declaration as a whole: width, kind and role taken together. It moved here from
    # the reading harness on 09/12/26, because a slot's declaration is the product's
    # decision and a capability contract that lives half in the harness is the shape the
    # review warns about.
    gate("a measure's tail declares digits and a short width",
         P.declare_for(b"i spent ", b" dollars on taxi", 100)
         == (1, 6, "digits", "thing"),
         P.declare_for(b"i spent ", b" dollars on taxi", 100))

    gate("anything else declares whole tokens and a roomy width",
         P.declare_for(b"add ", b" to my shopping list", 100)
         == (1, 24, "word", "thing"),
         P.declare_for(b"add ", b" to my shopping list", 100))

    gate("the declaration carries the role beside the kind",
         P.declare_for(b"schedule a meeting with ", b" on friday at 7am", 100)
         == (1, 24, "word", "person"),
         P.declare_for(b"schedule a meeting with ", b" on friday at 7am", 100))

    gate("the width stays inside the bytes the page has left",
         P.declare_for(b"add ", b" to my list", 5).hi == 5,
         P.declare_for(b"add ", b" to my list", 5))

    gate("a tail with no room declares nothing rather than a shorter value",
         P.declare_for(b"add ", b" x", 0) is None)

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
