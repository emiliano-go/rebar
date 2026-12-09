#!/usr/bin/env python3
"""The selector's contract: a span of the source, its width, its count, its place.

These gates exist because the selector is about to sit beside the copy gate, and the
one thing that must never happen is a value arriving that the source cannot account
for. So the property is checked over several sources and widths rather than argued
from one example, and the two refusals (a width with no floor, a width below its
floor) are checked because a silent bad declaration would show up later as an
argument that never arrives.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import spanselect as S

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def main():
    print("span select: a value the source can account for, or nothing")

    src = b"i spent 129 dollars at vera on 4 may"
    slot = S.declare(2, 4)

    gate("the chosen span is a slice of the source",
         all(span in src for span in S.candidates(src, slot)),
         S.candidates(src, slot))
    gate("and honours the declared width",
         all(2 <= len(span) <= 4 for span in S.candidates(src, slot)))
    gate("the highest score wins",
         S.rank(src, slot, lambda s: 1.0 if s == b"129" else 0.0)[0] == b"129")
    gate("the number of candidates is reported with the choice",
         S.rank(src, slot, lambda s: 0.0)[2] == len(S.candidates(src, slot)))
    gate("a tie breaks the same way twice",
         S.rank(src, slot, lambda s: 0.0)[0] == S.rank(src, slot, lambda s: 0.0)[0])
    gate("and a tie goes to the same span the sorted order would pick",
         S.rank(src, slot, lambda s: 0.0)[0] == sorted(S.candidates(src, slot))[0])

    spans = S.candidates(src, slot)
    places = [S.evidence(span, src) for span in spans]
    gate("every candidate can say where it sits",
         all(at is not None for at in places))
    gate("and the place round-trips to the bytes",
         all(src[at:end] == span for span, (at, end) in zip(spans, places)),
         places[:3])
    gate("a span the source does not carry has no place",
         S.evidence(b"zzz", src) is None)

    gate("an empty source has nothing to choose from",
         S.rank(b"", slot, lambda s: 0.0) == (None, None, 0))
    gate("a source shorter than the width has nothing to choose from",
         S.rank(b"a", slot, lambda s: 0.0) == (None, None, 0))
    gate("a one-byte slot offers single bytes",
         S.candidates(b"ab", S.declare(1, 1)) == {b"a", b"b"})
    gate("a width that covers the source offers the whole source",
         b"abc" in S.candidates(b"abc", S.declare(1, 3)))
    gate("a width with no floor is refused",
         raises(lambda: S.declare(0, 3)))
    gate("a width below its own floor is refused",
         raises(lambda: S.declare(4, 2)))

    # The two-signal choice: the average is the point, so the gate needs a case where
    # neither signal would pick the winner on its own. Without that, averaging could be
    # broken and every gate would still pass.
    two = b"abcabc"
    own = {b"ab": 0.0, b"bc": -2.0, b"ca": -0.4}.get
    bnd = {b"ab": -2.0, b"bc": 0.0, b"ca": -0.4}.get
    gate("a selector with no signal is refused rather than handed a favourite",
         raises(lambda: S.choose(two, S.declare(2, 2))))
    gate("one signal picks what that signal likes",
         S.choose(two, S.declare(2, 2), own=own).span == b"ab")
    gate("the other signal picks something else",
         S.choose(two, S.declare(2, 2), boundary=bnd).span == b"bc")
    gate("and averaged they agree on a span neither would pick alone",
         S.choose(two, S.declare(2, 2), own=own, boundary=bnd).span == b"ca",
         S.choose(two, S.declare(2, 2), own=own, boundary=bnd))
    gate("the number of signals used travels with the choice",
         S.choose(two, S.declare(2, 2), own=own, boundary=bnd).signals == 2
         and S.choose(two, S.declare(2, 2), own=own).signals == 1)
    gate("a pool span the source does not carry is refused",
         raises(lambda: S.choose(src, slot, boundary=lambda s: 0.0,
                                 spans=[b"zzz"])))

    pool_own = {b"a": 0.0, b"b": -3.0, b"c": -2.0, b"d": -1.0}.get
    capped = S.choose(b"abcd", S.declare(1, 1), own=pool_own, pool=2)
    gate("a pool bounds what is weighed, and the count says so",
         capped.considered == 2 and capped.span == b"a", capped)

    picks = [S.choose(s, S.declare(1, 3), own=lambda span: -float(len(span)))
             for s in (b"hello", b"x", b"")]
    gate("the choice is always a slice of the source, or nothing",
         all(c.span is None or c.span in s
             for c, s in zip(picks, (b"hello", b"x", b""))), picks)

    # A declared kind is what stops a fragment ever being a candidate, so these gates
    # ask the candidate set rather than a choice: a filter that only ran after scoring
    # would let a fragment win on a score and be refused later, which is a different
    # module's behaviour and not this one's promise.
    words = S.candidates(b"the notice period", S.declare(2, 8, "word"))
    gate("a word slot never offers the inside of a word", b"tice" not in words, words)
    gate("and still offers the whole token", b"notice" in words)
    gate("a word slot's spans begin and end on a word boundary",
         all(b"the notice period"[at:at + len(w)] == w
             and (at == 0 or not b"the notice period"[at - 1:at].isalnum())
             and (at + len(w) == len(b"the notice period")
                  or not b"the notice period"[at + len(w):at + len(w) + 1].isalnum())
             for w in words for at in [b"the notice period".find(w)]))

    numbers = S.candidates(b"spent 404 dollars on 7", S.declare(1, 6, "digits"))
    gate("a digits slot offers only runs of digits",
         b"404" in numbers and b"7" in numbers
         and all(n.isdigit() for n in numbers), numbers)

    run = S.candidates(b"  ticket               404", S.declare(1, 6, "digits"))
    gate("a digits slot offers the number the page writes, not its prefixes",
         run == {b"404"}, run)

    long_run = S.candidates(b"please quote 6754321-C", S.declare(1, 6, "digits"))
    gate("a digit run longer than the slot is refused rather than shortened",
         long_run == set(), long_run)

    cents = S.candidates(b"fee of 12.50 total", S.declare(1, 6, "digits"))
    gate("a decimal point splits the run, so cents are a known limit not a silent one",
         cents == {b"12", b"50"}, cents)

    straddling = S.candidates(b"i spent 404 dollars on ticket",
                              S.declare(1, 12, "any"))
    gate("an undeclared slot still offers the span that crosses the boundary",
         b"404 dollars " in straddling,
         "this is the failure the declared kinds exist for, so it is measured")

    gate("a kind this module does not know is refused",
         raises(lambda: S.declare(1, 4, "amount")))

    gate("a role this module does not know is refused",
         raises(lambda: S.declare(1, 4, "any", "amount")))

    gate("a declaration with no role is a thing, as it was before roles existed",
         S.declare(1, 4).role == "thing" and S.Slot(1, 2).role == "thing")

    gate("a role is carried beside the kind, not in place of it",
         S.declare(1, 6, "digits", "person").kind == "digits"
         and S.declare(1, 6, "digits", "person").role == "person")

    # The invariant that keeps a role from quietly becoming a filter. A role decides
    # where in the page a value has to be read from, never which bytes near the slot
    # count as values: a module that dropped candidates because of a role would be
    # asking the same declaration to do two jobs, and the second one would be invisible.
    page = b"From: Vera\n\nI am free saturday at 6pm"
    gate("a role changes nothing about which spans are candidates",
         S.candidates(page, S.declare(1, 6, "word", "person"))
         == S.candidates(page, S.declare(1, 6, "word", "thing")))

    old = {b"abc"[at:at + n] for n in range(1, 3)
           for at in range(len(b"abc") - n + 1)}
    gate("a two-field declaration still means any run of bytes",
         S.Slot(1, 2).kind == "any"
         and S.candidates(b"abc", S.Slot(1, 2)) == old)

    short = S.choose(b"the notice period is 60 days", S.declare(2, 8, "word"),
                     own=lambda span: 9.0 if span == b"tice" else 0.0)
    gate("a score that prefers a fragment cannot be given one",
         short.span != b"tice" and short.span in b"the notice period is 60 days",
         short)

    print("%s: %d gate(s) failed"
          % ("SPANSELECT-FAILED" if FAILS else "SPANSELECT-OK", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
