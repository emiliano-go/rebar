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

    print("%s: %d gate(s) failed"
          % ("SPANSELECT-FAILED" if FAILS else "SPANSELECT-OK", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
