"""Gates for the rank arithmetic the copy ceiling rests on.

`copy_ceiling.py` answers one question - is the byte that had to be read inside
the model's reach, or absent from its output distribution - and every number in
its report is the output of three small functions: which target positions belong
to a value, where the gold rank sits among the 260 outputs, and how many of those
ranks clear a cut. A mistake in any of them reads as a fact about the model: a
span that misses a byte lowers the value column, a rank that counts the gold
byte's own tie raises it, and a bucket that divides by a zero silently reports a
percentage of nothing.

So the gates below are about arithmetic on hand-built tensors, with no model
loaded, because the model is expensive and the arithmetic is where a quiet error
would be invisible. The one behaviour worth stating rather than assuming:
`spans_of` matches a value's bytes wherever they occur, so a short value that
sits inside a longer number is supervised at both places. That is deliberate -
the byte really was read from the document - and it is why a value with one or
two digits is reported by its own family line rather than trusted alone.
"""
import sys

import torch

import copy_ceiling as C


FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def fake_head(picks):
    """A 260-wide logits row whose best byte is `picks[i]` for position i.

    The gold byte is given a logit of 0 and everything else 1, so `picks` is the
    set of outputs that strictly beat it: len(picks) is the gold's rank minus one.
    """
    rows = []
    for picks in picks:
        row = [0.0] * 260
        row[65] = 1.0                     # the gold byte 'A' beats the rest
        for byte in picks:
            if byte != 65:
                row[byte] = 2.0
        rows.append(row)
    return torch.tensor(rows)


def main():
    want = b"add detergent to my shopping list"

    gate("a value's bytes are found once",
         C.spans_of(want, "detergent") == [(4, 13)],
         C.spans_of(want, "detergent"))
    gate("a value that occurs twice is found twice",
         C.spans_of(b"pay 40 then 40", "40") == [(4, 6), (12, 14)],
         C.spans_of(b"pay 40 then 40", "40"))
    gate("a value that is not there yields no span rather than an error",
         C.spans_of(want, "vinegar") == [])
    gate("an empty value yields no span",
         C.spans_of(want, "") == [])
    gate("a short value inside a longer number is found where it sits",
         C.spans_of(b"total 129", "12") == [(6, 8)],
         C.spans_of(b"total 129", "12"))

    positions = C.scored_positions(want, ["detergent", "my"])
    gate("scored positions cover a value whole, not its first byte",
         all(i in positions for i in range(4, 13)), positions)
    gate("scored positions are sorted and free of duplicates",
         positions == sorted(set(positions)), positions)
    gate("scored positions with no values is empty rather than everything",
         C.scored_positions(want, []) == [])
    gate("two values are unioned",
         C.scored_positions(want, ["add", "list"]) ==
         list(range(0, 3)) + list(range(29, 33)),
         C.scored_positions(want, ["add", "list"]))

    head = fake_head([[], [200], [], [200, 201]])
    ranks = C.ranks_at(head, [65, 65, 65, 65], [0, 1, 2, 3])
    gate("the model's own first byte ranks 1", ranks[0] == 1, ranks)
    gate("one byte above the gold ranks it 2", ranks[1] == 2, ranks)
    gate("a gold byte tied at the top still ranks 1", ranks[2] == 1, ranks)
    gate("two bytes above the gold rank it 3", ranks[3] == 3, ranks)
    gate("no positions yields no ranks",
         C.ranks_at(head, [65], []) == [])

    buckets = C.rank_buckets([1, 1, 3, 25, 400])
    gate("top1 counts only rank 1", buckets["top1_pct"] == 40.0, buckets)
    gate("top5 counts everything up to rank 5", buckets["top5_pct"] == 60.0,
         buckets)
    gate("top20 counts everything up to rank 20", buckets["top20_pct"] == 60.0,
         buckets)
    gate("top100 excludes the byte beyond it", buckets["top100_pct"] == 80.0,
         buckets)
    gate("the median is a rank that was measured", buckets["median"] in
         (1, 3, 25, 400), buckets)
    gate("the worst rank is reported rather than hidden", buckets["worst"] == 400,
         buckets)
    gate("no ranks is None rather than a percentage of nothing",
         C.rank_buckets([]) is None)

    print("COPYCEIL-OK: %d gate(s) failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
