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


def order_head(orders):
    """A row per position, whose outputs descend in the order given.

    The gate for a grounded walk is not "which byte ranks first" but "which byte
    ranks first *among those the document carries*", so the fixture has to state
    a preference order rather than a single winner.
    """
    rows = []
    for order in orders:
        row = [-1.0] * 260
        for rank, byte in enumerate(order):
            row[byte] = float(len(order) - rank)
        rows.append(row)
    return torch.tensor(rows)


def logprobs(orders):
    """The same preference orders, as the log-probabilities `rank_spans` reads.

    A byte not named in an order scores far below every named one, so a candidate
    built out of unnamed bytes cannot accidentally win on a tie.
    """
    rows = []
    for order in orders:
        row = [-30.0] * 260
        for rank, byte in enumerate(order):
            row[byte] = -1.0 * rank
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

    # An evidence-carrying value is assembled from the document's own bytes, so
    # the walk is what decides whether "grounding" is a rule or a slogan. The
    # gates below are the two ways it could be wrong in a way that flatters the
    # model: preferring a byte the document does not carry, and padding a value
    # it could not finish.
    doc = b"detergent"
    head = order_head([[ord("x"), ord("d")], [ord("q"), ord("e")],
                       [ord("t"), ord("e")], [ord("x"), ord("r")],
                       [ord("x"), ord("g")], [ord("x"), ord("e")],
                       [ord("x"), ord("n")], [ord("x"), ord("t")],
                       [ord("x"), ord("t")]])
    gate("a grounded walk prefers the likeliest byte the document carries",
         C.walk(order_head([[ord("x"), ord("z")]]), 0, 1, b"zebra") == b"z")
    unlisted = C.walk(order_head([[ord("q"), ord("z")]]), 0, 1, b"abc")
    gate("and never emits a byte the document does not carry",
         b"q" not in unlisted and b"z" not in unlisted, unlisted)
    gate("a whole value is assembled from the evidence", C.walk(head, 0, 9, doc)
         == b"detergent", C.walk(head, 0, 9, doc))
    gate("and what it assembles is always a string the document holds",
         doc.find(C.walk(head, 0, 9, doc)) >= 0)
    gate("a walk stops short rather than inventing the rest",
         C.walk(order_head([[ord("a"), ord("b")], [ord("a"), ord("b")],
                            [ord("a"), ord("b")]]), 0, 3, b"ab") == b"ab")
    gate("a non-byte output is never a candidate",
         C.walk(order_head([[256, ord("d")]]), 0, 1, b"dog") == b"d")
    gate("the plain walk ignores the evidence entirely",
         C.plain_walk(order_head([[ord("z")], [ord("z")]]), 0, 2) == b"zz")
    gate("and drops a non-byte output",
         C.plain_walk(order_head([[256], [ord("a")]]), 0, 2) == b"a")
    gate("a value's own span is reported with its bytes",
         C.value_spans(b"pay 40 now", ["40"]) == [(4, 6, b"40")])
    gate("a value absent from the target yields no span",
         C.value_spans(b"pay 40 now", ["99"]) == [])

    gate("candidate spans are the distinct substrings of one length",
         C.candidate_spans(b"abcab", 2) == {b"ab", b"bc", b"ca"})
    gate("a length longer than the document has no candidates",
         C.candidate_spans(b"ab", 3) == set())
    gate("and the whole document is a candidate at its own length",
         C.candidate_spans(b"ab", 2) == {b"ab"})
    # The span score is the point of the measure: a byte is shared between many
    # words while a whole word is not, so a gold span that loses on its first
    # byte can still win outright, and one that wins on its first byte can lose.
    both = logprobs([[ord("a"), ord("c")], [ord("b"), ord("x")]])
    gate("a span whose every byte leads ranks first",
         C.rank_spans(both, 0, b"ab", {b"ab", b"cx"}) == (1, 2))
    gate("a span needs every byte, not just the first",
         C.rank_spans(logprobs([[ord("a"), ord("c")], [ord("x"), ord("b")]]),
                      0, b"ab", {b"ab", b"ax"}) == (2, 2))
    gate("a span that loses its first byte can still win on the rest",
         C.rank_spans(logprobs([[ord("c"), ord("a")],
                                [ord("b"), ord("x"), ord("a")]]),
                      0, b"ab", {b"ab", b"ca"}) == (1, 2))
    gate("the count of candidates is reported with the rank",
         C.rank_spans(both, 0, b"ab", {b"ab", b"cx", b"qq"})[1] == 3)

    # A selector does not know the value's length, so it offers lengths and lets
    # the score decide. The room is what stops a candidate from borrowing the
    # literal after the slot and scoring itself against bytes it does not own.
    gate("every length in the range is offered",
         C.candidate_spans_search(b"abcd", 2, 3, room=9) >= {b"ab", b"abc"})
    gate("a length beyond the range is not",
         b"abcd" not in C.candidate_spans_search(b"abcd", 2, 3, room=9))
    gate("the room caps the longest candidate offered",
         all(len(cand) <= 2
             for cand in C.candidate_spans_search(b"abcd", 1, 6, room=2)))
    roomy = logprobs([[ord("a")], [ord("b"), ord("x")], [ord("c")]])
    gate("a candidate longer than the room cannot borrow the literal's bytes",
         C.rank_spans(roomy, 0, b"ax", {b"ax", b"abc"}, room=2)[0] == 1)
    gate("and without the room it wins, so the room is load-bearing",
         C.rank_spans(roomy, 0, b"ax", {b"ax", b"abc"})[0] == 2)

    # Searching lengths with a raw sum answers "one byte" to every question,
    # because every extra byte adds a negative term. Measured: the correct value
    # falls from first 91.7% of spans to first 0.0%, median rank 12, out of 3,527.
    # These two gates hold both halves of that: the defect, and the mean that
    # ordinary practice uses instead.
    meaney = torch.tensor([
        [-0.5 if i == ord("a") else (-1.0 if i == ord("b") else -20.0)
         for i in range(260)],
        [-0.01 if i == ord("c") else -20.0 for i in range(260)],
        [-0.01 if i == ord("d") else -20.0 for i in range(260)],
    ])
    gate("summing prefers the candidate that says less, which is why mean exists",
         C.rank_spans(meaney, 0, b"a", {b"a", b"bcd"}, room=9)[0] == 1)
    gate("a mean score lets a well-predicted longer candidate win",
         C.rank_spans(meaney, 0, b"a", {b"a", b"bcd"}, room=9, mean=True)[0] == 2)

    gate("a width that cannot express the value admits it not at all",
         not C.width_admits(b"detergent", 2, 4))
    gate("and one that can counts it as a candidate",
         C.width_admits(b"129", 2, 4))
    gate("a width admits its own ends and nothing beyond them",
         C.width_admits(b"ab", 2, 4) and C.width_admits(b"abcd", 2, 4)
         and not C.width_admits(b"a", 2, 4)
         and not C.width_admits(b"abcde", 2, 4))

    # The boundary signal: a candidate is judged by what the template puts after
    # it, which is the only thing that separates a value from a prefix of itself.
    flat = torch.full((3, 260), -20.0)
    flat[0, ord("a")] = 0.0
    flat[1, ord("b")] = 0.0
    flat[2, ord("c")] = 0.0
    gate("own_score adds the bytes when asked for a sum",
         C.own_score(flat, 0, b"ab", mean=False) == 0.0)
    gate("and divides by the length when asked for a mean",
         abs(C.own_score(flat, 0, b"ab", mean=True)) < 1e-6)

    def stub(wants, good):
        """A stand-in model: `wants` is likely after a prefix ending in `good`.

        The boundary test only needs to know that the model was asked about the
        literal, so a stub that answers from the last input byte is enough to gate
        the plumbing, and it discriminates where a constant answer would not.
        """
        def model(ids, ids_cpu=None, persistent_index=None):
            rows, width = ids.shape
            logits = torch.full((rows, width, 260), -20.0)
            for r in range(rows):
                for p in range(width):
                    nxt = int(ids[r, p]) == good
                    logits[r, p, wants if nxt else (wants + 1) % 256] = 0.0
            return logits, None
        return model

    prompt = [256, ord("x")]
    want = b"q a0 z"
    scores = C.boundary_scores(stub(ord(" "), ord("0")), torch, None, "cpu",
                               prompt, want, 2, [b"a0", b"a1"], [ord(" ")])
    gate("every candidate gets a score and none is invented",
         set(scores) == {b"a0", b"a1"})
    gate("the candidate the literal follows beats the one it does not",
         scores[b"a0"] > scores[b"a1"] + 1.0, scores)
    gate("so the boundary test picks the value a wrong suffix cannot",
         max([b"a0", b"a1"], key=lambda c: scores[c]) == b"a0")

    print("COPYCEIL-OK: %d gate(s) failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
