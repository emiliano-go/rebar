"""The reading gate's resolution: what a column of 110 rows can and cannot say.

S2b's reading was three rows of 110. As a point estimate that is 2.7%, and the
plan's next decision turned on whether a later stage's number is "above the
three-row noise" - a phrase that is only usable if the noise is a number rather
than an adjective. So `eval_window` now prints a Wilson interval beside the point
estimate, and this suite holds it to hand-computed values and to the invariants
that make it an interval rather than a decoration.

The gates that matter are the ones about the empty column, because that is the
column a stage that cannot read reports, and how sharp a statement it supports is
the whole reason to spend four hundred rows instead of a hundred and ten.

The other half of a number that can carry a decision is what counts as evidence.
A family whose answer a trained prior can produce - the commonest `facts` target
covers a third of its 49 rows - would let a stage clear a reading gate without
reading a word, so the reading column is restricted to families where a constant
cannot answer, and which those are is computed from the rows in hand.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.abspath(os.path.join(HERE, "..", "training"))
sys.path.insert(0, TRAIN)

import eval_window as E  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def close(a, b, tol=0.0005):
    """Within half a tenth of a percentage point, which is the printed resolution."""
    return a is not None and abs(a - b) <= tol


def main():
    print("eval interval: what 110 rows can say about a rate, and what 400 says")

    got = E.interval(3, 110)
    gate("3 of 110 lands on the hand-computed interval",
         close(got[0], 0.009317) and close(got[1], 0.077133), got)
    gate("and it prints at the resolution the plan quotes",
         E.band(3, 110) == " [0.9-7.7]", E.band(3, 110))

    empty = E.interval(0, 110)
    gate("an empty column starts at zero", empty[0] == 0.0, empty)
    gate("and its ceiling is the useful statement about such a stage",
         close(empty[1], 0.033746), empty)
    gate("so 'reads nothing' means below 3.4% of 110 rows, not below 0%",
         E.band(0, 110) == " [0.0-3.4]", E.band(0, 110))

    wide = E.interval(0, 400)
    gate("four hundred rows put the same emptiness below one percent",
         close(wide[1], 0.009513) and E.band(0, 400) == " [0.0-1.0]",
         E.band(0, 400))
    gate("which is less than a third of what 110 rows could claim",
         wide[1] < empty[1] / 3.0, (wide[1], empty[1]))

    for k in (0, 1, 7, 55, 109, 110):
        left = E.interval(k, 110)
        right = E.interval(110 - k, 110)
        gate("interval is symmetric under success and failure at k=%d" % k,
             close(left[0], 1.0 - right[1], 1e-9)
             and close(left[1], 1.0 - right[0], 1e-9),
             (left, right))

    gate("every row correct reaches a ceiling of exactly one",
         E.interval(110, 110)[1] == 1.0)
    gate("no rows at all is unknown rather than zero",
         E.interval(0, 0) is None and E.band(0, 0) == ""
         and E.band_pct(0, 0) is None)
    gate("the lower bound rises with each success",
         all(E.interval(k, 110)[0] < E.interval(k + 1, 110)[0]
             for k in range(0, 12)))
    gate("and stays inside the unit interval throughout",
         all(0.0 <= lo <= k / 110.0 <= hi <= 1.0
             for k in (0, 3, 55, 108, 110)
             for lo, hi in (E.interval(k, 110),)))

    bands = [E.band_pct(k, 110) for k in range(6)]
    gate("the percent form agrees with the text form",
         bands[3] == [0.9, 7.7] and E.band(3, 110) == " [0.9-7.7]", bands[3])

    # A helper nobody calls measures nothing: the suite also holds the report to
    # carrying the interval, since the printed line and the run record are what a
    # later round reads instead of re-deriving it.
    src = open(os.path.join(TRAIN, "eval_window.py"), encoding="utf-8").read()
    gate("the printed line carries the interval on both columns",
         "band(S[\"answered_right_n\"], S[\"answered_n\"])" in src
         and "band(S[\"hard_n\"], len(S[\"hard\"]))" in src)
    gate("and the run record carries it, so a decision can be audited",
         '"visible_exact_ci_pct": band_pct(S["seen_n"], len(S["seen"]))' in src
         and '"exact_ci_pct": band_pct(S["exact_n"], len(S["results"]))' in src)
    gate("the reading column is printed rather than only computed",
         "read where a guess cannot answer" in src
         and "reading_column(S[\"results\"], S[\"best\"], S[\"a\"].guessable_prior)" in src)
    gate("and a stage can be failed on it, not just shown it",
         '"--min-unguessable-exact"' in src
         and "unguessable_exact_pct" in src)

    # The same rule, and one implementation of it. read_path reports the two columns
    # the window harness reports, and it had its own normal approximation, which at
    # zero successes returns a [0.0-0.0] interval - the precise shape this module
    # exists to prevent, on the column whose whole point is that a stage which reads
    # nothing still has to say how empty that is.
    rp = open(os.path.join(TRAIN, "read_path.py"), encoding="utf-8").read()
    gate("the pointer's intervals come from the window's rule, not its own",
         "W.band_pct(" in rp and "1.96 * (p * (1.0 - p)" not in rp
         and "def band(n, total):" not in rp)

    # What counts as evidence: a constant must not be able to clear the gate.
    # Family sizes here are realistic on purpose - a family of four rows has a
    # prior of a quarter whatever its variety, so only a family with more rows
    # than 1/prior can count as unguessable at all.
    def row(family, want, visible=True, exact=False):
        return {"family": family, "want": want, "visible": visible,
                "exact": exact}

    flat = [row("flat", "same") for _ in range(10)]
    varied = [row("varied", "target %d" % i) for i in range(10)]
    best = E.prior_best(flat + varied)
    gate("a family a constant answers whole scores a prior of one",
         close(best["flat"][0], 1.0), best)
    gate("a family of ten distinct targets scores a tenth",
         close(best["varied"][0], 0.1), best)
    # The rate alone cannot tell a prior from a coincidence, which is why the row
    # count comes back beside it. That pair is what these assertions index, and it
    # went ungated: when the return shape changed from a rate to a rate and a
    # count, this suite died on a TypeError instead of on a named gate, and the
    # sweep went on recording it as passing. A suite that cannot run gates nothing.
    gate("and the row count comes back with the rate",
         best["flat"][1] == 10 and best["varied"][1] == 10, best)

    guessy = [row("guessy", "milk") for _ in range(10)]
    printed = [row("printed", "amount %d" % i) for i in range(25)]
    both = guessy + printed
    best2 = E.prior_best(both)
    gate("twenty-five distinct targets is below the guessable line",
         close(best2["printed"][0], 0.04), best2)
    picked = E.reading_column(both, best2, 0.05)
    gate("so the reading column keeps exactly the family a guess cannot answer",
         len(picked) == 25 and all(r["family"] == "printed" for r in picked),
         len(picked))

    fine = [row("fine", "v%d" % i) for i in range(40)]
    buried = fine[:1] + [row("fine", "hidden", visible=False)] + fine[1:]
    gate("a row whose answer was out of the window is never counted",
         len(E.reading_column(buried, E.prior_best(buried), 0.05)) == 40)

    # The floor guards against a collision being read as a prior, and it must not
    # become a licence for a constant that answers a family outright.
    one_dup = [row("big", "same" if i == 0 else "v%d" % i) for i in range(12)]
    gate("one duplicated target in a large family is a collision, not a prior",
         len(E.reading_column(one_dup, E.prior_best(one_dup), 0.05)) == 12)
    half = [row("half", "same" if i % 2 else "u%d" % i) for i in range(6)]
    gate("but a constant answering half a family is a prior, however small",
         E.reading_column(half, E.prior_best(half), 0.05) == [])

    all_guessy = [row("a", "x"), row("a", "x"), row("b", "y"), row("b", "y")]
    gate("a corpus where every family is guessable leaves no reading column",
         E.reading_column(all_guessy, E.prior_best(all_guessy), 0.05) == [])
    gate("and an empty corpus claims nothing rather than dividing by zero",
         E.prior_best([]) == {} and E.reading_column([], {}, 0.05) == [])

    print("INTERVAL-%s: %d gate(s) failed"
          % ("OK" if not FAILS else "FAILED", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
