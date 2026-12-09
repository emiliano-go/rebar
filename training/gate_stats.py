"""The statistics that decide a stage, in one place.

An interval computed inside one script and quoted inside another drifts: the gate
ends up comparing a number obtained one way with a number obtained another. So the
interval is here, the eval prints it, and the gate that rules on a stage calls the
same function on the same counts.

Wilson rather than the normal approximation, because the counts are small and
several of them are zero: a stage that reads nothing must still be able to say what
"nothing" bounds, and a normal interval at zero successes has no width at all.
"""


import math

def interval(k, n, z=1.96):
    """Wilson score interval for k successes of n, as fractions, or None.

    The decision column is small. S2b read 3 rows of 110, which is 2.7% whose own
    95% interval runs to 7.7%, so a stage could triple its reading and still look
    like noise, or look like progress on a lucky draw. A point estimate cannot
    carry a decision at that size.
    """
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def band(k, n):
    """The interval as a printable suffix, empty when there is nothing to show."""
    got = interval(k, n)
    if got is None:
        return ""
    return " [%.1f-%.1f]" % (100 * got[0], 100 * got[1])


def band_pct(k, n):
    """The interval in percentage points, or None."""
    got = interval(k, n)
    if got is None:
        return None
    return [round(100 * got[0], 1), round(100 * got[1], 1)]


def out_of_view(row):
    """Whether the model was not shown this row's answer.

    visible is True when the answer was placed inside the window, and None when there was
    no answer line to place at all. The test is "is not True" and not "is False": a report
    that counted only False returned zero rows on both reach16k reports, which is a
    confident zero for the column a stage is judged on.

    This lives here rather than inside the eval because two files now ask the question -
    the eval to count the column, the curve to pair two reports row by row - and two
    copies of the rule is how one of them quietly starts counting something else.
    """
    return row.get("visible") is not True


def mc_nemar(gained, lost):
    """Two-sided exact McNemar: how unlikely a split this lopsided is under no change.

    Only the rows that moved carry information, which is why this takes the two discordant
    counts and not the two totals. Dominated by a trap in the other direction: a stage that
    gains fifty rows and loses fifty looks identical to one that gained none, and the
    totals it would have been compared by are quiet about the difference.
    """
    k = gained + lost
    if not k:
        return 1.0
    odd = min(gained, lost)
    return min(1.0, 2.0 * sum(math.comb(k, i) for i in range(odd + 1)) / (2 ** k))


def smallest_k_clearing(reference_hi, n, z=1.96):
    """How many reads of n it takes for the lower bound to clear reference_hi.

    The ladder's rule is "your lower bound must clear your predecessor's upper
    bound", which is a comparison of intervals. Expressed as a count it can be
    stated before a run finishes, in the units the stage will be measured in, so
    the answer to "did it work" is not chosen after seeing the number.
    """
    if n <= 0:
        return None
    for k in range(n + 1):
        got = interval(k, n, z)
        if got is not None and got[0] > reference_hi:
            return k
    return None
