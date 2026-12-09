"""Choose a value as a span of the source, and carry where it came from.

The copy gate refuses an argument the user never said - `val.lower() not in
text.lower()` - and that is the doctrine working. What it cannot do is offer a
replacement, so when the model invents a value the argument dies with the gate and
the answer is lost even though the source carried the span that was wanted. This is
the missing half.

A span here is only ever a slice of the source. No return path yields bytes the source
does not contain, so a value chosen here carries its evidence by construction rather
than by a check afterwards, and `evidence` hands back the coordinates so a value can
say *where* it came from and not only what it says.

Ranking needs a score and this module has no model, so the caller supplies one. Every
choice reports how many candidates it considered, because a first choice out of three
and a first choice out of four hundred are not the same claim.

Two things it deliberately does not do.

It does not sit inside the copy gate as a silent rewrite: a validator that rewrites is
no longer a validator, so the gate keeps refusing and this proposes beside it.

And it does not guess a value's length. The caller declares a width, which is safer
than a character class: `grammar.py` learned that a narrow class masks legitimate bytes
(a capital 'F' in 'Friday'), while a width excludes no byte at all and can only be too
short. What a width costs is measured rather than assumed - at 2-4 bytes 50.0% of
values come first and 87.9% in the top three, but only 58 of 96 values fit that width
at all, so a width is a coverage trade and not a free win (`training/copy_ceiling.py`,
plan section 2.14). The figure to quote is the one for the slot's own kind, and it has
to be quoted with the count of values the width makes unanswerable, or it flatters
itself.

Ranking takes two signals, and they are complementary rather than one signal at higher
resolution (plan section 2.15). A span's own bytes say how likely those bytes are in
this place; the literal the template puts after the slot says whether the continuation
follows them, and a wrong value can pass one and fail the other. Own bytes alone reach
50.0% first choice, the boundary alone 63.8%, and averaged 87.9% against a 91.7%
ceiling from being told the length. So `choose` averages whichever signals the caller
supplies and reports how many it used: a selector with one opinion is not an error, it
is a weaker answer that has to be labelled as one.
"""

from collections import namedtuple

# A slot's declared width, in bytes: the one integer per slot that a grammar can
# afford and that a search over lengths was measured to need.
Slot = namedtuple("Slot", "lo hi")

# What a choice was made from, so a caller can say how much stood behind it: the span,
# its score, how many candidates were weighed, and how many signals agreed.
Choice = namedtuple("Choice", "span score considered signals")


def declare(lo, hi):
    """A width for one slot, refusing a declaration that could not choose anything.

    lo of zero would admit the empty span, which is not a value; hi below lo would
    admit nothing at all. Both are programming errors and are refused here rather
    than turning into an argument that silently never arrives.
    """
    if lo < 1 or hi < lo:
        raise ValueError(
            "a slot width must satisfy 1 <= lo <= hi, not (%r, %r)" % (lo, hi))
    return Slot(lo, hi)


def candidates(source, slot):
    """Every distinct span of `source` inside the declared width.

    Distinct rather than positional: the same word twice is one candidate, and the
    score cannot tell the two apart anyway.
    """
    return {source[at:at + n]
            for n in range(slot.lo, slot.hi + 1)
            for at in range(len(source) - n + 1)}


def rank(source, slot, score):
    """The best span, its score, and how many candidates were weighed.

    Returns (None, None, 0) when the source is shorter than the declared width, so a
    caller can tell "nothing to choose from" from "chose badly" without being handed a
    span the source does not carry.
    """
    spans = candidates(source, slot)
    if not spans:
        return None, None, 0
    best, best_score = None, None
    for span in sorted(spans):          # sorted, so a tie is broken the same way twice
        value = score(span)
        if best_score is None or value > best_score:
            best, best_score = span, value
    return best, best_score, len(spans)


def choose(source, slot, own=None, boundary=None, spans=None, pool=None):
    """The best span of `source`, by whichever signals the caller can supply.

    Both signals are mean log-probabilities, so averaging them gives each equal weight;
    that is the combination the reading corpus measured at 87.9% first choice. A caller
    with scores on some other scale should not pretend otherwise, and this cannot check.

    `spans` restricts the pool to candidates the caller has already scored, which is how
    a boundary signal is made affordable: it costs a forward pass over each candidate, so
    the pool is normally the best few by the cheap signal. `pool` caps it further after
    the first-ranked signal. Every span in a caller's pool is still checked against the
    source, because the guarantee this module makes is that no value arrives from
    anywhere else, and a caller passing its own pool must not be able to break it.
    """
    if own is None and boundary is None:
        raise ValueError("a selector with no signal cannot choose anything")
    if spans is None:
        pool_spans = sorted(candidates(source, slot))
    else:
        for span in spans:
            if span not in source:
                raise ValueError("%r is not a span of the source" % (span,))
        pool_spans = sorted(set(spans))
    if own is not None:
        pool_spans.sort(key=lambda span: -own(span))
    if pool:
        pool_spans = pool_spans[:pool]
    signals = int(own is not None) + int(boundary is not None)
    if not pool_spans:
        return Choice(None, None, 0, signals)
    best, best_score = None, None
    for span in pool_spans:            # sorted, so a tie breaks the same way twice
        total = 0.0
        if own is not None:
            total += own(span)
        if boundary is not None:
            total += boundary(span)
        value = total / signals
        if best_score is None or value > best_score:
            best, best_score = span, value
    return Choice(best, best_score, len(pool_spans), signals)


def evidence(span, source):
    """Where a span sits in the source, as (start, end), or None if it is not there.

    A repeated word answers with its first position: the same bytes in two places are
    the same evidence, and a caller that needs a specific occurrence has the span and
    the source to find it.
    """
    at = source.find(span)
    if at < 0:
        return None
    return at, at + len(span)
