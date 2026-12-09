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
short. What a width costs is measured rather than assumed - 2-4 bytes reached 68.8%
first choice and 91.7% in the top three on the reading corpus, 2-8 reached 47.9% and
72.9% (`training/copy_ceiling.py`, plan section 2.14) - so a generous width is the
price of admitting a long name, and the figure that matters is the one for the slot's
own kind.
"""

from collections import namedtuple

# A slot's declared width, in bytes: the one integer per slot that a grammar can
# afford and that a search over lengths was measured to need.
Slot = namedtuple("Slot", "lo hi")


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
