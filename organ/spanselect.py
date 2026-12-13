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

It does not guess the value's kind either, and that is a declaration rather than a
filter. A slot followed by ` days` or ` dollars` holds digits and a slot followed by
` to my shopping list` holds a token, which a grammar can read off the template without
knowing the answer. Both kinds exist because the pointer's misses on the reading corpus
were dominated by exactly those two: spans that ran across the template boundary
(`i spent 553 dollars  dollars`) and spans that began inside a word (`tice`, `uar`,
`is`). Neither is a scoring failure, so neither is fixed by a better score.
"""

import os
import re
from bisect import bisect_left, bisect_right
from collections import namedtuple

_DIGITS = re.compile(r"\d+")
_DIGITS_B = re.compile(rb"\d+")

# A slot's declared width, in bytes, and what kind of thing fills it: the two things a
# grammar can afford to say and that a search over lengths was measured to need. `kind`
# defaults to any run of bytes, so a caller that has said nothing more than a width
# keeps exactly the behaviour it had before this field existed.
Slot = namedtuple("Slot", "lo hi kind role")
Slot.__new__.__defaults__ = ("any", "thing")

KINDS = ("any", "word", "digits")

# A role is what the value *denotes*, which is a different declaration from the bytes
# that fill it, and it is the one thing that decides where in the page the value has to
# be read from. A person is stated in a record's header - `From: Vera` above the sentence
# that says when she is free - while an item is stated in that sentence itself - `Here is
# what I need: butter`. The two are otherwise indistinguishable: both are word slots and
# both pages carry field lines, so neither the kind nor the document's shape can tell
# them apart, which is why applying the record reader by kind lost `shopping` outright.
# `thing` is the sentence and the default, so a caller that has said nothing more than a
# width keeps exactly the behaviour it had.
ROLES = ("thing", "person")

# What a choice was made from, so a caller can say how much stood behind it: the span,
# its score, how many candidates were weighed, and how many signals agreed.
Choice = namedtuple("Choice", "span score considered signals")


def declare(lo, hi, kind="any", role="thing"):
    """A width, a kind and a role for one slot, refusing a declaration that could not choose.

    lo of zero would admit the empty span, which is not a value; hi below lo would
    admit nothing at all. A kind or a role this module does not know is refused for the
    same reason: a caller that believed it had declared `amount` or `person` and silently
    got `any` or `thing` back would be reading a number that is not one, or from the
    wrong half of the page. All of them are programming errors and are refused here
    rather than turning into an argument that quietly never arrives.
    """
    if lo < 1 or hi < lo:
        raise ValueError(
            "a slot width must satisfy 1 <= lo <= hi, not (%r, %r)" % (lo, hi))
    if kind not in KINDS:
        raise ValueError("a slot kind is one of %r, not %r" % (KINDS, kind))
    if role not in ROLES:
        raise ValueError("a slot role is one of %r, not %r" % (ROLES, role))
    return Slot(lo, hi, kind, role)


def _alnum(unit):
    """Whether one unit of the source is a letter or a digit, for bytes or for str."""
    if isinstance(unit, int):
        return (48 <= unit <= 57) or (65 <= unit <= 90) or (97 <= unit <= 122)
    return unit.isalnum()


def _digit(unit):
    """Whether one unit is a decimal digit, for bytes or for str."""
    if isinstance(unit, int):
        return 48 <= unit <= 57
    return unit in "0123456789"


def _aligned(source, at, end):
    """Whether a span begins and ends on a word boundary, so it is a whole token.

    A fragment is never a value however well it scores: the reading corpus's misses
    included `tice` for `notice` and `uar` for `Guaire`, both of which are slices of
    the page and both of which are useless as an argument.
    """
    if at > 0 and _alnum(source[at - 1]):
        return False
    if end < len(source) and _alnum(source[end]):
        return False
    return True


def _whole_run(source, at, end):
    """Whether a span is the whole number the source writes there, not a piece of it.

    `_aligned` treats letters and digits alike, which is right for a word and wrong for a
    number: in `ticket 404` the span `404` is aligned at both ends, and so is `40` when
    the next byte is a space only if the page breaks the run, which it does not. The
    test that says `404` is the number is that no digit touches either end.
    """
    if at > 0 and _digit(source[at - 1]):
        return False
    if end < len(source) and _digit(source[end]):
        return False
    return True


def _candidates_py(source, slot):
    """Every distinct span of `source` inside the declared width and kind.

    Distinct rather than positional: the same word twice is one candidate, and the
    score cannot tell the two apart anyway.

    `word` admits only whole tokens and `digits` only whole numbers. Both are
    declarations rather than filters applied after the choice, because a grammar knows
    what its slot holds and the alternative is to hope the score never prefers the
    inside of a word or the first three digits of a longer number. A number is the run
    of digits that the page writes, not every prefix of it: `404` is one candidate and
    `4` and `40` are not, because a receipt that says 404 never says 4.
    """
    if slot.kind == "digits":
        # _whole_run forces the span to be the entire digit run, so the runs are the
        # candidates - enumerated by regex (C speed) instead of per position.
        pat = _DIGITS_B if isinstance(source, bytes) else _DIGITS
        return {m.group() for m in pat.finditer(source)
                if slot.lo <= len(m.group()) <= slot.hi}
    if slot.kind == "word":
        # _aligned admits only spans whose ends sit on word boundaries, so starts and
        # ends come from the boundary lists, not from every position.
        n = len(source)
        starts = [at for at in range(n) if at == 0 or not _alnum(source[at - 1])]
        ends = [e for e in range(n + 1) if e == n or not _alnum(source[e])]
        spans = set()
        for at in starts:
            lo_i = bisect_left(ends, at + slot.lo)
            hi_i = bisect_right(ends, at + slot.hi)
            for end in ends[lo_i:hi_i]:
                spans.add(source[at:end])
        return spans
    return {source[at:at + n] for n in range(slot.lo, slot.hi + 1)
            for at in range(len(source) - n + 1)}


_FASTPATH = None
_FASTPATH_TRIED = False


def _fastpath_lib():
    global _FASTPATH, _FASTPATH_TRIED
    if _FASTPATH_TRIED:
        return _FASTPATH
    _FASTPATH_TRIED = True
    if os.environ.get("REBAR_FASTPATH", "1") == "0":
        return None
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(os.path.dirname(here), "fastpath-rs", "target",
                          "release", "libfastpath.so"),
             os.environ.get("REBAR_FASTPATH_LIB", "").strip()]
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            lib.rb_candidates.restype = ctypes.c_int
            lib.rb_candidates.argtypes = [
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_int,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.rb_free_u32.restype = None
            lib.rb_free_u32.argtypes = [ctypes.POINTER(ctypes.c_uint32),
                                        ctypes.c_size_t]
            _FASTPATH = lib
            return lib
        except Exception:
            continue
    return None


def candidates(source, slot):
    """Every distinct span of `source` inside the declared width and kind.

    Rust fast path (fastpath-rs) when the library is built; the Python
    enumeration below is the fallback and the parity reference.
    """
    lib = _fastpath_lib()
    if lib is None or slot.kind != "word":
        # any/digits stay Python: the regex/comprehension versions are
        # already C-speed there and beat the FFI marshaling (measured
        # 11/12/26: any 0.3x, digits 0.2x, word 1.4x; a dedup-returning
        # Rust variant measured the same 0.2x on short sources).
        return _candidates_py(source, slot)
    try:
        import ctypes
        from array import array
        if isinstance(source, bytes):
            cps = (ctypes.c_uint32 * len(source))(*source)
            n = len(source)
            ascii_only = 1
        else:
            raw = array("I")
            raw.frombytes(source.encode("utf-32-le"))
            if raw.itemsize != 4:
                return _candidates_py(source, slot)
            cps = (ctypes.c_uint32 * len(raw))(*raw)
            n = len(raw)
            ascii_only = 0
        kind = {"any": 0, "word": 1, "digits": 2}[slot.kind]
        ptr = ctypes.POINTER(ctypes.c_uint32)()
        out_len = ctypes.c_size_t(0)
        rc = lib.rb_candidates(cps, n, slot.lo, slot.hi, kind, ascii_only,
                               ctypes.byref(ptr), ctypes.byref(out_len))
        if rc != 0:
            return _candidates_py(source, slot)
        try:
            buf = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32 * out_len.value))
            pairs = [buf.contents[i] for i in range(out_len.value)]
        finally:
            lib.rb_free_u32(ptr, out_len.value)
        return {source[pairs[i]:pairs[i + 1]]
                for i in range(0, len(pairs), 2)}
    except Exception:
        return _candidates_py(source, slot)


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
