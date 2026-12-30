"""New wording, the one thing rebar says that nobody wrote before: a note, a mail, a text said another way.

Rebar's own composer writes, code decides. It has not been taught to write yet, so nothing is routed here. Every figure, date, name and address in a draft must stand in the
request, every figure of the request must come back in it, and a draft that fails is written again.
It is said to be a draft, and it is no source: the graph keeps that one was made, not what it says.
Which drafts pass is `passes`, proven in proofs/RebarDraft.lean. Whether a draft is well written, or
says a thing without figure or name that the person did not say, is not proven.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import NamedTuple

TRIES = 4
_GAP = re.compile(r"\[[^\]\n]{1,40}\]")
_FIGURE = re.compile(r"\d+(?:[.,:]\d+)*")
_ADDRESS = re.compile(r"\S+@\S+|(?:https?://|www\.)\S+")
_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_CALENDAR = frozenset("""monday tuesday wednesday thursday friday saturday sunday january february march april june july august
september october november december today tomorrow yesterday tonight""".split())
_NUMBERS = {w: str(n) for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


class Marks(NamedTuple):
    figures: frozenset[str]     # numbers and the days they may stand for
    names: frozenset[str]       # names, days and addresses


class Draft(NamedTuple):
    text: str
    left_out: tuple[str, ...]   # figures of the request it does not have


def marks(text: str, every_word: bool = False) -> Marks:
    """What in a text can be a claim: figures, days, addresses, and words written as names.
    `every_word`: of the request, where any word may come back as a name."""
    text = _GAP.sub(" ", text)
    names = {a.lower().rstrip(".,;)") for a in _ADDRESS.findall(text)}
    bare = _ADDRESS.sub(" ", text)
    figures = {f.replace(",", ".") for f in _FIGURE.findall(bare)}
    for line in bare.splitlines():
        words = list(_WORD.finditer(line))
        # a line of nothing but names is how a letter is signed
        signed = bool(words) and len(words) <= 3 and all(w[0][0].isupper() for w in words) and line.rstrip()[-1:].isalpha()
        for i, word in enumerate(words):
            low = word[0].lower()
            opens = not signed and (i == 0 or bool(re.search(r"[.!?:]\W*$", line[:word.start()])))
            if low in _NUMBERS and every_word:
                figures.add(_NUMBERS[low])
            if every_word or low in _CALENDAR and not (opens and low in ("today", "tomorrow", "tonight", "yesterday")) \
                    or word[0][0].isupper() and not opens and low not in ("i", "i'm", "i’m", "i'd", "i’d", "i'll", "i’ll", "i've", "i’ve"):
                names.add(low.removesuffix("'s").removesuffix("’s"))
    return Marks(frozenset(figures), frozenset(names))


def passes(claims: Iterable[str], asked: Iterable[str]) -> bool:
    """Nothing claimed that was not asked. proofs/RebarDraft.lean"""
    return set(claims) <= set(asked)


def best(drafts: Iterable[tuple[str, frozenset[str], frozenset[str]]], asked: frozenset[str], needed: frozenset[str]) -> tuple[str, frozenset[str]] | None:
    """Of (text, claims, figures) the first that passes and leaves nothing out, else the one that
    passes and leaves out least, with what it leaves out. proofs/RebarDraft.lean"""
    kept = None
    for text, claims, figures in drafts:
        if not passes(claims, asked):
            continue
        lost = needed - figures
        if kept is None or len(lost) < len(kept[1]):
            kept = (text, lost)
        if not lost:
            break
    return kept


def write(request: str, model: Callable[[str, int], str] | None = None, seen: Callable[[str, bool], None] = lambda text, ok: None) -> Draft | None:
    """The draft to show, or None when none of the tries kept to the request."""
    model = model or _model
    asked = marks(request, every_word=True)
    allowed = asked.figures | asked.names
    said = frozenset(f.replace(",", ".") for f in _FIGURE.findall(_ADDRESS.sub(" ", request)))

    def drafts():
        for at in range(TRIES):
            text = model(request, at).strip()
            found = marks(text)
            claims, spelt = found.figures | found.names, marks(text, every_word=True).figures
            ok = bool(text) and passes(claims, allowed)
            seen(text, ok)
            if text:
                yield text, frozenset(claims), found.figures | spelt
    got = best(drafts(), allowed, said)
    return Draft(got[0], tuple(sorted(got[1]))) if got else None


def _model(request: str, at: int) -> str:
    """One draft by rebar's own composer (looped T5, web-rs); each try goes one loop deeper."""
    from organ import web_cpu_runtime
    return web_cpu_runtime.generate_looped(request, min(4, at + 1))
