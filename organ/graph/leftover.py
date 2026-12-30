"""What a message says beyond the values a store has fields for: the shop, with whom, what for. A store
that cannot place it still keeps it, word for word, in one column of its own (ALSO).

Code only. The values and the words that say when are taken out of the message; a stretch that is
left is kept when it says something: a word that is neither grammar nor the store's own vocabulary.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from organ.graph import reading
from organ.internal.think import _words

ALSO = "also"
# the closed set of words that tie a phrase to the rest of a sentence
_LINKS = frozenset("""about after against along among around as at because before behind below beside between by despite during
except for from in inside into like near of off on onto out outside over past per since than through till to toward towards under until via
while with within without""".split())
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_EDGE = " \t\n,;:.!?"


def rest(text: str, values: Iterable[str], known: Iterable[str]) -> str:
    """The stretches of `text` that `values` leave out. `known`: the store's own words."""
    taken = [False] * len(text)
    placed = []
    for value in sorted({v for v in values if v}, key=len, reverse=True):
        found = re.search(r"(?<!\w)%s\w*" % re.escape(value), text, re.I)       # "screw" was read in "screws"
        if found and not any(taken[found.start():found.end()]):
            taken[found.start():found.end()] = [True] * (found.end() - found.start())
            placed.append(found.start())
    when = reading.read(text).when
    own = set().union(*(_words(w) for w in known), set())
    words = list(_WORD.finditer(text))
    out, run = [], []

    def close() -> None:
        if run:
            piece = text[run[0].start():run[-1].end()]
            first = not placed or run[0].start() < min(placed)
            # in front of the first value stands the asking itself ("please put down"), unless a link opens it
            if _words(piece) - own - when and (run[0].group().lower() in _LINKS if first else True):
                out.append(piece.strip(_EDGE))
            run.clear()
    for word in words:
        if taken[word.start()] or word.group().lower() in when:
            close()
            continue
        if run and re.search(r"[,;.!?\n]", text[run[-1].end():word.start()]):
            close()
        run.append(word)
    close()
    # what only ties the next value on ("at the shop for" 12) ends before the tie
    return ", ".join(p for p in (_untied(x) for x in out) if p)


def _untied(piece: str) -> str:
    words = piece.split()
    while words and (words[-1].lower() in _LINKS or words[-1].lower() in ("a", "an", "the", "and", "i")):
        words.pop()
    while words and words[0].lower() == "and":      # "with Ana and Tom", when Ana has a field
        words.pop(0)
    return " ".join(words)
