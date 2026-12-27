"""Review saved statements: merge repeats and retire what a later statement replaced.

Code only, and nothing is erased: a retired statement is marked superseded and the change is
logged, so it can be put back. A statement is retired automatically only when it repeats a
later one, or when the later one says it changed. Two values for the same thing with no such
word are reported as a conflict and both stay.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_CONTRACTIONS = {"'s": " is", "'m": " am", "'re": " are"}
_FILLER = frozenset("a an the so well also just".split())
_CUES = re.compile(r"\b(now|actually|instead|no longer|from now on|changed|moved|switched)\b")
_SUBJECT = re.compile(r"^(?P<subject>.+?\b(?:is|are|am)\b|i (?:live|work|study) (?:in|at|for))\s+"
                      r"(?P<value>.+)$")


@dataclass(frozen=True)
class Change:
    kind: str      # "repeat" | "replaced" | "conflict"
    older: str     # statement id
    newer: str     # statement id


def _plain(text: str) -> str:
    low = text.lower().replace("\u2019", "'")
    for short, long in _CONTRACTIONS.items():
        low = re.sub(r"\b(i|it|he|she|that|we|they)" + short + r"\b", r"\1" + long, low)
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", low)
    return " ".join(w for w in words if w not in _FILLER)


def _fact(plain: str) -> tuple[str, str] | None:
    """(what it is about, the value), without the words that only say it changed."""
    cleaned = " ".join(_CUES.sub(" ", plain).split())
    found = _SUBJECT.match(cleaned)
    return (found["subject"], found["value"]) if found else None


def review(statements: Sequence[tuple[str, str]]) -> list[Change]:
    """`statements` are (id, text) of the live ones, oldest first."""
    out: list[Change] = []
    retired: set[str] = set()
    for at in range(len(statements) - 1, -1, -1):
        newer_id, newer = statements[at]
        if newer_id in retired:
            continue
        text, fact = _plain(newer), _fact(_plain(newer))
        for older_id, older in statements[:at]:
            if older_id in retired:
                continue
            past = _plain(older)
            if past == text:
                out.append(Change("repeat", older_id, newer_id))
                retired.add(older_id)
                continue
            before = _fact(past)
            if not fact or not before or fact[0] != before[0]:
                continue
            if fact[1] == before[1]:
                out.append(Change("repeat", older_id, newer_id))
                retired.add(older_id)
            elif _CUES.search(newer.lower()):
                out.append(Change("replaced", older_id, newer_id))
                retired.add(older_id)
            else:
                out.append(Change("conflict", older_id, newer_id))
    return out
