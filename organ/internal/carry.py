"""Carry a small state through a long text: newer statements correct older ones, and a name
found in one place is followed to what is said about it elsewhere.

The idea of a gated delta state, done by code over the looks: keep one value per subject,
replace it when a later statement covers the same thing, and every step keeps its source.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from organ.internal.looks import Found, look

_NAME = re.compile(r"\b[A-Z][a-z]+\b")
_NOT_NAMES = frozenset("The This That These Those We He She They It My Your Our His Her Their "
                       "What Which Where Who When How Is Are Does Do Did On In At For Dr Mr Mrs "
                       "Also Note Please And But So If Can Could Would".split())
SAME_THING = 4.0  # a later sentence this close in score to the best one covers the same thing


@dataclass(frozen=True)
class Answer:
    found: Found
    chain: tuple[Found, ...]        # every sentence used, in the order it was used
    replaced: tuple[Found, ...] = ()  # older statements the answer supersedes


def names(text: str) -> set[str]:
    return {n for n in _NAME.findall(text) if n not in _NOT_NAMES}


def newest(candidates: list[Found], about: set[str]) -> tuple[Found, tuple[Found, ...]]:
    """Of the statements about the same subject that answer about equally well, the latest."""
    best = candidates[0]
    subject = names(best.text) & about or names(best.text)
    same = [f for f in candidates
            if subject <= names(f.text) and f.score >= best.score - SAME_THING]
    latest = max(same, key=lambda f: f.start) if same else best
    return latest, tuple(f for f in same if f is not latest)


_EARLIER = re.compile(r"\b(previous(?:ly)?|initially|originally|at first|used to|before)\b",
                      re.IGNORECASE)
CLOSE = 3.0  # reader margins this near the best are the same kind of answer


def current(question: str, spans: list[tuple[float, int, str]]) -> str:
    """The value to give from (margin, place in the text, value): the latest of the sure ones,
    or the earliest when the question asks how it was before."""
    if not spans:
        return ""
    best = max(spans)[0]
    sure = [s for s in spans if s[0] >= best - CLOSE]
    pick = min if _EARLIER.search(question) else max
    return pick(sure, key=lambda s: s[1])[2]


def carry(question: str, text: str, hops: int = 2,
          reader: Callable[..., list[Found]] = look) -> Answer | None:
    """The best current statement for `question`, following names it does not yet know."""
    got = reader(question, text, top=8)
    if not got:
        return None
    asked = names(question)
    answer, replaced = newest(got, asked)
    chain = [answer]
    known = set(asked)
    for _ in range(hops - 1):
        new = names(answer.text) - known
        if not new:
            break
        name = sorted(new)[0]
        known.add(name)
        further = [f for f in reader(f"{name}: {question}", text, top=8)
                   if name in names(f.text) and f.start != answer.start
                   and not names(f.text) & asked]
        if not further or further[0].score < answer.score - SAME_THING:
            break
        answer, older = newest(further, {name})
        replaced += older
        chain.append(answer)
    return Answer(answer, tuple(chain), replaced)
