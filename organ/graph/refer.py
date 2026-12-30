"""What a follow-up leaves unsaid, found by the input head in what was said before.

    complete(model, "How many can you have per acre?", [("Can you milk goats?", "Yes, ...")])
    -> "How many goats can you have per acre?" or, when the place is not marked, "... per acre, goats?"

The head marks two spans: the words of the question that point back ("it", "the second one", none),
and the words before it they stand for (none: the question says it all). Code puts them together.
"""
from __future__ import annotations

import re

import numpy as np

POINTS = "the words here that stand for something said before"
TURNS, WORDS = 2, 60        # how much of the talk before is read
_WHOSE = frozenset(("its", "his", "her", "their", "whose"))      # English has no others


def asks(question: str) -> str:
    return "what is left unsaid in: " + question


def before(earlier: list[tuple[str, str]]) -> str:
    """The last turns as the head reads them, the latest first."""
    return " / ".join("%s %s" % (q.strip(), " ".join(a.split()[:WORDS])) for q, a in earlier[-TURNS:][::-1])


def marked(model, pairs: list[tuple[str, str]]) -> list[tuple[int, int]]:
    """(start, end) of the span marked in each text for its question; (0, 0) for none."""
    start, end, offsets, _ = model.spans([q for q, _ in pairs], [t for _, t in pairs])
    out = []
    for s, e, at in zip(start, end, offsets):
        a = int(np.argmax(s))
        b = a + int(np.argmax(e[a:a + 16]))
        out.append((int(at[a][0]), int(at[b][1])) if a else (0, 0))
    return out


def put(question: str, points: tuple[int, int], subject: str) -> str:
    """The question with its subject said."""
    a, b = points
    if b > a:
        whose = question[a:b].lower() in _WHOSE and re.match(r"\s+\w", question[b:])
        return question[:a] + subject + ("'s" if whose else "") + question[b:]
    return "%s, %s?" % (question.rstrip(" ?.!"), subject)


def complete(model, question: str, earlier: list[tuple[str, str]]) -> str:
    """The question as it would be asked on its own; unchanged when it leaves nothing unsaid."""
    if not earlier:
        return question
    said = before(earlier)
    points, (a, b) = marked(model, [(POINTS, question), (asks(question), said)])
    return put(question, points, said[a:b].strip()) if b > a else question
