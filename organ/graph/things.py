"""A message read as what it tells: the things in it, what is said of each, and how each stands.

    "gave 12 for a scarf and 8 for gloves" -> [Thing("scarf", "happened", {"paid": "12"}),
                                               Thing("gloves", "happened", {"paid": "8"})]

The input head reads; nothing here looks for a phrase. The figures of the message are the proof:
`unread` lists those no thing accounts for, and a message with any is asked about, never saved.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from organ.graph import meaning

MOST = 8        # things in one message
_FIGURE = re.compile(r"(?<![\w.,])\d+(?:[.,:]\d+)*")


@dataclass
class Thing:
    name: str
    status: str
    parts: dict[str, str] = field(default_factory=dict)
    sure: float = 1.0       # the least certain choice made about it


def _marked(model, questions: list[str], text: str) -> list[str]:
    """The words the head marks as the answer to each question; "" when the message does not say."""
    start, end, offsets, _ = model.spans(questions, [text] * len(questions))
    out = []
    for s, e, at in zip(start, end, offsets):
        a = int(np.argmax(s))
        b = a + int(np.argmax(e[a:a + 12]))
        out.append(text[int(at[a][0]):int(at[b][1])].strip() if a else "")
    return out


def names(model, text: str) -> list[str]:
    """The things the message tells about, in order."""
    out: list[str] = []
    question = meaning.first()
    while len(out) < MOST:
        name = _marked(model, [question], text)[0]
        if not name or name.lower() in (x.lower() for x in out):
            break
        out.append(name)
        question = meaning.following(name)
    return out


def read(model, text: str) -> list[Thing]:
    out = []
    for name in names(model, text):
        status, sure = meaning.choose(model, "status", meaning.about(name, text))
        parts = {}
        for role, part in zip(meaning.ROLE, _marked(model, [meaning.said_of(name, r) for r in meaning.ROLE], text)):
            if not part or part.lower() == name.lower():
                continue
            said, chance = meaning.choose(model, "role", meaning.about(part, text))
            # asked both ways: the part has this role, and it is this thing it belongs to
            if said == role and _marked(model, [meaning.link(part)], text)[0].lower() == name.lower():
                parts[role] = part
                sure = min(sure, chance)
        out.append(Thing(name, status, parts, sure))
    return out


def unread(text: str, things: list[Thing]) -> list[str]:
    """The figures of the message that nothing read accounts for."""
    left = _FIGURE.findall(text)
    for t in things:
        for figure in _FIGURE.findall(" ".join([t.name, *t.parts.values()])):
            if figure in left:
                left.remove(figure)
    return left
