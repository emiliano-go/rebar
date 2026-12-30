"""A sentence that tells a fact, read as topic and value: "my sister is Maria", "nadia's birthday
is 9 june", "I live in Leeds". The first two by grammar; for the last the head marks the value and
the words before it are the topic. Money spent and bookings belong to other stores.
"""
from __future__ import annotations

import re

from organ.graph.memory_turn import asks, record_like, statement_of
from organ.internal.facts import looks_secret

_KEEP = re.compile(r"^\s*(?:(?:please|also|and|btw|oh|hey)[\s,]+)*(?:(?:remember|note|know)(?:\s+that)?[\s:,]+)?|[\s,;]+(?:remember\s+(?:that|this)|btw|by the way)[\s.!]*$", re.I)
_IS = re.compile(r"^(?P<topic>(?:(?:my|our)\s+|[\w-]+(?:'s|s')\s+)\S+(?:\s+\S+){0,4}?)(?:\s+(?:is|are)(?:\s+(?:called|named))?|\s*=)\s+(?P<value>\S.*)$", re.I)
_BOTH = re.compile(r"(?:\s*[,;]\s*(?:and\s+)?|\s+and\s+)(?=(?:his|her|their|its|my|our)\s+\S+(?:\s+\S+){0,2}\s+(?:is|are)\s)", re.I)
_THEIR = re.compile(r"^(?:his|her|their|its)\s+", re.I)
_MINE = re.compile(r"^(?:my|our)\s+", re.I)
_I = re.compile(r"^(?:i|we|i'm|im|i am|we're)\b", re.I)


_LIVE = re.compile(r"^i(?:'m| am)?\s+(?:live|living)\s+in$", re.I)
_HOME = "home city"


def read(text: str, mark=None) -> list[tuple[str, str]]:
    """[(topic, value)], empty when this is not such a sentence. `mark(text)`: the words the head
    marks as what was told, for sentences about "I"."""
    body = _KEEP.sub("", _KEEP.sub("", text)).strip().rstrip(" .!")
    if not body or asks(body) or record_like(body) or looks_secret(body):
        return []
    out: list[tuple[str, str]] = []
    for part in _BOTH.split(body):
        whose = _THEIR.match(part)
        if whose and out:
            part = "my %s's %s" % (out[0][0], part[whose.end():])
        found = _IS.match(part)
        if not found:       # one part not read: none of it is, half a message is not what was told
            out = []
            break
        out.append((_MINE.sub("", found["topic"]).strip(), found["value"].strip(" .,!")))
    if out:
        return out
    if mark and _I.match(body) and statement_of(body) and not re.search(r"\d", body):
        value = mark(body)
        at = body.find(value) if value else -1
        if at > 0 and body[at + len(value):].strip(" .,!") == "":
            topic = body[:at].strip()
            return [(_HOME if _LIVE.match(topic) else topic, value)]
    return []


def sentence(topic: str, value: str) -> str:
    """The sentence a stored fact was told in."""
    if topic == _HOME:
        return "I live in %s." % value
    if _I.match(topic):
        return "%s %s." % (topic, value)
    return "%s is %s." % (topic if re.search(r"(?:'s|s')\s", topic) else "My " + topic, value)
