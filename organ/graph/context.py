"""What a follow-up question leaves unsaid, filled from the turns before it. Code only.

    meanings("How heavy is it?", [("Who commands the Meridian Star?", "Ana Ruiz commands it.")])
    -> ["How heavy is the Meridian Star?", "How heavy is Ana Ruiz?"]

The readings come likeliest first: what the last question named, then what its answer named, then
older turns. A question that names its own subject has no other reading.
"""
from __future__ import annotations

import re

_PRONOUN = re.compile(r"\b(its|it|she|her|hers|he|him|his|they|them|their|that one|there)\b", re.IGNORECASE)
_AND = re.compile(r"^\s*(?:and|what about|how about)\s+(?P<rest>[^?]+?)\s*\?\s*$", re.IGNORECASE)
# someone, not something: with nobody named, nobody outside can know who is meant
_SOMEONE = re.compile(r"\b(?:she|her|hers|he|him|his)\b", re.IGNORECASE)
_ASKS = re.compile(r"^(?:who|what|which|when|where|why|how|is|are|was|were|do|does|did|can|could|has|have|will)\b",
                   re.IGNORECASE)
_NAME = re.compile(r"(?:\b(?:the|The) )?(?:[A-ZÀ-Ý][\w'-]*)(?: (?:of |de |del )?[A-ZÀ-Ý][\w'-]*)*")
_NOT_NAMES = frozenset(
    "who what which when where why how is are was were do does did can could the a an i it its he she they "
    "and or in on at of for from with about here there this that these those yes no ok according quote "
    "from source sources your my me you we our their his her them him monday tuesday wednesday thursday "
    "friday saturday sunday january february march april may june july august september october november "
    "december tell give show list find please hello thanks sorry".split())
MAX_TURNS = 6


def names(text: str) -> list[str]:
    """Capitalised runs that name something, in the order written."""
    out = []
    for found in _NAME.findall(re.sub(r"https?://\S+|\S+\.(?:txt|md|pdf)\b", " ", text)):
        words = found.split()
        while words and words[0].lower() in _NOT_NAMES:
            words = words[1:]
        if words:
            article = "the " if found.lower().startswith("the ") else ""
            out.append(article + " ".join(words))
    return list(dict.fromkeys(out))


def unnamed(text: str) -> bool:
    """Does it speak of a he or a she that nothing in it names?"""
    return bool(_SOMEONE.search(text)) and not names(text)


def meanings(text: str, earlier: list[tuple[str, str]]) -> list[str]:
    """Self-contained readings of a follow-up; [] when it needs none or nothing earlier fits."""
    text = text.strip()
    if not text.endswith("?") or not earlier:
        return []
    recent = earlier[-MAX_TURNS:][::-1]
    again = _AND.match(text)
    if again and (_ASKS.match(again["rest"]) or _PRONOUN.search(again["rest"])):
        text, again = again["rest"] + "?", None        # "and when was he born?" is a whole question
    if again:               # "and the Blue Heron?": the last question, about this instead
        for question, _ in recent:
            old = names(question)
            if old and not _AND.match(question):
                return [question.replace(old[-1], again["rest"])]
        return []
    if names(text) or not _PRONOUN.search(text):
        return []
    found: list[str] = []
    who = _SOMEONE.search(text) is not None
    for question, answer in recent:
        asked, said = names(question), names(answer)
        # "who wrote X?" then "he": the person in the answer, not X. "it" is what was asked about
        person = who and question.strip().lower().startswith("who")
        found += said + asked if person else asked + said
    out = []
    for name in dict.fromkeys(found):
        def put(m, name=name):
            word = m.group().lower()
            if word in ("its", "his", "their") or (word == "her" and re.match(r"\s+\w", text[m.end():])):
                return name + "'s"
            return "in " + name if word == "there" else name
        out.append(_PRONOUN.sub(put, text, count=1))
    return out
