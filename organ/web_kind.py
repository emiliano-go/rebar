"""Can this sentence hold the answer at all? Code decides what code can, before the models judge.

A sentence is kept from the judge when it lacks the kind of thing the question asks for (a name
for "who", a year for "what year", an amount of money for a price), or when it speaks of the
question's subject only inside words it attributes to somebody: what a critic wrote about a book
states nothing about who wrote the book.

    can_answer(question, sentence, title) -> bool
"""
from __future__ import annotations

import re

from organ import web_find

_NUMBER_WORD = (r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|hundred|thousand|million|"
                r"billion|half|quarter|once|twice|no|none|single|couple")
_MONTH = (r"january|february|march|april|may|june|july|august|september|october|november|december|"
          r"jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec")
_DATE = (r"\b\d{3,4}s?\b|\b\d{1,2}(st|nd|rd|th)\b|\b(%s)\b|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|"
         r"\b(spring|summer|autumn|fall|winter|century|yesterday|today|tomorrow)\b" % _MONTH)
# (what the question looks like, what a sentence that can answer it holds); the first that asks wins
_KINDS = (
    (r"\b(what|which) year\b|\bin what year\b", r"\b(1[0-9]|20)\d\d\b"),
    (r"\bwhat time\b|\bopening (time|hours)\b", r"\b\d{1,2}[:h.]\d\d\b|\b\d{1,2}\s?([ap]\.?m\b)|\b(noon|midnight|o'clock|24 hours)\b"),
    (r"^\s*when\b|\bwhat date\b|\bon what day\b", _DATE),
    (r"\b(cost|costs|price|fee|fare|rent)\b|\bhow much (is|are|does|do|for)\b.*\b(ticket|pass|plan|subscription|entry)\b",
     r"[$\u20ac\u00a3\u00a5]\s?\d|\d[\d.,]*\s?([$\u20ac\u00a3\u00a5]|(euros?|dollars?|pounds?|usd|eur|gbp|chf|yen|cents?|pence)\b)|"
     r"\b(usd|eur|gbp|chf)\s?\d|\bfree\b"),
    (r"\bhow (many|old|tall|long|far|high|deep|fast|heavy)\b|\bwhat (is|was) the (population|height|length|distance)\b",
     r"\d|\b(%s)\b" % _NUMBER_WORD),
)
# "who can", "who should": the answer is a kind of person, which need not be named
_WHO = re.compile(r"^\s*(who(se)?|by whom)\b(?!\s+(can|could|may|might|should|must|needs?|is eligible|qualifies)\b)", re.I)
_NAME = re.compile(r"\b[A-Z\u00c0-\u00de][\w'\u2019\-]+")
_OPENERS = frozenset("""the a an in on at of it he she they this that these those there as for and but or after
before when while although however also today since during with by from his her their its our your my we you i""".split())
# what somebody wrote or said, in quotation marks after the words that attribute it to them
_ATTRIBUTED = re.compile(
    r"\b(wrote|writes|said|says|argued?|argues|noted?|notes|stated|states|observed|observes|remarked|remarks|"
    r"claimed|claims|explained|explains|commented|comments|according to [^,]{2,60})\b[^\"\u201c]{0,40}"
    r"(\"|\u201c)[^\"\u201d]*(\"|\u201d|$)", re.I)


def _names_beyond(question: str, sentence: str) -> bool:
    """Does the sentence name somebody or something the question did not?"""
    asked = set(web_find.TOKEN_RE.findall(question.lower()))
    for m in _NAME.finditer(sentence):
        word = m.group(0).lower()
        if word not in _OPENERS and not set(web_find.TOKEN_RE.findall(word)) <= asked:
            return True
    return False


def _subject_only_attributed(question: str, sentence: str, title: str) -> bool:
    bare = _ATTRIBUTED.sub(r"\1", sentence)
    if bare == sentence:
        return False
    names = web_find.proper_terms(question)
    if not names:
        return False
    said = set(web_find.TOKEN_RE.findall(bare.lower()))
    whole = set(web_find.TOKEN_RE.findall(sentence.lower()))
    tokens = [t for n in names for t in web_find.TOKEN_RE.findall(n)]
    return all(t in whole for t in tokens) and not all(t in said for t in tokens)


def can_answer(question: str, sentence: str, title: str = "") -> bool:
    if _subject_only_attributed(question, sentence, title):
        return False
    if _WHO.search(question or ""):
        return _names_beyond(question, sentence)
    for asks, holds in _KINDS:
        if re.search(asks, question or "", re.I):
            return bool(re.search(holds, sentence, re.I))
    return True
