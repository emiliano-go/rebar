"""The shape a question asks for, and the value of a sentence written in that shape.

Code only, no model. It reads two things: what kind of value the question wants (a time, a date,
a number, a list in order) and, when the question names a written form ("HH:MM AM/PM",
"alphabetical order"), it rewrites a value found in the sentence into that form. It never makes
a value up: every part of the result is read from the sentence, which stays quoted beside it.
"""
from __future__ import annotations

import re

_HALF = {"morning": "AM", "afternoon": "PM", "evening": "PM", "night": "PM"}
_TIME = re.compile(
    r"(?<![\d:])(?P<h>\d{1,2})(?::(?P<m>[0-5]\d))?\s*(?P<ap>[ap])\.?\s?m\.?(?![a-z])"
    r"|(?<![\d:])(?P<h2>\d{1,2})(?::(?P<m2>[0-5]\d))?\s*(?:o'clock\s+)?(?:in the|at)\s+(?P<part>morning|afternoon|evening|night)"
    r"|\b(?P<word>noon|midnight)\b", re.I)
_MONTH = (r"(?:january|february|march|april|may|june|july|august|september|october|november|december)")
_LOOKS = {
    "time": _TIME,
    "date": re.compile(rf"\b{_MONTH}\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(?:19|20)\d\d\b"
                       r"|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b|\b(?:today|tomorrow|yesterday|next week|last week)\b", re.I),
    "number": re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|hundred|"
                         r"thousand|million|once|twice)\b", re.I),
}
_ASKS = (
    ("time", r"\bHH:MM\b|\bwhat time\b|\bat what (?:time|hour)\b|\b(?:after|before|by|until) what time\b"),
    ("date", r"\bwhat (?:date|day|month|year)\b|^\W*when\b|\bwhich (?:day|month|year)\b"),
    ("number", r"\bhow (?:many|much|long|old|often|far)\b|\bwhat (?:percentage|amount|number)\b"),
)
_STOP = frozenset("the a an is are was were do does did i my me we our you your to of in on at for and or "
                  "what which when where who how time return format usually".split())


_IMPERATIVE = re.compile(r"^(?:return|respond|answer|reply|give|write|format|present|list|provide|use)\b", re.I)
_FORM_WORDS = re.compile(r"\bformat\b|\balphabetical order\b|\be\.g\.|\bas ['\"]|\bHH:MM\b", re.I)


def strip_format(question: str) -> str:
    """The question without its answer-format instructions ("Return the time in the format
    HH:MM AM/PM (e.g. 01:30 AM)." or "List them in alphabetical order as 'a, b, c'."). Those
    sentences say how to write the answer, not what to find, so retrieval and reading must not
    see them. The question itself is returned unchanged when nothing is left after stripping.
    """
    sentences = re.split(r"(?<=[?!])\s+|(?<=\.)\s+(?=[A-Z])", question.strip())
    kept = []
    for sentence in sentences:
        bare_form = "HH:MM" in sentence and not sentence.rstrip().endswith("?")
        instruction = _IMPERATIVE.match(sentence.strip()) and _FORM_WORDS.search(sentence)
        if bare_form or instruction:
            continue
        kept.append(sentence)
    core = " ".join(kept).strip()
    return core or question


def kind(question: str) -> str | None:
    """"time", "date", "number", or None when the question asks for no checkable kind."""
    for name, asks in _ASKS:
        if re.search(asks, question, re.I):
            return name
    return None


def holds(asked: str | None, text: str) -> bool:
    """Whether `text` contains a value of the asked kind. True when no kind is asked."""
    return asked is None or bool(_LOOKS[asked].search(text))


def clock(match: re.Match) -> str | None:
    """A matched time as HH:MM AM/PM, or None when it is not a time on a 12-hour clock."""
    if match["word"]:
        return "12:00 PM" if match["word"].lower() == "noon" else "12:00 AM"
    hour = int(match["h"] or match["h2"])
    minute = match["m"] or match["m2"] or "00"
    if not 1 <= hour <= 12:
        return None
    half = match["ap"].upper() + "M" if match["ap"] else _HALF[match["part"].lower()]
    return f"{hour:02d}:{minute} {half}"


def _words(text: str) -> set[str]:
    """Content words, hyphenated ones joined, so "pick-up" meets "pickup"."""
    joined = text.lower().replace("-", "")
    return {w[:6] for w in re.findall(r"[a-z]+", joined) if w not in _STOP}


def _one_time(question: str, sentence: str) -> str | None:
    """The time the question is about: the only one, or the one in the clause that shares the most
    words with the question. Two equally good clauses with different times give none."""
    scored = []
    sentence = re.sub(r"^[^:,;.]{1,40}:\s", "", sentence)      # a "Daycare: ..." heading covers every clause
    for clause in re.split(r"[,;]|\band\b|\bbut\b", sentence):
        for match in _TIME.finditer(clause):
            value = clock(match)
            if value:
                scored.append((len(_words(clause) & _words(question)), value))
    if not scored:
        return None
    best = max(score for score, _ in scored)
    values = {value for score, value in scored if score == best}
    return values.pop() if len(values) == 1 else None


def _listed(sentence: str) -> list[str]:
    """The items of the sentence's "a, b, and c" list, single words or short phrases."""
    item = r"[A-Za-z][\w-]*(?: [a-z][\w-]*)?"
    found = re.search(rf"((?:[A-Za-z][\w-]*, )+[A-Za-z][\w-]*,? (?:and|or) {item})", sentence)
    if not found:
        return []
    items = [p.strip() for p in re.split(r",\s*(?:and |or )?|\s+(?:and|or)\s+", found.group(1)) if p.strip()]
    return items if len(items) >= 3 else []


def shaped(question: str, sentence: str) -> str | None:
    """The answer in the written form the question names, read from `sentence`; None when the
    question names no form this can write, or the sentence does not hold the value."""
    if re.search(r"\bHH:MM\b", question):
        return _one_time(question, sentence)
    if re.search(r"\balphabetical order\b", question, re.I):
        items = _listed(sentence)
        return ", ".join(sorted((i[0].upper() + i[1:] for i in items), key=str.lower)) if items else None
    return None
