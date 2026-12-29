"""Deterministic evidence checks for grounded answer selection.

These checks do not decide semantics. They enforce quotation integrity,
extract candidate answer values for broad answer-type classes, and expose
conflicting candidate values so the NN verifier (or the loop) can resolve them
or abstain. They may use regular expressions because they are deterministic
organelles, not neural runtime modules.
"""
from __future__ import annotations

import re

from organ.grounded import neural

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_NUM_RE = re.compile(r"\b(?:\d[\d,.]*|zero|one|two|three|four|five|six|"
                     r"seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
                     r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
                     r"thirty|forty|fifty|sixty|seventy|eighty|ninety)\b",
                     re.I)
_REF_RE = re.compile(r"\b\d+:\d+\b")
_STRUCTURAL_BEFORE = re.compile(
    r"\b(?:section|chapter|verse|line|page|book|part|article|clause|"
    r"rule|step|item|exhibit|appendix|figure|table|no|number)\.?\s*$",
    re.I)
_STOP_NAMES = {
    "the", "a", "an", "this", "that", "these", "those", "he", "she", "it",
    "they", "we", "you", "i", "his", "her", "its", "their", "our", "your",
    "and", "but", "or", "so", "then", "now", "there", "here", "when", "where",
    "who", "what", "which", "why", "how", "and", "for", "with", "from", "into",
    "unto", "upon", "also", "all", "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "ten", "first", "last", "lord", "god",
}
_TYPE_EXTRACTION = {"count", "money", "person", "place"}


def _question_words(question: str) -> set[str]:
    return set(neural.tokenize(question))


def _normalise_number(raw: str) -> str:
    low = raw.lower().strip()
    if low in _NUMBER_WORDS:
        return str(_NUMBER_WORDS[low])
    return low.replace(",", "").rstrip(".")


def extract_answer_values(question: str, sentence: str) -> list[str]:
    """Broad candidate answer values for typed questions, normalized for comparison."""
    expected = neural._question_types(question)
    if expected is None:
        return []
    types = set(expected) & _TYPE_EXTRACTION
    if not types:
        return []
    values: list[str] = []
    if types & {"count", "money", "time", "date"}:
        qnums = set(_question_words(question))
        refs = [(match.start(), match.end()) for match in _REF_RE.finditer(sentence)]
        all_tokens = neural.tokenize(question)
        unit_words = {
            word for word in all_tokens
            if word not in _STOP_NAMES and word not in _NUMBER_WORDS
            and len(word) > 2 and word in sentence.lower()
        }
        found: list[tuple[str, int, int]] = []
        for match in _NUM_RE.finditer(sentence):
            raw = match.group(0)
            if raw.lower() in qnums:
                continue
            start, end = match.start(), match.end()
            if any(start < ref_end and end > ref_start for ref_start, ref_end in refs):
                continue
            if _STRUCTURAL_BEFORE.search(sentence[max(0, start - 28):start]):
                continue
            value = _normalise_number(raw)
            found.append((value, start, end))
        if unit_words and found:
            near = []
            for value, start, end in found:
                window = sentence[max(0, start - 24):min(len(sentence), end + 32)].lower()
                if any(re.search(r"\b" + re.escape(unit) + r"\b", window)
                       for unit in unit_words):
                    near.append(value)
            if near:
                found = [(value, start, end) for value, start, end in found
                         if value in near]
        for value, _start, _end in found:
            if value not in values:
                values.append(value)
    if types & {"person", "place"}:
        qwords = _question_words(question)
        for index, (raw, start, end) in enumerate(neural.tokens_with_spans(sentence)):
            if len(raw) <= 1 or not raw[:1].isalpha():
                continue
            low = raw.lower()
            if low in qwords or low in _STOP_NAMES or low in neural._PRONOUNS:
                continue
            if low in neural._MONTH_DAY:
                continue
            if index == 0:
                if not raw[:1].isupper() or low in neural._INITIAL_STOP:
                    continue
            elif not (raw[:1].isupper() or (raw.isupper() and len(raw) > 1)):
                continue
            if low not in values:
                values.append(low)
    return values


def quote_valid(sentence: str, doc: str | None) -> bool:
    return doc is None or (bool(sentence) and sentence in doc)


def missing_anchors(question: str, sentence: str) -> list[str]:
    """Named/numeric question anchors absent from a candidate quotation."""
    from organ.grounded.engine import anchors

    raw = anchors(question)
    if not raw:
        return []
    low = sentence.lower()
    return [word for word in raw.split()
            if word.lower() not in low]
