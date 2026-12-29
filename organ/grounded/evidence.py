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


def conflict_among(question: str, sentences: list[str], indices: list[int]) -> dict:
    """Group candidate answer values across candidate indices.

    Returns ``conflict`` only when at least two candidate sentences yield
    different normalized values for a supported answer type. Sentences that
    yield no extractable value are ignored.
    """
    groups: dict[str, list[int]] = {}
    per_index: dict[int, list[str]] = {}
    for i in indices:
        if not 0 <= i < len(sentences):
            continue
        vals = extract_answer_values(question, sentences[i])
        if not vals:
            continue
        per_index[i] = vals
        for value in vals:
            groups.setdefault(value, []).append(i)
    single = {
        i: values[0] for i, values in per_index.items() if len(values) == 1
    }
    single_groups: dict[str, list[int]] = {}
    for i, value in single.items():
        single_groups.setdefault(value, []).append(i)
    return {
        "conflict": len(single_groups) > 1 and len(single) > 1,
        "values": per_index,
        "groups": single_groups,
    }


def missing_anchors(question: str, sentence: str) -> list[str]:
    """Named/numeric question anchors absent from a candidate quotation."""
    from organ.grounded.engine import anchors

    raw = anchors(question)
    if not raw:
        return []
    low = sentence.lower()
    return [word for word in raw.split()
            if word.lower() not in low]


def deterministic_answer_ok(question: str, sentence: str,
                            context: str | None = None) -> bool:
    """Whether a sentence carries broad, type-compatible answer evidence.

    This is a conservative fallback signal only: it requires an extracted
    answer value, all question anchors, and some question-content overlap.
    """
    if not sentence or not extract_answer_values(question, sentence):
        return False
    scope = sentence if context is None else sentence + "\n" + context
    if missing_anchors(question, scope):
        return False
    content = {
        word for word in neural.tokenize(question)
        if word not in _STOP_NAMES and len(word) > 2
    }
    if not content:
        return True
    sentence_words = set(neural.tokenize(sentence))
    return len(content & sentence_words) >= max(1, (len(content) + 3) // 4)


def deterministic_fallback_ok(question: str, sentence: str, context: str,
                              legacy_decision: str) -> bool:
    """Validated fallback for out-of-domain evidence.

    Typed questions require answer evidence; untyped questions additionally
    accept a single unambiguous legacy selection with contextual anchors and
    question content overlap.
    """
    if deterministic_answer_ok(question, sentence, context):
        return True
    if neural._question_types(question) is not None:
        return False
    if legacy_decision != "single" or len(sentence) < 20:
        return False
    if missing_anchors(question, context):
        return False
    content = {
        word for word in neural.tokenize(question)
        if word not in _STOP_NAMES and len(word) > 2
    }
    if not content:
        return True
    sentence_words = set(neural.tokenize(sentence))
    return len(content & sentence_words) >= max(1, (len(content) * 34 + 99) // 100)
