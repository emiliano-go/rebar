"""The operator words of a question, read by code, so a head pick can be checked against them.

Each class names the plain operations it fits. A question that names one class may only be
run as one of those operations (or as an operation outside this table, which is not checked).
"""
from __future__ import annotations

import re

_CLASSES = {
    "power": (re.compile(r"\bpower\b|\bsquared\b|\bcubed\b|\bexponent|\braise \d|\^|\*\*",
                         re.IGNORECASE), {"power"}),
    "multiply": (re.compile(r"\btimes\b|\bmultipl(?:y|ied|ies|ying|ication)\b|"
                            r"\d\s*[x×]\s*\d|\d[\d,.]*\s+by\s+\d|\*", re.IGNORECASE), {"multiply"}),
    "divide": (re.compile(r"\bdivided by\b|\bdivide[sd]?\b|\bsplit\b|\bper person\b|\bshared?\b"
                          r"|/|÷", re.IGNORECASE), {"divide"}),
    "add": (re.compile(r"\bplus\b|\badd(?:ed|s|ing)?\b|\bsum\b|\btotal of\b|\+", re.IGNORECASE),
            {"add"}),
    "subtract": (re.compile(r"\bminus\b|\bsubtract(?:ed|s|ing)?\b|\btake away\b|\bless than\b|"
                            r"\bdifference\b|\bleft\b|\bmore\b.*\bthan\b|(?<=\d)\s*-\s*(?=\d)", re.IGNORECASE),
                 {"subtract"}),
}
# the plain operations this module checks; any other operation is left alone
CHECKED = {"power", "multiply", "divide", "add", "subtract"}
PLAIN = {"multiply", "divide", "add", "subtract"}  # two-slot operations: a and b


def named(question: str) -> set[str]:
    """The operations the question's operator words fit (empty when it names none)."""
    found: set[str] = set()
    for pattern, ops in _CLASSES.values():
        if pattern.search(question):
            found |= ops
    return found


def fits(op: str, question: str) -> bool:
    """False only when the question names operations and `op` is a checked one that is not among
    them. An operation outside CHECKED always fits, so this never blocks percentages or taxes."""
    if op not in CHECKED:
        return True
    names = named(question)
    return not names or op in names
