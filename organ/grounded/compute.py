"""Sums the sources do not state: code finds the amounts and does the arithmetic.

Only when it is unambiguous: one source shares a name or number with the question, and it holds
exactly the amounts the operation needs. The reply shows the sum and the sentences it came from.
"""
from __future__ import annotations

import re
from decimal import Decimal

from organ.grounded.quote import spans

_LEFT = re.compile(r"\b(still (owe|owed|due|to pay)|left (to pay|over)|remaining|outstanding|falta|queda)\b", re.I)
_TOTAL = re.compile(r"\b(in total|altogether|combined|sum of|en total)\b", re.I)
_PAID = re.compile(r"\b(paid|spent|used|received|refunded|pagad[oa]s?)\b", re.I)
_MONEY = re.compile(r"(?:(?<=[€$£])\s?\d[\d,]*(?:\.\d+)?)|\b\d[\d,]*(?:\.\d+)?(?=\s?(?:euros?|dollars?|pounds?|€))")
_KEY = re.compile(r"\b(?:[A-Z]*\d[\w-]*|[A-Z][a-z]{2,})\b")
_ASKING = {"What", "How", "Who", "When", "Where", "Which", "Is", "Are", "The"}


def compute(question: str, docs: list[str]):
    """(expression, result, [(doc number, sentence)]) or None."""
    left, total = _LEFT.search(question), _TOTAL.search(question)
    if not (left or total):
        return None
    keys = {k for k in _KEY.findall(question) if k not in _ASKING}
    about = [n for n, d in enumerate(docs) if keys & set(_KEY.findall(d))]
    if len(about) != 1:
        return None
    n = about[0]
    found = []
    for s in spans(docs):
        if s.src == n:
            sentence = docs[n][s.start:s.start + s.length]
            found += [(Decimal(m.group().replace(",", "").strip()), sentence) for m in _MONEY.finditer(sentence)]
    lines = [(n, s) for s in dict.fromkeys(s for _, s in found)]
    if left:
        paid = [a for a, s in found if _PAID.search(s)]
        owed = [a for a, s in found if not _PAID.search(s)]
        if len(owed) == 1 and paid and sum(paid) <= owed[0]:
            expression = " − ".join(str(a) for a in [owed[0], *paid])
            return expression, owed[0] - sum(paid), lines
        return None
    if len(found) < 2:
        return None
    return " + ".join(str(a) for a, _ in found), sum(a for a, _ in found), lines
