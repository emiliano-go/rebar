"""Clean lexical ranking of offered methods for a user clause.

BM25 over the method's name, description, parameter names/descriptions,
and declared response fields.  No benchmark-specific terms are used.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[a-zA-Z0-9]+")


def _stem(w: str) -> str:
    w = w.lower()
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "ers",
                   "er", "ed", "es", "s"):
        if len(w) - len(suffix) >= 3 and w.endswith(suffix):
            return w[:-len(suffix)]
    return w


def _tokens(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(str(text or ""))]


def _method_text(m) -> str:
    desc = str(getattr(m, "description", "") or "")
    if "tool description:" in desc.lower():
        desc = desc.split("Tool description:", 1)[1]
    bits = [str(getattr(m, "name", "") or ""), desc]
    props = getattr(m, "properties", {}) or {}
    for key, meta in props.items():
        bits.append(str(key))
        if isinstance(meta, dict):
            bits.append(str(meta.get("description") or ""))
    response = getattr(m, "response", None)
    if isinstance(response, dict):
        bits.extend(str(k) for k in response)
    return " ".join(bits)


def rank_bm25(clause: str, methods) -> list[float]:
    if not methods:
        return []
    docs = [Counter(_tokens(_method_text(m))) for m in methods]
    q = [t for t in _tokens(clause) if len(t) > 1]
    if not q:
        return [0.0] * len(methods)
    n = len(docs)
    avgdl = sum(sum(d.values()) for d in docs) / max(1, n)
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    k1, b = 1.4, 0.75
    out = []
    for d in docs:
        dl = sum(d.values()) or 1
        score = 0.0
        for t in q:
            if t not in d:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            tf = d[t]
            score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
        # Explicit method-name presence is stronger than repeated prose terms.
        name = str(getattr(methods[len(out)], "name", "") or "")
        nt = set(_tokens(name))
        if nt and nt <= set(q):
            score += 2.0
        out.append(score)
    return out
