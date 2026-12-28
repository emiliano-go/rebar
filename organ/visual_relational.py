"""Relational reasoning over a document's table grid.

A document question is often a join: find the row the question names, then
the column it names, then read the cell - or compare two such cells, or take
the best row of a column. The grid reader already rebuilds rows, columns,
headers and sections; this organ treats its records as a small relation and
answers the join/aggregate/compare intents over them, with a confidence that
the VQA organ can weigh against the other readers.

Pure OCR in, a grounded answer or None out.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import OcrResult
from organ.visual_grid import Grid, Record, build_grid, grid_records

_MAX_RE = re.compile(r"\b(?:highest|maximum|max|largest|greatest|most|top|peak)\b", re.I)
_MIN_RE = re.compile(r"\b(?:lowest|minimum|min|smallest|least|bottom)\b", re.I)
_SUM_RE = re.compile(r"\b(?:total|sum|combined|altogether)\b", re.I)
_AVG_RE = re.compile(r"\b(?:average|mean)\b", re.I)
_DIFF_RE = re.compile(r"\b(?:difference|differ|gap|more than|less than)\b", re.I)
_RATIO_RE = re.compile(r"\bratio\b|\bdivided by\b", re.I)
_COUNT_ABOVE_RE = re.compile(r"\bhow many\b.*\b(?:above|over|greater than|more than|below|under|less than)\b", re.I)


@dataclass
class RelationalAnswer:
    answer: str
    confidence: float
    reason: str
    citations: List[Dict[str, Any]] = field(default_factory=list)

    def to_tuple(self) -> Tuple[str, bool, str, List[Dict[str, Any]]]:
        return self.answer, False, self.reason, self.citations


def _terms(text: str) -> List[str]:
    try:
        from organ.consumer import episodic_scoring as ES
        return list(ES._qterms(text).keys())
    except Exception:
        _fell_back()
        stop = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "is",
                "are", "was", "were", "what", "which", "who", "how", "many",
                "much", "and", "or", "by", "with", "has", "have", "did"}
        return [t for t in (x.lower() for x in re.findall(r"[A-Za-z0-9.]+", text or ""))
                if len(t) > 1 and t not in stop]


def _overlap(terms: Sequence[str], text: str) -> Tuple[float, List[str]]:
    if not terms:
        return 0.0, []
    hay = set(_terms(text))
    hits = [t for t in terms if t in hay]
    return len(hits) / len(terms), hits


def _idf(records: Sequence[Record], terms: Sequence[str]) -> Dict[str, float]:
    import math
    n = max(1, len(records))
    df: Dict[str, int] = {}
    for rec in records:
        for tok in set(_terms(rec.header + " " + rec.row_label)):
            df[tok] = df.get(tok, 0) + 1
    return {t: math.log((n + 1) / (df.get(t, 0) + 1)) + 1.0 for t in terms}


def _weighted(hits: Sequence[str], weights: Dict[str, float]) -> float:
    total = sum(weights.values()) or 1.0
    return sum(weights.get(t, 1.0) for t in hits) / total


def _fmt(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _query(records: Sequence[Record], question: str) -> Optional[RelationalAnswer]:
    terms = _terms(question)
    if not terms:
        return None
    weights = _idf(records, terms)
    rows = [r for r in records if len(r.row_label.split()) <= 12]
    if not rows:
        return None
    scored = []
    for rec in rows:
        h_frac, h_hits = _overlap(terms, rec.header)
        r_frac, r_hits = _overlap(terms, rec.row_label)
        score = 1.6 * _weighted(h_hits, weights) + 1.0 * _weighted(r_hits, weights)
        if rec.numeric is not None:
            score += 0.1
        scored.append((score, h_frac, r_frac, rec))
    scored.sort(key=lambda s: s[0], reverse=True)

    # Comparison over a column ("which ... has the highest ...").
    if _MAX_RE.search(question) or _MIN_RE.search(question):
        col_scores: Dict[int, float] = {}
        for _s, h, _r, rec in scored:
            if rec.numeric is None:
                continue
            col_scores[rec.col] = max(col_scores.get(rec.col, 0.0), h)
        if col_scores:
            col = max(col_scores, key=lambda c: col_scores[c])
            vals = [(r.numeric, r) for _s, h, _r, r in scored
                    if r.col == col and r.numeric is not None and h >= 0.6 * col_scores[col]]
            if len(vals) >= 2:
                pick = max(vals, key=lambda v: v[0]) if _MAX_RE.search(question) \
                    else min(vals, key=lambda v: v[0])
                rec = pick[1]
                if re.match(r"^\s*(?:who|which)\b", question, re.I):
                    label = rec.row_label
                    if label:
                        return RelationalAnswer(label, 0.7, "rel_argmax_row", [rec.to_citation()])
                return RelationalAnswer(_fmt(pick[0]), 0.7, "rel_argmax", [rec.to_citation()])

    # Difference/ratio of the two best-matching values.
    if _DIFF_RE.search(question) or _RATIO_RE.search(question):
        named = []
        for _s, _h, r, rec in scored:
            if rec.numeric is None or r == 0:
                continue
            if any(rec.row_label == n.row_label for n in named):
                continue
            named.append(rec)
            if len(named) == 2:
                break
        if len(named) == 2:
            a, b = named[0].numeric, named[1].numeric
            if _RATIO_RE.search(question) and b:
                return RelationalAnswer(_fmt(a / b), 0.55, "rel_ratio",
                                        [n.to_citation() for n in named])
            return RelationalAnswer(_fmt(abs(a - b)), 0.55, "rel_difference",
                                    [n.to_citation() for n in named])

    # Count/aggregate over the best column.
    if _SUM_RE.search(question) or _AVG_RE.search(question) or _COUNT_ABOVE_RE.search(question):
        col_scores: Dict[int, float] = {}
        for _s, h, _r, rec in scored:
            if rec.numeric is not None:
                col_scores[rec.col] = max(col_scores.get(rec.col, 0.0), h)
        if col_scores:
            col = max(col_scores, key=lambda c: col_scores[c])
            vals = [r.numeric for _s, h, _r, r in scored
                    if r.col == col and r.numeric is not None]
            if _COUNT_ABOVE_RE.search(question):
                m = re.search(r"\b(\d+(?:\.\d+)?)\b", question)
                if m and vals:
                    threshold = float(m.group(1))
                    below = bool(re.search(r"\b(?:below|under|less than)\b", question, re.I))
                    count = sum(1 for v in vals if (v < threshold if below else v > threshold))
                    return RelationalAnswer(str(count), 0.6, "rel_count_threshold", [])
            if vals:
                val = sum(vals) / len(vals) if _AVG_RE.search(question) else sum(vals)
                return RelationalAnswer(_fmt(val), 0.55, "rel_aggregate", [])

    # Plain join: the cell at (best row, best column).
    best = scored[0]
    if best[1] > 0 and best[2] > 0:
        rec = best[3]
        return RelationalAnswer(rec.value, round(min(1.0, best[1] + best[2]), 3),
                                "rel_join", [rec.to_citation()])
    # A named row with an ambiguous column: the row label itself may be it.
    if best[2] >= 0.5 and best[1] == 0:
        rec = best[3]
        if rec.row_label and rec.numeric is None:
            return RelationalAnswer(rec.row_label, 0.45, "rel_row", [rec.to_citation()])
    return None


def answer_relational(ocr: OcrResult, question: str) -> Optional[RelationalAnswer]:
    """The relational answer over the page grid, or None."""
    grid: Optional[Grid] = build_grid(ocr)
    if grid is None:
        return None
    records = grid_records(grid)
    if not records:
        return None
    return _query(records, question)
