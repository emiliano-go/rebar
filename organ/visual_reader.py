"""Deterministic OCR evidence reader for the visual organ.

Pure functions: OCR lines in, grounded spans or an abstention out. Ranks rows
by IDF-weighted question overlap, returns the minimal typed span, and
cross-references Rebar records when a control handle supplies them.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.non_generative_pipeline import EvidenceSpan
from organ.visual_core import (
    OcrLine,
    OcrResult,
    _AMOUNT_LINE_RE,
    _DATE_RE,
    _STOPWORDS,
    _WORD_RE,
)

def _content_tokens(text: str) -> List[str]:
    return [
        m.group(0).lower()
        for m in _WORD_RE.finditer(text or "")
        if len(m.group(0)) > 1 and m.group(0).lower() not in _STOPWORDS
    ]

def _group_ocr_rows(lines: Sequence[OcrLine]) -> List[OcrLine]:
    """Group OcrLines sharing overlapping vertical Y-bands into logical horizontal rows sorted left-to-right."""
    if not lines:
        return []
    if len(lines) == 1:
        return list(lines)

    # Sort by vertical center then left coordinate
    ordered = sorted(
        lines,
        key=lambda ln: (ln.bbox[1] + max(1, ln.bbox[3]) * 0.5, ln.bbox[0], ln.line_index),
    )

    bands: List[List[OcrLine]] = []
    band_meta: List[Tuple[float, float]] = []  # (y_center, max_h)

    for ln in ordered:
        h = float(max(1, ln.bbox[3]))
        y_c = float(ln.bbox[1]) + h * 0.5
        placed = False
        for idx, (b_y, b_h) in enumerate(band_meta):
            if abs(y_c - b_y) <= 0.6 * max(h, b_h):
                bands[idx].append(ln)
                # Update band centroid & max height
                cur = bands[idx]
                new_y = sum(x.bbox[1] + max(1, x.bbox[3]) * 0.5 for x in cur) / len(cur)
                new_h = max(float(max(1, x.bbox[3])) for x in cur)
                band_meta[idx] = (new_y, new_h)
                placed = True
                break
        if not placed:
            bands.append([ln])
            band_meta.append((y_c, h))

    merged: List[OcrLine] = []
    for band in bands:
        band.sort(key=lambda ln: (ln.bbox[0], ln.line_index))
        if len(band) == 1:
            merged.append(band[0])
            continue
        left = min(ln.bbox[0] for ln in band)
        top = min(ln.bbox[1] for ln in band)
        right = max(ln.bbox[0] + max(0, ln.bbox[2]) for ln in band)
        bottom = max(ln.bbox[1] + max(0, ln.bbox[3]) for ln in band)
        merged.append(
            OcrLine(
                line_index=min(ln.line_index for ln in band),
                text="  ".join(ln.text.strip() for ln in band if ln.text.strip()),
                confidence=round(sum(ln.confidence for ln in band) / len(band), 2),
                bbox=(left, top, max(0, right - left), max(0, bottom - top)),
                word_count=sum(ln.word_count for ln in band),
            )
        )

    merged.sort(key=lambda ln: (ln.bbox[1], ln.line_index))
    return merged

def _ocr_spans(ocr: OcrResult, max_spans: int = 40, rows: Optional[Sequence[OcrLine]] = None) -> List[EvidenceSpan]:
    """Convert OCR lines (or row-grouped lines) into line-level `EvidenceSpan`s for verify-first QA."""
    source_lines = list(rows) if rows is not None else ocr.lines
    spans: List[EvidenceSpan] = []
    for ln in source_lines[:max_spans]:
        spans.append(
            EvidenceSpan(
                span_id=f"ocr_L{ln.line_index}",
                source="image:ocr",
                text=ln.text,
                retrieval_score=round(ln.confidence / 100.0, 4),
                line_start=ln.line_index,
                line_end=ln.line_index,
            )
        )
    return spans

_ANSWER_UNIT_WORDS = frozenset((
    "of", "and", "the", "for", "in", "at", "on", "de", "la", "del", "du",
    "von", "van", "&",
))

_STREET_WORD_RE = re.compile(
    r"\b(?:st|street|ave|avenue|rd|road|blvd|boulevard|dr|drive|suite|floor|"
    r"fl|n\.?w\.?|s\.?e\.?|n\.?e\.?|s\.?w\.?)\b", re.I)

_NAME_SUFFIX_RE = re.compile(
    r"\b(?:Ltd|Limited|Inc|Corp|Corporation|Company|Co|University|College|"
    r"Foundation|Association|Committee|Council|Centre|Center|Bank|Group|"
    r"Institute|Department|Ministry|Agency|Board)\b", re.I)

def _trim_span(span: str) -> str:
    """A span without the OCR punctuation that is layout, not answer."""
    return (span or "").strip(" \t.,;:|-_/\\'\"()[]{}")

def _strip_label(span: str, matched: Sequence[str]) -> str:
    """Drop a leading label the question already named: "Presiding: X" -> X.

    Only a real label is dropped: a colon inside the value ("11:14", a type
    annotation in code) leaves the span alone because the part before it is
    not the question's own word.
    """
    head, sep, tail = span.partition(":")
    if not (sep and tail.strip()):
        return span
    if re.search(r"\d", head):
        return span  # "Thu 3:00" / "Stage 2:" is a value, not a label
    head_toks = _content_tokens(head)
    if not any(tok in head_toks for tok in matched):
        return span
    if len(set(head_toks) - set(matched)) > 1:
        return span
    return _trim_span(tail)

def _cap_phrase(text: str, start: int) -> str:
    """The capitalized phrase around offset `start`, unit words included."""
    toks = list(re.finditer(r"[A-Za-z0-9&'’.\-]+", text))
    idx = None
    for i, m in enumerate(toks):
        if m.start() <= start < m.end() or m.start() >= start:
            idx = i
            break
    if idx is None:
        return ""
    cap = re.compile(r"[A-Z][A-Za-z0-9&'’.\-]*")
    lo = idx
    while lo > 0 and (cap.fullmatch(toks[lo - 1].group(0)) or
                      toks[lo - 1].group(0).lower() in _ANSWER_UNIT_WORDS):
        lo -= 1
    hi = idx
    while hi + 1 < len(toks) and (cap.fullmatch(toks[hi + 1].group(0)) or
                                 toks[hi + 1].group(0).lower() in _ANSWER_UNIT_WORDS):
        hi += 1
    while lo < hi and toks[lo].group(0).lower() in _ANSWER_UNIT_WORDS:
        lo += 1
    while hi > lo and toks[hi].group(0).lower() in _ANSWER_UNIT_WORDS:
        hi -= 1
    return _trim_span(text[toks[lo].start():toks[hi].end()])

def _answer_type(question: str) -> str:
    """The kind of value the question asks for, from its own words."""
    ql = (question or "").lower()
    if re.search(r"\b(?:who|whom)\b", ql):
        return "name"
    if re.search(r"\b(?:how many|number of|no\. of|count of|how often|"
                 r"strength|headcount)\b", ql):
        return "count"
    if re.search(r"\b(?:what|which)\s+year\b|\bwhen\b.*\byear\b|"
                 r"\byear\b.*\b(?:was|did|were)\b", ql):
        return "year"
    if re.search(r"\b(?:percent|percentage|share|proportion)\b", ql):
        return "percent"
    if re.search(r"\b(?:how much|price|cost|amount|total|salary|fee|budget|"
                 r"revenue)\b", ql):
        return "amount"
    if re.search(r"\b(?:what time|when)\b", ql) and re.search(
            r"\b(?:open|close|start|end|time)\b", ql):
        return "time"
    if re.search(r"\b(?:date|when was|when did|day)\b", ql):
        return "date"
    if re.search(r"\baddress\b", ql):
        return "address"
    if re.search(r"\bwhere\b|\blocation\b|\bcity\b|\bcountry\b", ql):
        return "place"
    if re.search(r"\b(?:name|who)\b", ql):
        return "name"
    return "generic"

def _ocr_evidence_units(rows: Sequence[OcrLine]) -> List[Dict[str, Any]]:
    """Overlapping row windows as evidence units (one row, two, three).

    A pair covers "label on one line, value on the next"; a triple covers a
    table header with its row. Duplicates are removed by text, and every
    unit keeps the row indexes it came from so a citation can name the OCR
    line the answer was copied from.
    """
    units: List[Dict[str, Any]] = []
    seen = set()

    def add(text: str, idxs: List[int], conf: float) -> None:
        key = " ".join(text.split()).lower()
        if not key or key in seen:
            return
        seen.add(key)
        units.append({"text": text, "rows": list(idxs), "conf": conf})

    for i, ln in enumerate(rows):
        add(ln.text, [i], ln.confidence)
    for width in (2, 3):
        for i in range(len(rows) - width + 1):
            window = rows[i:i + width]
            add("  ".join(ln.text for ln in window),
                list(range(i, i + width)),
                sum(ln.confidence for ln in window) / width)
    return units

def _rank_ocr_units(units: Sequence[Dict[str, Any]],
                    q_toks: Sequence[str],
                    answer_type: str) -> List[Dict[str, Any]]:
    """IDF-weighted question overlap, with a small answer-type prior.

    A word that occurs on one row ("deveshwar") says more about which row the
    question is about than one that occurs everywhere ("the", "company"), and
    a unit that actually contains a value of the asked type is preferred over
    a header that merely repeats the question's words.
    """
    n = max(1, len(units))
    df: Dict[str, int] = {}
    for unit in units:
        for tok in set(_content_tokens(unit["text"])):
            df[tok] = df.get(tok, 0) + 1
    weights = {tok: math.log((n + 1) / (df.get(tok, 0) + 1)) + 1.0
               for tok in q_toks}
    total = sum(weights.values()) or 1.0
    ranked: List[Dict[str, Any]] = []
    for unit in units:
        toks = set(_content_tokens(unit["text"]))
        matched = [tok for tok in q_toks if tok in toks]
        if not matched:
            continue
        type_hits = len(_typed_spans(unit["text"], answer_type, matched))
        item = dict(unit)
        item["matched"] = matched
        item["coverage"] = len(matched) / max(1, len(q_toks))
        item["score"] = (sum(weights[tok] for tok in matched) / total
                         + (0.12 if type_hits else 0.0))
        item["type_hits"] = type_hits
        ranked.append(item)
    ranked.sort(key=lambda u: (u["score"], u["coverage"], u["conf"]),
                reverse=True)
    return ranked

def _typed_spans(text: str, answer_type: str,
                 matched: Sequence[str]) -> List[str]:
    """Minimal spans of the asked type inside one evidence unit."""
    if answer_type == "year":
        return [m.group(0) for m in re.finditer(r"\b(?:1[6-9]|20)\d{2}\b",
                                               text)]
    if answer_type == "count":
        out = []
        for m in re.finditer(r"\b\d{1,6}\b", text):
            if 1900 <= int(m.group(0)) <= 2099:
                continue  # a year is not a count
            out.append(m.group(0))
        return out
    if answer_type == "percent":
        return [m.group(0).strip() for m in
                re.finditer(r"\d+(?:[.,]\d+)?\s*%", text)]
    if answer_type == "amount":
        return [m.group(0).strip() for m in _AMOUNT_LINE_RE.finditer(text)]
    if answer_type == "time":
        times = [m.group(0).strip() for m in re.finditer(
            r"\b\d{1,2}[:.]\d{2}(?:\s*[ap]\.?m\.?)?\b", text, re.I)]
        if len(times) >= 2:
            first, second = times[0], times[1]
            mer = re.search(r"[ap]\.?m\.?$", second, re.I)
            if mer and not re.search(r"[ap]\.?m\.?$", first, re.I):
                first = first + mer.group(0)
            return ["%s to %s" % (first, second)] + times
        return times
    if answer_type == "date":
        return [m.group(0).strip() for m in _DATE_RE.finditer(text)]
    if answer_type == "address":
        if re.search(r"\d", text) and (_STREET_WORD_RE.search(text)
                                       or text.count(",") >= 2):
            return [_trim_span(text)]
        return []
    if answer_type == "place":
        out = []
        for m in re.finditer(r"\b(?:in|at|located in|city of)\s+", text, re.I):
            phrase = _cap_phrase(text, m.end())
            if phrase:
                out.append(_trim_span(phrase))
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) >= 2 and re.match(r"[A-Z]", parts[-1]):
            out.append(_trim_span(parts[-1]))
        out.extend(_cap_phrase(text, m.start())
                   for m in re.finditer(r"[A-Z][A-Za-z0-9&'’.\-]*", text))
        return [s for s in out if s]
    if answer_type == "name":
        out = []
        for m in re.finditer(r"[A-Z][A-Za-z0-9&'’.\-]*", text):
            phrase = _cap_phrase(text, m.start())
            if not phrase:
                continue
            sm = _NAME_SUFFIX_RE.search(phrase)
            if sm and sm.start() > 0:
                phrase = phrase[:sm.end()]
            words = phrase.split()
            if len(words) > 6:
                phrase = " ".join(words[:6])
            out.append(_trim_span(phrase))
        return out
    # generic: the token window covering the matched question words
    words = list(re.finditer(r"\S+", text))
    idxs = [i for i, w in enumerate(words)
            if any(tok in _content_tokens(w.group(0)) for tok in matched)]
    if not idxs:
        return [_trim_span(text)]
    lo, hi = min(idxs), max(idxs)
    return [_trim_span(" ".join(w.group(0) for w in words[lo:hi + 1]))]

def _answer_from_ocr_units(
    ocr: OcrResult,
    question: str,
) -> Tuple[str, bool, str, List[Dict[str, Any]]]:
    """(answer, abstained, reason, citations) from ranked OCR evidence.

    Abstains only when no content word of the question occurs anywhere in
    the OCR text: a page that mentions the subject is answered from, even
    when the typed span is imperfect, because an empty answer scores as
    nothing while a grounded one can still be partly right.
    """
    rows = _group_ocr_rows(ocr.lines) or list(ocr.lines)
    if not rows:
        return "", True, "no_ocr_rows", []
    q_toks: List[str] = []
    for tok in _content_tokens(question):
        if tok not in q_toks:
            q_toks.append(tok)
    if not q_toks:
        return "", True, "no_question_content", []
    answer_type = _answer_type(question)
    ranked = _rank_ocr_units(_ocr_evidence_units(rows), q_toks, answer_type)
    if not ranked:
        return "", True, "no_content_match", []
    best: Optional[Tuple[Tuple[Any, ...], str, Dict[str, Any]]] = None
    for unit in ranked[:12]:
        if answer_type == "generic":
            # A generic question has no value type to anchor on, so the unit
            # is read row by row: the row that explains most of the question
            # is the answer, and a neighbour is appended only when that row
            # was a bare label (one extra word) and the neighbour completes
            # it with the value ("Contract review with Pablo" + its time).
            row_idxs = unit["rows"]
            lead = max(
                row_idxs,
                key=lambda i: (len(set(_content_tokens(rows[i].text))
                                  & set(unit["matched"])),
                               rows[i].confidence))
            span = _trim_span(rows[lead].text)
            extras = set(_content_tokens(span)) - set(unit["matched"])
            if len(extras) <= 1 and len(rows) > 1:
                for near in (lead + 1, lead - 1):
                    if 0 <= near < len(rows) and near != lead:
                        span = (span + "  " + _trim_span(rows[near].text)
                                if near > lead else
                                _trim_span(rows[near].text) + "  " + span)
                        break
            span = _strip_label(span, unit["matched"])
            key = (unit["score"], unit["coverage"], -len(span))
            if best is None or key > best[0]:
                best = (key, span, unit)
            continue
        for span in _typed_spans(unit["text"], answer_type, unit["matched"]):
            span = _trim_span(span)
            if not span:
                continue
            span = _strip_label(span, unit["matched"])
            quality = 1 if (answer_type == "time" and " to " in span) else 0
            key = (unit["score"], unit["coverage"], quality, -len(span))
            if best is None or key > best[0]:
                best = (key, span, unit)
    if best is None:
        unit = ranked[0]
        return (_trim_span(unit["text"]), False, "ocr_idf_unit",
                [{"source": "image:ocr:L%d" % rows[i].line_index,
                  "text": rows[i].text} for i in unit["rows"][:3]])
    _key, span, unit = best
    citations = [{"source": "image:ocr:L%d" % rows[i].line_index,
                  "text": rows[i].text} for i in unit["rows"][:3]]
    return span, False, "ocr_idf_typed", citations

def _cross_reference_records(ctl: Any, ocr_text: str, question: str) -> List[Dict[str, Any]]:
    """Optionally cross-reference OCR tokens against the user's Rebar SQLite records."""
    if ctl is None or not ocr_text:
        return []
    store = getattr(ctl, "store", None)
    if store is None or not hasattr(store, "list_records"):
        return []
    try:
        rows = store.list_records()
    except Exception:
        return []
    ocr_toks = set(_content_tokens(ocr_text))
    q_toks = set(_content_tokens(question))
    matches: List[Dict[str, Any]] = []
    for row in rows[:200]:
        if not isinstance(row, dict):
            continue
        blob = " ".join(str(v) for v in row.values() if v is not None)
        r_toks = set(_content_tokens(blob))
        overlap = r_toks & ocr_toks
        if len(overlap) >= 2 or (q_toks and (r_toks & q_toks) and overlap):
            matches.append({
                "id": row.get("id"),
                "table": row.get("table") or row.get("kind") or "record",
                "overlap": sorted(overlap)[:6],
                "preview": blob[:160],
            })
            if len(matches) >= 5:
                break
    return matches
