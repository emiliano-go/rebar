"""Deterministic OCR evidence reader for the visual organ.

Pure functions: OCR lines in, grounded spans or an abstention out. Ranks rows
by IDF-weighted question overlap, returns the minimal typed span, and
cross-references Rebar records when a control handle supplies them.
"""
from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.non_generative_pipeline import EvidenceSpan
from organ.visual_classify import wants_chart_reader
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


# Cardinal number words ("ten male rats", "four weeks") answer "how many"
# questions whose value OCR states as a word, not a digit. Sorted longest
# first so "twenty" binds before "tw" fragments.
_CARDINALS = (
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
    "ninety", "twelve", "eleven", "zero", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine", "ten", "hundred", "thousand",
    "million",
)
_CARDINAL_WORD_RE = re.compile(
    r"\b(?:twenty[ -]?(?:one|two|three|four|five|six|seven|eight|nine)?|"
    r"thirty[ -]?(?:one|two|three|four|five|six|seven|eight|nine)?|"
    r"forty[ -]?(?:one|two|three|four|five|six|seven|eight|nine)?|"
    r"fifty[ -]?(?:one|two|three|four|five|six|seven|eight|nine)?|"
    r"sixty[ -]?(?:one|two|three|four|five|six|seven|eight|nine)?|"
    r"seventy[ -]?(?:one|two|three|four|five|six|seven|eight|nine)?|"
    r"eighty[ -]?(?:one|two|three|four|five|six|seven|eight|nine)?|"
    r"ninety[ -]?(?:one|two|three|four|five|six|seven|eight|nine)?|"
    r"twelve|eleven|ten|nine|eight|seven|six|five|four|three|two|one|zero)\b",
    re.I)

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

_ORG_TAIL_RE = re.compile(
    r"\b(?:Ltd|Limited|Inc|Corp|Corporation|Company|Co|LLC|LLP|Pvt|Private|"
    r"Bank|Group|Foundation|University|College|Institute|Centre|Center|"
    r"Hospital|Agency|Authority|Board|Council|Committee|Department|"
    r"Ministry|Association|Trust|Society)\b\.?", re.I)

_ORG_SUFFIX_WORDS = (
    "limited", "ltd", "incorporated", "inc", "corporation", "corp",
    "company", "llc", "llp", "private", "pvt", "bank", "group",
    "foundation", "university", "college", "institute", "centre", "center",
    "hospital", "agency", "authority", "board", "council", "committee",
    "department", "ministry", "association", "trust", "society",
)

_PHONE_RE = re.compile(r"(?:\+\d[\d\s()./-]{6,}\d|\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_TIME_RE = re.compile(r"\b\d{1,2}[:.]\d{2}(?:\s*[ap]\.?m\.?)?\b", re.I)
_PERCENT_RE = re.compile(r"\d+(?:[.,]\d+)?\s*%")
_YEAR_RE = re.compile(r"\b(?:1[6-9]|20)\d{2}\b")
_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z0-9][\w.'-]*(?:\s+[\w.'-]+){0,6}"
    r"(?:\b(?:st|street|ave|avenue|rd|road|blvd|boulevard|dr|drive|suite|"
    r"floor|fl|lane|ln|way|place|pl)\b\.?)",
    re.I,
)
_ZIP_RE = re.compile(r"\b[A-Z]\.?\s*(?:[A-Z]\.?\s*){0,3}\d{5}(?:-\d{4})?\b|\b\d{5}(?:-\d{4})?\b")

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
    if re.search(r"\bbrands?\b|\bbrand\s+name\b", ql):
        return "brand"
    if re.search(r"\bto\s+whom\b|\brecipient\b|\baddressed\s+to\b|"
                 r"\bsent\s+to\b", ql):
        return "person"
    if re.search(r"\b(?:who|whom)\b", ql):
        return "name"
    if re.search(r"\b(?:how many|number of|no\. of|count of|how often|"
                 r"strength|headcount)\b", ql):
        return "count"
    if re.search(r"\b(?:what|which)\s+year\b|\bwhen\b.*\byear\b|"
                 r"\byear\b.*\b(?:was|did|were)\b", ql):
        return "year"
    if re.search(r"\b(?:percent|percentage|share|proportion)\b|%", ql):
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
    if re.match(r"^\s*(?:is|are|was|were|does|do|did|can|could|has|have|"
                r"will|would|should)\b", ql):
        return "yesno"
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
        # A count stated as a word ("ten male rats", "four weeks") is the
        # answer too; the number word precedes the noun it counts.
        for m in _CARDINAL_WORD_RE.finditer(text):
            nxt = text[m.end():m.end() + 24]
            if re.match(r"\s+[a-z]+", nxt):
                out.append(m.group(0).lower())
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
    if answer_type == "brand":
        out = []
        for m in re.finditer(r"[A-Z][A-Za-z0-9&'’.\-]*", text):
            phrase = _cap_phrase(text, m.start())
            if not phrase or _ORG_TAIL_RE.search(phrase):
                continue
            if len(phrase.split()) > 5:
                phrase = " ".join(phrase.split()[:5])
            out.append(_trim_span(phrase))
        return out
    if answer_type == "yesno":
        return [m.group(0) for m in re.finditer(
            r"\b(?:yes|no|true|false)\b", text, re.I)]
    # generic: the token window covering the matched question words
    words = list(re.finditer(r"\S+", text))
    idxs = [i for i, w in enumerate(words)
            if any(tok in _content_tokens(w.group(0)) for tok in matched)]
    if not idxs:
        return [_trim_span(text)]
    lo, hi = min(idxs), max(idxs)
    return [_trim_span(" ".join(w.group(0) for w in words[lo:hi + 1]))]

def _answer_primary(
    ocr: OcrResult,
    question: str,
    image: Optional[Any] = None,
    page_kind: Optional[str] = None,
    classification: Any = None,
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
    page_top = getattr(classification, "top_label", "") or ""
    grid_allowed = page_top not in (
        "screenshot_ui", "photo_or_non_text", "code_snippet")
    # Tables and forms are grids first: a cell at the row/column intersection
    # is more reliable than a line window that repeats the header words.
    prefer_grid = (page_kind != "chart" or page_top in (
        "table_spreadsheet", "form_document", "document_text",
        "receipt_invoice"))
    if prefer_grid and grid_allowed:
        grid = _try_grid(ocr, question)
        if grid is not None:
            return grid
    # A page laid out as a grid is read as one: the answer is the cell where
    # the row the question names meets the column it names, which line-level
    # ranking cannot express.
    # The page kind is the primary route: a chart page sends every data
    # question to the chart reader, whether or not the wording names a graph.
    # Label/yes-no questions stay with the text reader. Callers that do not
    # supply a page kind keep the chart-reader layout heuristic plus the
    # explicit chart-term fallback, so an old direct call still works. The
    # image is passed through so chart geometry can recover values OCR cannot
    # pair.
    chart_like = False
    if os.environ.get("REBAR_VISION_CHART", "1") not in ("0", "false", "off"):
        if page_kind is not None:
            chart_like = wants_chart_reader(question, page_kind)
        if not chart_like and wants_chart_reader(question, "chart"):
            if re.search(r"\b(?:graph|chart|line|bar|axis|legend|plotted?|series)\b",
                         question or "", re.I):
                chart_like = True
            else:
                # The chart reader's own layout heuristic still gets its say:
                # a plot our page classifier called a document (or a caller
                # that supplied no page kind) must not lose the route the
                # chart reader would have taken.
                try:
                    from organ.visual_chart_geom import looks_like_chart

                    chart_like = looks_like_chart(question, ocr, classification)
                except Exception:
                    chart_like = False
    if chart_like and getattr(classification, "top_label", None) != "code_snippet":
        try:
            from organ.visual_chart import answer_chart

            hit = answer_chart(ocr, question, image=image)
            if hit:
                answer, reason, citations = hit
                return answer, False, reason, citations
        except Exception:
            pass
    if not prefer_grid and grid_allowed:
        grid = _try_grid(ocr, question)
        if grid is not None:
            return grid
    # Schedule pages state an event and its time in different cells: pair
    # them before ranking lines, which cannot see across a row boundary.
    if answer_type == "time":
        timed = _time_for_event(rows, q_toks, question)
        if timed is not None:
            return timed
    asked_time = _TIME_RE.search(question or "")
    if asked_time and re.search(r"\b(?:what|which)\b", question, re.I):
        at_time = _event_at_time(rows, asked_time.group(0))
        if at_time is not None:
            return at_time
    if answer_type == "address" or re.search(r"\baddress\b", question or "", re.I):
        addr = _address_answer(rows)
        if addr is not None:
            return addr
    if answer_type == "place":
        explicit = _explicit_place(rows)
        if explicit is not None:
            return explicit
    special = _special_reader(rows, question, q_toks)
    if special is not None:
        return special
    # A label/value pair is a spatial relation, not a bag of shared words.
    kv = _spatial_kv_answer(ocr, question, q_toks)
    if kv is not None:
        return kv
    quoted = _quoted_label_value_answer(rows, question)
    if quoted is not None:
        span, idx = quoted
        return span, False, "ocr_quoted_label_value", [
            {"source": f"image:ocr:L{rows[idx].line_index}",
             "text": rows[idx].text}]
    # "What is the name of the Dealer?" is answered by the row under the
    # Dealer header, not by whichever capitalised token ranked first.
    if re.search(r"\b(?:name|company|dealer|brand|foundation|manufacturer|"
                 r"seller|vendor|bank|organi[sz]ation)\b", question or "", re.I):
        labelled = _label_value_answer(rows, q_toks, question)
        if labelled is not None:
            span, idx = labelled
            return span, False, "ocr_label_value", [
                {"source": f"image:ocr:L{rows[idx].line_index}",
                 "text": rows[idx].text}]
    ranked = _rank_ocr_units(_ocr_evidence_units(rows), q_toks, answer_type)
    if not ranked:
        if grid_allowed:
            grid = _try_grid(ocr, question)
            if grid is not None:
                return grid
        typed = _typed_answer(rows, question, q_toks)
        if typed is not None:
            return typed
        return "", True, "no_content_match", []
    best: Optional[Tuple[Tuple[Any, ...], str, Dict[str, Any], int]] = None
    row_context = _row_contexts(rows)
    context_toks = [set(_content_tokens(c)) for c in row_context]
    ctx_df: Dict[str, int] = {}
    for toks in context_toks:
        for tok in toks:
            ctx_df[tok] = ctx_df.get(tok, 0) + 1
    q_token_set = set(q_toks)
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
            span = _best_clause(span, q_toks, question)
            span = _strip_label(span, unit["matched"])
            span = _compress_answer_span(span, answer_type, q_toks, question)
            key = (unit["score"], unit["coverage"], -len(span))
            if best is None or key > best[0]:
                best = (key, span, unit, lead)
            continue
        # Read each row of the window on its own: "Previous year (82.85%)"
        # must beat "Current Year (79.23%)" for a previous-year question,
        # and the window's combined text cannot say which row a span is on.
        for ri in unit["rows"]:
            row_text = rows[ri].text
            # A row inherits the section it sits under ("Imported :",
            # "Indigenous :"), and a rare shared word ("indigenous") says
            # more about the right row than a common one ("current").
            row_hits = sum(1.0 / ctx_df.get(tok, 1)
                           for tok in (q_token_set & context_toks[ri]))
            for span in _typed_spans(row_text, answer_type, unit["matched"]):
                span = _trim_span(span)
                if not span:
                    continue
                span = _strip_label(span, unit["matched"])
                span = _compress_answer_span(span, answer_type, q_toks, question)
                quality = 1 if (answer_type == "time" and " to " in span) else 0
                # The row's own evidence outranks the window's: a window can
                # score high on a section title while the value it contains
                # belongs to a different row.
                key = (row_hits, unit["score"], unit["coverage"], quality,
                       -len(span))
                if best is None or key > best[0]:
                    best = (key, span, unit, ri)
    if best is None:
        if grid_allowed:
            grid = _try_grid(ocr, question)
            if grid is not None:
                return grid
        typed = _typed_answer(rows, question, q_toks)
        if typed is not None:
            return typed
        if answer_type == "generic":
            unit = ranked[0]
            span = _compress_answer_span(
                _trim_span(unit["text"]), answer_type, q_toks, question)
            if span:
                row0 = rows[unit["rows"][0]]
                return span, False, "ocr_idf_typed", [
                    {"source": f"image:ocr:L{row0.line_index}",
                     "text": row0.text}]
        unit = ranked[0]
        span = _compress_answer_span(
            _trim_span(unit["text"]), answer_type, q_toks, question)
        if span:
            row0 = rows[unit["rows"][0]]
            return span, False, "ocr_idf_unit", [
                {"source": f"image:ocr:L{row0.line_index}",
                 "text": row0.text}]
        return "", True, "no_typed_span", []
    _key, span, unit, row_idx = best
    citations = [{"source": "image:ocr:L%d" % rows[row_idx].line_index,
                  "text": rows[row_idx].text}]
    return span, False, "ocr_idf_typed", citations


def _row_contexts(rows: Sequence[OcrLine]) -> List[str]:
    """Each row's text plus the section header it falls under."""
    out: List[str] = []
    section = ""
    for ln in rows:
        txt = ln.text.strip()
        if (txt and len(txt.split()) <= 6 and not re.search(r"\d", txt)
                and (txt.endswith(":") or txt.isupper())):
            section = txt
        out.append((section + " " + txt).strip() if section else txt)
    return out


def _best_clause(text: str, q_toks: Sequence[str], question: str) -> str:
    """The clause of a long OCR line that answers the question.

    A noisy page line can hold several statements. For a why-question the
    cause is the clause after because/as/since (or the first one); otherwise
    the clause sharing the most question words wins, and the shortest on a
    tie. Short lines are left alone.
    """
    if len((text or "").split()) <= 10:
        return text
    segs = [s.strip() for s in
            re.split(r"(?<=[.;:])\s+|,\s+(?=[A-Z])", text) if s.strip()]
    if len(segs) <= 1:
        return text
    if re.match(r"^\s*why\b", question or "", re.I):
        for seg in segs:
            if re.match(r"(?:because|as|since|due to|owing to)\b", seg, re.I):
                return _trim_span(seg)
        return _trim_span(segs[0])
    qset = set(q_toks)
    best = max(segs, key=lambda s: (len(set(_content_tokens(s)) & qset),
                                   -len(s)))
    return _trim_span(best)

def _visual_want(question: str) -> str:
    """Answer type that the generic question-type map conflates.

    A brand question is not a parent-company question, and "to whom was this
    sent?" is a person, not an organisation. These are answer-type cues from
    the question, not per-document rules.
    """
    ql = (question or "").lower()
    if re.search(r"\bbrands?\b|\bbrand\s+name\b", ql):
        return "brand"
    if re.search(r"\bto\s+whom\b|\brecipient\b|\baddressed\s+to\b|"
                 r"\bsent\s+to\b", ql):
        return "person"
    return ""

def _word_rows(ocr: OcrResult) -> List[List[Any]]:
    """Group OCR words into visual rows by vertical centre, left to right."""
    words = list(getattr(ocr, "words", []) or [])
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w.bbox[1] + w.bbox[3] * 0.5,
                                           w.bbox[0]))
    rows: List[List[Any]] = []
    current: List[Any] = []
    ys: List[float] = []
    hs: List[float] = []
    for w in ordered:
        h = float(max(1, w.bbox[3]))
        yc = float(w.bbox[1]) + h * 0.5
        if current and abs(yc - sum(ys) / len(ys)) <= 0.6 * max(h, max(hs)):
            current.append(w)
            ys.append(yc)
            hs.append(h)
        else:
            if current:
                rows.append(sorted(current, key=lambda x: x.bbox[0]))
            current, ys, hs = [w], [yc], [h]
    if current:
        rows.append(sorted(current, key=lambda x: x.bbox[0]))
    return rows

def _word_segments(words: Sequence[Any]) -> List[List[Any]]:
    """Split a visual row at column-sized gaps."""
    if not words:
        return []
    segments: List[List[Any]] = [[words[0]]]
    for w in words[1:]:
        prev = segments[-1][-1]
        gap = w.bbox[0] - (prev.bbox[0] + prev.bbox[2])
        if gap > max(18, 1.8 * max(prev.bbox[3], w.bbox[3])):
            segments.append([w])
        else:
            segments[-1].append(w)
    return segments

def _segment_text(seg: Sequence[Any]) -> str:
    return _trim_span(" ".join(w.text for w in seg))

_LABEL_PHRASE_RE = re.compile(
    r"\b(?:total|grand\s+total|subtotal|sum|amount\s+of|cost\s+of|"
    r"proposed\s+budget|budget|item|expense|expenses|overhead|"
    r"exclusive|inclusive|applicable|of\s+proposed|plug|estimate|"
    r"estimated|list\s+major|list\s+miscellaneous|in\s+groups|"
    r"exceeding|breakdown|summary|statement|the\s+following|"
    r"as\s+follows|description|particulars|particular)\b", re.I)


def _looks_like_label_phrase(value: str) -> bool:
    """Whether a candidate value is a label/header, not a value.

    A form line like "TOTAL AMOUNT of proposed budget (Item 5 plug H86 8" is
    the label that *names* the total; the value is a different cell. A value
    that carries several label cue words and few value digits is not an answer.
    This is a page-layout pattern, not a per-document rule, so it generalises.
    """
    v = (value or "").strip()
    if not v:
        return True
    # A leading label cue makes the whole phrase a label even when digits
    # trail it ("Item 5", "proposed budget (Item 5 ...").
    if re.match(r"\s*(?:total|grand\s+total|subtotal|sum|amount|cost|proposed|"
                r"budget|item|expense|expenses|overhead|list|description|"
                r"particulars|estimate)\b", v, re.I):
        return True
    # Many label words in one phrase is a header, not a value; a real value
    # ("$200", "11:14", "Aashirvaad") has at most one or two label cues.
    cues = len(_LABEL_PHRASE_RE.findall(v))
    words = v.split()
    if cues >= 3:
        return True
    if cues >= 2 and len(words) > 4:
        return True
    # A value that is mostly label vocabulary with no clear answer token.
    if cues >= 1 and len(words) >= 6 and not re.search(
            r"\b(?:[A-Z][A-Za-z]+\s+){1,}[A-Z][A-Za-z]+|\$\s?\d|"
            r"\d{1,3}(?:,\d{3})+|\d+\.\d+|\b\d{1,2}[:.]\d{2}\b", v):
        return True
    return False


def _kv_value_fits(value: str, want: str) -> bool:
    v = (value or "").strip()
    if not v or not re.search(r"[A-Za-z0-9]", v):
        return False
    if want in ("brand", "name", "org", "person", "place", "role"):
        if re.fullmatch(r"[\d.,%$€£₹\s-]+", v):
            return False
        if want == "brand" and _ORG_TAIL_RE.search(v):
            return False
        return bool(re.search(r"[A-Za-z]", v))
    if want in ("count", "number"):
        return bool(re.search(r"\d", v))
    if want in ("money", "amount"):
        # A label that names a total is not the amount itself.
        if _looks_like_label_phrase(v):
            return False
        return bool(re.search(r"\d", v))
    if want == "percent":
        return bool(re.search(r"\d", v))
    if want == "year":
        return bool(_YEAR_RE.search(v))
    if want == "date":
        return bool(_DATE_RE.search(v))
    if want == "time":
        return bool(_TIME_RE.search(v))
    return True

def _spatial_kv_answer(
    ocr: OcrResult,
    question: str,
    q_toks: Sequence[str],
) -> Optional[Tuple[str, bool, str, List[Dict[str, Any]]]]:
    """Label -> value from word geometry, not bag-of-tokens matching.

    A value is read to the right of its label in the same visual row, or in
    the next rows under the same x-band. A label that is itself part of a
    short proper-name row ("The Robert A. Welch Foundation") is the whole
    row; a bare heading with no value is not returned.
    """
    rows = _word_rows(ocr)
    if not rows:
        return None
    m = re.search(r"['\"\u2018\u2019\u201c\u201d]([^'\"\u2018\u2019\u201c\u201d]{2,120})"
                  r"['\"\u2018\u2019\u201c\u201d]", question or "")
    quoted = _trim_span(m.group(1)) if m else ""
    quoted_toks = [t for t in _content_tokens(quoted) if len(t) >= 2]
    label_toks = list(quoted_toks) if quoted_toks else list(q_toks)
    if not label_toks:
        return None
    if not quoted and not re.search(
            r"\b(?:name|date|time|cost|price|amount|total|page|no\.?|number|"
            r"address|phone|email|brand|company|foundation|university|"
            r"recipient|sent|to\s+whom|value|credo|title|author|dealer|"
            r"manufacturer|vendor|bank|organi[sz]ation|p\.?o\.?|id)\b",
            question or "", re.I):
        return None
    ql = (question or "").lower()
    aliases = []
    if re.search(r"\bto\s+whom\b|\bsent\b|\brecipient\b|\baddressed\b", ql):
        aliases += ["to", "sent", "recipient", "addressed", "attention", "attn"]
    if re.search(r"\bpage\b", ql):
        aliases += ["page", "pg", "p"]
    if re.search(r"\b(?:cost|price|amount|total|fee|charge)\b", ql):
        aliases += ["cost", "price", "amount", "total", "fee", "charge"]
    if re.search(r"\bdate\b", ql):
        aliases += ["date"]
    if re.search(r"\btime\b", ql):
        aliases += ["time"]
    if re.search(r"\bbrand\b", ql):
        aliases += ["brand", "brands"]
    label_set = set(label_toks) | set(aliases)
    want = _visual_want(question) or _answer_type(question)
    if want == "generic":
        want = _fallback_type(question)
    if want in ("brand", "place") and not quoted:
        return None
    generic_values = frozenset((
        "description", "name", "date", "address", "total", "title", "company",
        "brand", "page", "phone", "email", "signature", "reference", "subject",
        "report", "invoice", "client", "general", "session", "meeting",
        "workshop", "conference", "agenda", "opening", "closing", "remarks",
        "breakfast", "lunch", "break", "registration", "panel", "keynote",
    ))
    candidates: List[Tuple[float, str, int, List[Any]]] = []

    def add(value: str, row_idx: int, base: float, seg: Sequence[Any]) -> None:
        value = _trim_span(value)
        if not value or len(value.split()) > 14:
            return
        low = value.lower()
        if low in {t.lower() for t in label_set}:
            return
        if not _kv_value_fits(value, want):
            return
        if want in ("name", "org", "person", "place", "role"):
            low_value = value.lower().strip(" .,:;")
            if low_value in generic_values:
                return
            if value[0].islower():
                return
            if re.search(r"\b(?:and|or|of|the|with|for|to|in|on|at|by)$",
                         value, re.I):
                return
            if want in ("person", "name") and re.search(
                    r"\b(?:session|workshop|conference|meeting|agenda|"
                    r"breakfast|lunch|break|registration|opening|closing|"
                    r"remarks|panel|keynote|general)\b", value, re.I):
                return
            if want == "person" and _ORG_TAIL_RE.search(value):
                return
        if want == "brand" and re.search(
                r"\b(?:limited|ltd|inc|corp|corporation|company|itc)\b", value, re.I):
            return
        if want in ("brand", "name", "person", "org") and len(value.split()) > 8:
            return
        score = base + (1.0 if _kv_value_fits(value, want) else 0.0)
        score -= 0.04 * len(value.split())
        candidates.append((score, value, row_idx, list(seg)))

    for i, row in enumerate(rows):
        raw_toks = {re.sub(r"[^a-z0-9]+", "", w.text.lower())
                    for w in row if w.text}
        row_toks = set(_content_tokens(" ".join(w.text for w in row))) | raw_toks
        if not (row_toks & label_set):
            continue
        # Index of the last word that carries a label token.
        label_idxs = [j for j, w in enumerate(row)
                      if (re.sub(r"[^a-z0-9]+", "", w.text.lower()) in label_set
                          or (set(_content_tokens(w.text)) & label_set))]
        if not label_idxs:
            continue
        cov = len(row_toks & label_set) / max(1, len(label_set))
        if cov < 0.34 and not (row_toks & set(aliases)):
            continue
        last = max(label_idxs)
        # Same row: words to the right of the label, grouped by column gap.
        tail_words = row[last + 1:]
        tail_segs = _word_segments(tail_words)
        for seg in tail_segs[:2]:
            val = _segment_text(seg)
            if val and not set(_content_tokens(val)) <= label_set:
                add(val, i, 2.0 + cov, seg)
        # The label is part of a short proper-name row (e.g. "... Foundation").
        if not tail_segs and 2 <= len(row) <= 8:
            whole = _trim_span(" ".join(w.text for w in row))
            if not set(_content_tokens(whole)) <= label_set:
                add(whole, i, 1.3 + cov, row)
        # Quoted label with a quoted value in the same row.
        if quoted:
            qm = re.search(r"[\"\u201c]([^\"\u201c]{2,80})[\"\u201d]", " ".join(w.text for w in row))
            if qm and qm.group(1).strip().lower() != quoted.lower():
                add(qm.group(1), i, 2.2 + cov, row)
        # Rows below: the value column under the label.
        if not tail_segs:
            x0 = row[last].bbox[0]
            x1 = x0 + max(1, row[last].bbox[2])
            for j in range(i + 1, min(i + 4, len(rows))):
                below = rows[j]
                if not below:
                    continue
                if set(_content_tokens(" ".join(w.text for w in below))) <= label_set:
                    continue
                for seg in _word_segments(below):
                    sx0 = seg[0].bbox[0]
                    sx1 = seg[-1].bbox[0] + seg[-1].bbox[2]
                    if sx1 < x0 - 8 or sx0 > x1 + 8:
                        continue
                    val = _segment_text(seg)
                    if val:
                        add(val, j, 1.0 + cov - 0.1 * (j - i), seg)
                        break
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0], reverse=True)
    _score, value, row_idx, seg = candidates[0]
    row_text = " ".join(w.text for w in rows[row_idx])
    line_idx = getattr(seg[0], "line_index", row_idx) if seg else row_idx
    return value, False, "kv_spatial", [
        {"source": f"image:ocr:L{line_idx}", "text": row_text}]

def _compress_answer_span(
    span: str,
    answer_type: str,
    q_toks: Sequence[str],
    question: str,
) -> str:
    """Keep the minimal answer-shaped span instead of a whole OCR line."""
    span = _trim_span(span)
    if not span:
        return span
    if answer_type in ("count", "amount", "percent", "year", "date", "time"):
        spans = _typed_spans(span, answer_type, q_toks)
        if spans:
            return min(spans, key=lambda s: (len(s), s != span))
        return span
    if answer_type in ("brand", "name", "org", "person", "place", "role"):
        if len(span.split()) > 8:
            phrases = _typed_spans(span, answer_type, q_toks)
            if phrases:
                span = max(phrases, key=lambda p: (len(set(_content_tokens(p)) & set(q_toks)),
                                                   -len(p)))
            else:
                span = _best_clause(span, q_toks, question)
        return span
    if answer_type == "generic":
        return _best_clause(span, q_toks, question)
    return span

def _answer_from_ocr_units(
    ocr: OcrResult,
    question: str,
    image: Optional[Any] = None,
    page_kind: Optional[str] = None,
    classification: Any = None,
) -> Tuple[str, bool, str, List[Dict[str, Any]]]:
    """Answer from the primary OCR, consulting the alternate pass only on failure.

    Verify-first: the page-layout pass is the evidence, and a second
    segmentation may rescue a page the first pass could not ground at all,
    but it never competes with a grounded primary answer.
    """
    result = _answer_primary(ocr, question, image=image, page_kind=page_kind,
                             classification=classification)
    if not ocr.alt_lines:
        return result
    # A full-line dump is not a grounded answer either: the page was read but
    # no span of the asked kind was found, which is exactly when a second
    # segmentation may hold the missing words.
    if not result[1] and result[2] not in ("ocr_idf_unit",):
        return result
    combined = OcrResult(
        available=ocr.available, backend=ocr.backend, lang=ocr.lang,
        full_text="\n".join(ln.text for ln in ocr.lines) + "\n"
                  + "\n".join(ln.text for ln in ocr.alt_lines),
        lines=list(ocr.lines) + list(ocr.alt_lines),
        words=list(ocr.words) + list(ocr.alt_words),
        word_count=ocr.word_count + sum(ln.word_count for ln in ocr.alt_lines),
        mean_confidence=ocr.mean_confidence)
    alt = _answer_primary(combined, question, image=image, page_kind=page_kind,
                          classification=classification)
    if not alt[1]:
        return alt[0], False, "alt_" + alt[2], alt[3]
    return result


def _try_grid(ocr: OcrResult, question: str) -> Optional[Tuple[str, bool, str, List[Dict[str, Any]]]]:
    """The grid's answer when the page has a table-like structure."""
    if os.environ.get("REBAR_VISION_GRID", "1") in ("0", "false", "off"):
        return None
    try:
        from organ.visual_grid import build_grid, query_grid

        grid = build_grid(ocr)
        if grid is None:
            return None
        hit = query_grid(grid, question)
        if hit is None:
            return None
        answer, reason, citations = hit
        return answer, False, reason, citations
    except Exception:
        return None


def _fallback_type(question: str) -> str:
    """The kind of value to look for when no question word occurs in the OCR."""
    ql = (question or "").lower()
    visual = _visual_want(question)
    if visual:
        return visual
    if re.search(r"\bpage\s*(?:no|number|num)?\b", ql):
        return "page"
    if _PHONE_RE.search(question):
        return "phone"
    if _EMAIL_RE.search(question):
        return "email"
    try:
        from organ.consumer import episodic_scoring as ES

        want = ES._want(question)
        if want in ("phone", "email", "money", "date", "count", "person",
                    "place", "color", "org", "name", "role", "duration"):
            return want
    except Exception:
        pass
    return _answer_type(question)


def _org_span(text: str, end: int) -> str:
    """Expand a company-suffix match left over its capitalised name."""
    toks = list(re.finditer(r"[A-Za-z0-9&'’.\-]+", text))
    idx = next((i for i, m in enumerate(toks) if m.end() >= end), None)
    if idx is None:
        return ""
    lo = idx
    while lo > 0 and (toks[lo - 1].group(0)[:1].isupper()
                     or toks[lo - 1].group(0).lower() in _ANSWER_UNIT_WORDS):
        lo -= 1
    while lo < idx and toks[lo].group(0).lower() in _ANSWER_UNIT_WORDS:
        lo += 1
    return _trim_span(text[toks[lo].start():toks[idx].end()])


def _lev(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _fuzzy_org_tail(text: str) -> str:
    """An organisation suffix as OCR actually spells it ("FOQUNDATION")."""
    for m in reversed(list(re.finditer(r"[A-Za-z0-9&'’.\-]+", text))):
        word = m.group(0).strip(".").lower()
        if len(word) < 5:
            continue
        if any(abs(len(word) - len(sfx)) <= 2 and _lev(word, sfx) <= 2
               for sfx in _ORG_SUFFIX_WORDS):
            span = _org_span(text, m.end())
            if span and len(span.split()) <= 8:
                return span
    return ""


def _label_value_answer(rows: Sequence[OcrLine], q_toks: Sequence[str],
                        question: str) -> Optional[Tuple[str, int]]:
    """The first value under a row that names a field, e.g. "Dealer" -> "A. C. Monk"."""
    want = _fallback_type(question)
    if want not in ("name", "org", "person", "role", "brand"):
        return None
    qset = set(q_toks)
    for i, row in enumerate(rows[:-1]):
        if not (qset & set(_content_tokens(row.text))):
            continue
        if len(row.text.split()) < 2:
            continue
        for j in range(i + 1, min(i + 3, len(rows))):
            m = re.match(r"\s*([A-Z][A-Za-z.&'’\-]+"
                         r"(?:\s+[A-Z][A-Za-z.&'’\-]*){0,5})", rows[j].text)
            if m and len(m.group(1).split()) >= 2:
                return _trim_span(m.group(1)), j
    return None


def _quoted_label_value_answer(rows: Sequence[OcrLine], question: str):
    """The value beside a field label quoted in the question.

    Key-information-extraction questions name the label verbatim ("what is
    the value for 'NAME OF ACCOUNT'?"); the value is the remainder of that
    row or the row immediately under it.  Matching is token-based so a
    punctuation difference or a missed trailing word does not lose the row.
    """
    m = re.search(r"['\"\u2018\u2019\u201c\u201d]([^'\"\u2018\u2019\u201c\u201d]{2,120})"
                  r"['\"\u2018\u2019\u201c\u201d]", question or "")
    if not m:
        return None
    label = _trim_span(m.group(1)).rstrip(":").strip()
    label_toks = [t for t in _content_tokens(label) if len(t) >= 2]
    if not label_toks:
        return None
    best = None
    best_score = 0
    for i, row in enumerate(rows):
        rtoks = set(_content_tokens(row.text))
        hits = sum(1 for t in label_toks if t in rtoks)
        if not hits:
            continue
        # Prefer the row covering the most label words, then the tightest row.
        score = hits * 10 - abs(len(rtoks) - len(label_toks))
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    row_text = rows[best].text
    # Remove the label phrase from the row, case-insensitively, and keep the
    # remainder as the value.  If the row is only the label, read the row
    # below it.
    rest = re.sub(re.escape(label), " ", row_text, flags=re.I)
    rest = _trim_span(re.sub(r"^[\s:;,.\-]+|[\s:;,.\-]+$", "", rest))
    if (len(rest) >= 2 and re.search(r"[A-Za-z0-9]", rest)
            and rest.lower() != label.lower()
            and not set(_content_tokens(rest)) <= set(label_toks)):
        return rest, best
    for j in range(best + 1, min(best + 3, len(rows))):
        nxt = _trim_span(rows[j].text)
        if len(nxt) >= 2 and re.search(r"[A-Za-z0-9]", nxt):
            return nxt, j
    return None


def _place_spans(text: str) -> List[str]:
    out: List[str] = []
    for m in re.finditer(r"\b(?:in|at|located in|based in|from|of)\s+", text, re.I):
        phrase = _cap_phrase(text, m.end())
        if phrase:
            out.append(_trim_span(phrase))
    m = re.search(r"\b\d{1,5}\s+[A-Z][\w.]*(?:\s+[A-Z][\w.]*)*,?.*$", text)
    if m:
        out.append(_trim_span(m.group(0)))
    m = re.search(r"\b([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)*),\s*"
                  r"([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)*)", text)
    if m:
        # The tail after the comma is the place; the head is often the
        # organisation it belongs to ("CIGFIL LIMITED, CHENNAI").
        out.append(_trim_span(m.group(2)))
        out.append(_trim_span(m.group(0)))
    if _ADDRESS_RE.search(text):
        out.append(_trim_span(text))
    return [s for s in out if s]


def _merge_time_range(first: str, second: str) -> str:
    """'11:14' + '11:39 a.m.' -> '11:14 to 11:39 a.m.' (meridian shared)."""
    mer = re.search(r"[ap]\.?m\.?$", second, re.I)
    if mer and not re.search(r"[ap]\.?m\.?$", first, re.I):
        first = first + mer.group(0)
    return f"{first} to {second}"


def _time_for_event(rows: Sequence[OcrLine], q_toks: Sequence[str],
                    question: str) -> Optional[Tuple[str, bool, str, List[Dict[str, Any]]]]:
    """The time stated beside the event the question names."""
    qset = set(q_toks)
    event_rows = [i for i, ln in enumerate(rows)
                  if qset & set(_content_tokens(ln.text))]
    if not event_rows:
        return None
    # The row that repeats the most question words is the event itself; a row
    # that merely shares one common word is not. Then its neighbour time is
    # read too when the pair is a range split across cells.
    event_rows.sort(key=lambda i: (-len(qset & set(_content_tokens(rows[i].text))), i))
    anchor_event = event_rows[0]
    times: List[Tuple[int, str]] = []
    for i, ln in enumerate(rows):
        for m in _TIME_RE.finditer(ln.text):
            times.append((i, m.group(0)))
    if not times:
        return None
    dist = lambda i: abs(i - anchor_event)  # noqa: E731
    anchor = min(times, key=lambda t: (dist(t[0]), t[0]))
    window = [(i, t) for i, t in times if abs(i - anchor_event) <= 2]
    if not window:
        # No time on or next to the event's own row: the page does not state
        # one where we can see it, and a distant time is a different event.
        return None
    window.sort(key=lambda t: (t[0], t[1]))
    span = anchor[1]
    if len(window) >= 2:
        others = [t for _i, t in window if t != anchor[1]]
        if others:
            second = others[0]
            first = anchor[1]
            if second < first:
                first, second = second, first
            span = _merge_time_range(first, second)
    if re.search(r"\b(?:close|closing|end|ends|until)\b", question, re.I) and len(window) >= 2:
        span = window[-1][1]
    if re.search(r"\b(?:open|opening|start|starts|from)\b", question, re.I):
        span = window[0][1]
    rows_used = sorted({i for i, _t in window})
    cites = [{"source": f"image:ocr:L{rows[i].line_index}", "text": rows[i].text}
             for i in rows_used[:4]]
    return span, False, "ocr_schedule_time", cites


def _event_at_time(rows: Sequence[OcrLine],
                   asked: str) -> Optional[Tuple[str, bool, str, List[Dict[str, Any]]]]:
    """The event named beside a stated time: 'What session is at 2.00 to 5.00?'"""
    asked_times = _TIME_RE.findall(asked)
    if not asked_times:
        return None
    asked_digits = [tuple(re.findall(r"\d+", t)) for t in asked_times]

    def matches(i: int) -> int:
        row_digits = [tuple(re.findall(r"\d+", t)) for t in _TIME_RE.findall(rows[i].text)]
        return sum(1 for d in asked_digits if d in row_digits)

    hit_rows = [i for i in range(len(rows)) if matches(i) == len(asked_digits)]
    if not hit_rows:
        hit_rows = [i for i in range(len(rows)) if matches(i)]
    if not hit_rows:
        return None
    hit_rows.sort(key=lambda i: (-matches(i), i))
    for i in hit_rows:
        rest = _TIME_RE.sub(" ", rows[i].text)
        rest = re.sub(r"\b(?:to|from|at|until|-|–)\b", " ", rest)
        rest = _trim_span(re.sub(r"\s+", " ", rest))
        rest = re.sub(r"^[.,;:)\]]+\s*", "", rest)
        if len(_content_tokens(rest)) >= 2:
            return rest, False, "ocr_schedule_event", [
                {"source": f"image:ocr:L{rows[i].line_index}", "text": rows[i].text}]
    # The session name may sit on the row after the time.
    for i in hit_rows:
        for j in (i + 1, i - 1):
            if 0 <= j < len(rows) and not _TIME_RE.fullmatch(rows[j].text.strip()) \
                    and len(_content_tokens(rows[j].text)) >= 2:
                return (_trim_span(rows[j].text), False, "ocr_schedule_event",
                        [{"source": f"image:ocr:L{rows[j].line_index}",
                          "text": rows[j].text}])
    return None


def _address_answer(rows: Sequence[OcrLine]) -> Optional[Tuple[str, bool, str, List[Dict[str, Any]]]]:
    """A postal address line: street number + street word, or a ZIP."""
    best = None
    for i, ln in enumerate(rows):
        txt = ln.text
        has_street = bool(_ADDRESS_RE.search(txt))
        has_zip = bool(_ZIP_RE.search(txt))
        if not (has_street or (has_zip and re.search(r"\d", txt))):
            continue
        score = (2 if has_street else 0) + (1 if has_zip else 0) + ln.confidence / 100.0
        if best is None or score > best[0]:
            best = (score, txt, i)
    if best is None:
        return None
    _s, txt, i = best
    return _trim_span(txt), False, "ocr_address", [
        {"source": f"image:ocr:L{rows[i].line_index}", "text": rows[i].text}]


def _special_reader(
    rows: Sequence[OcrLine],
    question: str,
    q_toks: Sequence[str],
) -> Optional[Tuple[str, bool, str, List[Dict[str, Any]]]]:
    """Title, header-year and enumerated-list questions.

    These ask for page furniture rather than a typed value: the title is the
    tallest line at the top, the header year is the first year near it, and a
    "name the four brands" answer is the line that lists four brand-like
    phrases. Each is read from layout, not from a table.
    """
    q = question or ""
    if re.search(r"\btitle\b", q, re.I):
        head = [ln for ln in rows[:10] if len(ln.text.split()) >= 2]
        if head:
            best = max(head, key=lambda ln: (ln.bbox[3], -ln.bbox[1]))
            return (_trim_span(best.text), False, "ocr_title", [
                {"source": f"image:ocr:L{best.line_index}", "text": best.text}])
    if re.search(r"\byear\b", q, re.I) and re.search(
            r"\b(?:top|beginning|start|header|first)\b", q, re.I):
        for ln in rows[:12]:
            m = _YEAR_RE.search(ln.text)
            if m:
                return (m.group(0), False, "ocr_header_year", [
                    {"source": f"image:ocr:L{ln.line_index}", "text": ln.text}])
    n_word = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8}
    n_m = re.search(r"\b(\d+|two|three|four|five|six|seven|eight)\b", q, re.I)
    n_asked = None
    if n_m:
        tok = n_m.group(1).lower()
        n_asked = int(tok) if tok.isdigit() else n_word.get(tok)
    plural = bool(re.search(r"\b(?:brands|products|items|companies|countries|"
                            r"names|ways|types|categories)\b", q, re.I))
    if re.search(r"\b(?:name|list|what are|which are)\b", q, re.I) and (
            plural or (n_asked or 0) >= 2):
        qset = set(q_toks)
        best = None
        for i, ln in enumerate(rows):
            txt = ln.text
            if "," not in txt and " and " not in txt:
                continue
            parts = re.split(r",\s*|\s+and\s+", txt)
            caps = [p.strip() for p in parts
                    if re.match(r"[A-Z]", p.strip())
                    and 1 <= len(p.strip().split()) <= 5]
            if len(caps) < 2:
                continue
            context = " ".join(r.text for r in rows[max(0, i - 8):i + 9])
            overlap = len(qset & set(_content_tokens(context)))
            count_pen = 0.0
            if n_asked:
                count_pen = 0.6 * abs(len(caps) - n_asked)
            score = overlap + 0.3 * len(caps) - count_pen - 0.01 * len(txt)
            if best is None or score > best[0]:
                best = (score, txt, i, caps)
        if best is not None and best[0] >= 1.0:
            _score, txt, i, caps = best
            return (_trim_span(txt), False, "ocr_list", [
                {"source": f"image:ocr:L{rows[i].line_index}", "text": txt}])
    return None


def _explicit_place(rows: Sequence[OcrLine]) -> Optional[Tuple[str, bool, str, List[Dict[str, Any]]]]:
    """A place stated after in/at/located in: '... Centre in Bengaluru.'"""
    for i, ln in enumerate(rows):
        for m in re.finditer(r"\b(?:located\s+in|based\s+in|in|at)\s+", ln.text, re.I):
            # Read only to the end of this sentence: "Bengaluru. This" is a
            # place followed by the next sentence, not a two-word place.
            tail = re.split(r"(?<=[.!?])\s+", ln.text[m.end():])[0]
            phrase = _cap_phrase(tail, 0)
            if not phrase or len(phrase) < 3:
                continue
            if not re.search(r"[A-Za-z]{2}", phrase) or re.match(r"^[\d.,/\-]+$", phrase):
                continue
            if _ORG_TAIL_RE.search(phrase):
                continue
            return (_trim_span(phrase), False, "ocr_explicit_place",
                    [{"source": f"image:ocr:L{ln.line_index}", "text": ln.text}])
    return None


def _typed_answer(rows: Sequence[OcrLine], question: str,
                  q_toks: Sequence[str]) -> Optional[Tuple[str, bool, str, List[Dict[str, Any]]]]:
    """A value of the asked type when the question's own words are absent.

    "What is the name of the company?" is answerable from a page that says
    "ITC Limited" even though the word *company* never occurs: the question
    names a type, and the page states a value of that type. This reader only
    fires for an explicit type with at least one matching value, so a phone
    question on a page without a phone number still abstains.
    """
    want = _fallback_type(question)
    qset = set(q_toks)
    cands: List[Tuple[float, str, int, str]] = []

    def add(span: str, idx: int, base: float, why: str) -> None:
        span = _trim_span(span)
        if not span or len(span) > 120:
            return
        line = rows[idx]
        overlap = len(qset & set(_content_tokens(line.text)))
        score = base + 0.02 * overlap + line.confidence / 1000.0 + 0.005 * max(0, 6 - idx)
        cands.append((score, span, idx, why))

    for i, ln in enumerate(rows):
        txt = ln.text
        if want == "phone":
            for m in _PHONE_RE.finditer(txt):
                add(m.group(0), i, 1.0, "typed_phone")
        elif want == "email":
            for m in _EMAIL_RE.finditer(txt):
                add(m.group(0), i, 1.0, "typed_email")
        elif want == "page":
            m = re.search(r"\bpage\s*(?:no\.?|number|num\.?)?\s*[:#-]?\s*(\d{1,4})\b", txt, re.I)
            if m:
                add(m.group(1), i, 1.2, "typed_page")
            elif re.fullmatch(r"\s*\d{1,4}\s*", txt):
                add(txt.strip(), i, 0.4, "typed_page_number")
            elif i >= len(rows) - 2:
                # A footer often reads as a garbled line with the folio at
                # its edge; the last short number is the page number.
                nums = [m.group(0) for m in re.finditer(r"\b\d{1,4}\b", txt)
                        if not 1900 <= int(m.group(0)) <= 2099]
                if nums:
                    add(nums[-1], i, 0.5, "typed_page_footer")
        elif want == "brand":
            qset_low = {t.lower() for t in q_toks}
            for m in re.finditer(r"[A-Z][A-Za-z0-9&'’.\-]*", txt):
                phrase = _cap_phrase(txt, m.start())
                if not phrase or len(phrase.split()) > 5:
                    continue
                if re.search(r"\b(?:limited|ltd|inc|corp|corporation|company|itc)\b",
                             phrase, re.I):
                    continue
                if phrase.lower() in qset_low:
                    continue
                base = 1.0
                if re.search(r"\b(?:brand|brands|product|products|category|range)\b",
                             txt, re.I):
                    base += 0.3
                if any(tok in phrase.lower() for tok in qset_low):
                    base -= 0.2
                # A sentence-initial capitalised word is usually ordinary
                # prose ("Associated with ..."), while a product name is
                # often followed by punctuation ("Bingo!").
                if m.start() == 0 and re.match(r"\s+[a-z]", txt[m.end():]):
                    base -= 0.5
                if re.match(r"[!\"”]", txt[m.end():]):
                    base += 0.4
                add(phrase, i, base, "typed_brand")
        elif want == "org":
            for m in _ORG_TAIL_RE.finditer(txt):
                add(_org_span(txt, m.end()), i, 1.0, "typed_org")
            fuzzy = _fuzzy_org_tail(txt)
            if fuzzy:
                add(fuzzy, i, 0.95, "typed_org_fuzzy")
        elif want in ("person", "name", "role"):
            try:
                from organ.consumer import episodic_scoring as ES

                terms = {t: t for t in q_toks}
                for ent in ES._entities(txt):
                    add(ent, i, 0.8, "typed_entity")
                named = ES._named_answer(txt, terms)
                if named:
                    add(named, i, 0.9, "typed_named")
            except Exception:
                pass
            if want != "person" and re.search(
                    r"\b(?:foundation|company|university|college|institute|"
                    r"bank|organization|organisation|corp|corporation|limited|"
                    r"ltd|agency|committee|council)\b", question, re.I):
                fuzzy = _fuzzy_org_tail(txt)
                if fuzzy:
                    add(fuzzy, i, 1.0, "typed_org_fuzzy")
        elif want == "place":
            for span in _place_spans(txt):
                add(span, i, 0.9, "typed_place")
        elif want == "color":
            m = re.search(r"\b(?:red|blue|green|yellow|orange|purple|pink|brown|"
                          r"black|white|gray|grey|teal|navy|gold|silver)\b", txt, re.I)
            if m:
                add(m.group(0), i, 0.9, "typed_color")
        elif want in ("money", "amount"):
            for m in _AMOUNT_LINE_RE.finditer(txt):
                add(m.group(0), i, 0.9, "typed_amount")
        elif want == "percent":
            for m in _PERCENT_RE.finditer(txt):
                add(m.group(0), i, 1.0, "typed_percent")
        elif want == "year":
            for m in _YEAR_RE.finditer(txt):
                add(m.group(0), i, 0.8, "typed_year")
        elif want == "date":
            for m in _DATE_RE.finditer(txt):
                add(m.group(0), i, 0.9, "typed_date")
        elif want == "time":
            for m in _TIME_RE.finditer(txt):
                add(m.group(0), i, 0.9, "typed_time")
        elif want == "count":
            for m in re.finditer(r"\b\d{1,5}\b", txt):
                if 1900 <= int(m.group(0)) <= 2099:
                    continue
                add(m.group(0), i, 0.6, "typed_count")
            for m in _CARDINAL_WORD_RE.finditer(txt):
                nxt = txt[m.end():m.end() + 24]
                if re.match(r"\s+[a-z]+", nxt):
                    add(m.group(0).lower(), i, 0.55, "typed_count")
        else:
            # No explicit type: only a value next to a question word can be
            # grounded, and that is the ranked path's job.
            continue

    if want in ("name", "org", "person", "role", "brand"):
        labelled = _label_value_answer(rows, q_toks, question)
        if labelled is not None:
            span, idx = labelled
            cands.append((2.0, span, idx, "ocr_label_value"))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0], reverse=True)
    _score, span, idx, why = cands[0]
    return span, False, why, [{"source": f"image:ocr:L{rows[idx].line_index}",
                              "text": rows[idx].text}]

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
