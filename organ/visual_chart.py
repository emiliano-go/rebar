"""Numeric reasoning over chart OCR.

A chart page is OCR'd as loose text: category names, legend entries, axis
ticks and data labels, with no markup saying which number belongs to which
label. This module pairs every number with the nearest text token (same row
first, then the same x-column in a nearby row), which is enough to answer
the questions ChartQA actually asks - the value of a named series, the
maximum/minimum, a difference, a sum - without a vision model.

Pure OCR in, a grounded answer or None out.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import OcrResult, OcrWord

_COLORS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown",
    "black", "white", "gray", "grey", "teal", "navy", "gold", "silver",
    "cyan", "magenta", "maroon", "olive", "lime", "violet", "indigo",
}

_NUM_TOKEN_RE = re.compile(r"^[\(\-+]?(?:\$|€|£|₹)?\s*\d[\d,]*(?:\.\d+)?\s*%?\)?$")

_MAX_RE = re.compile(r"\b(?:highest|maximum|max|largest|greatest|most|peak|top)\b", re.I)
_MIN_RE = re.compile(r"\b(?:lowest|minimum|min|smallest|least|bottom)\b", re.I)
_DIFF_RE = re.compile(r"\b(?:difference|differ|gap|more than|less than|compared)\b", re.I)
_SUM_RE = re.compile(r"\b(?:total|sum|combined|altogether)\b", re.I)
_AVG_RE = re.compile(r"\b(?:average|mean)\b", re.I)
_MEDIAN_RE = re.compile(r"\bmedian\b", re.I)
_RATIO_RE = re.compile(r"\bratio\b|\bper\b|\bdivided by\b", re.I)


@dataclass
class ChartPoint:
    value: float
    raw: str
    labels: List[str]
    row: int
    bbox: Tuple[int, int, int, int]
    distance: float
    is_year: bool = False
    anchor_dist: float = 1e9

    @property
    def label(self) -> str:
        return self.labels[0] if self.labels else ""

    def to_citation(self) -> Dict[str, Any]:
        return {"source": f"image:chart:r{self.row}", "text": f"{self.label} {self.raw}"}


def _parse_num(text: str) -> Optional[float]:
    raw = (text or "").strip()
    if not raw or not _NUM_TOKEN_RE.match(raw):
        return None
    neg = raw.startswith("(") and raw.endswith(")")
    cleaned = raw.replace(",", "").replace("$", "").replace("€", "")
    cleaned = cleaned.replace("£", "").replace("₹", "").replace("%", "")
    cleaned = cleaned.strip().strip("()")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return -val if neg else val


def _median(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    n = len(ys)
    return float(ys[n // 2]) if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2.0


def _group_rows(words: Sequence[OcrWord]) -> List[List[OcrWord]]:
    if not words:
        return []
    tol = max(4.0, 0.6 * _median([max(1, w.bbox[3]) for w in words]))
    ordered = sorted(words, key=lambda w: (w.bbox[1] + w.bbox[3] / 2.0, w.bbox[0]))
    rows: List[List[OcrWord]] = []
    centres: List[float] = []
    for w in ordered:
        yc = w.bbox[1] + w.bbox[3] / 2.0
        for i, cy in enumerate(centres):
            if abs(yc - cy) <= tol:
                rows[i].append(w)
                centres[i] = (centres[i] * (len(rows[i]) - 1) + yc) / len(rows[i])
                break
        else:
            rows.append([w])
            centres.append(yc)
    for row in rows:
        row.sort(key=lambda w: w.bbox[0])
    return rows


def _x_overlap(a: OcrWord, b: OcrWord) -> float:
    lo = max(a.bbox[0], b.bbox[0])
    hi = min(a.bbox[0] + a.bbox[2], b.bbox[0] + b.bbox[2])
    return max(0.0, float(hi - lo))


def _even_steps(values: List[float]) -> bool:
    steps = [b - a for a, b in zip(values, values[1:])]
    return len(values) < 2 or (len(values) > 2 and max(steps) - min(steps) <= 0.01 * max(map(abs, steps)))


def extract_points(ocr: OcrResult) -> List[ChartPoint]:
    """Pair each number on the page with its nearest label."""
    words = list(ocr.words)
    if not words:
        words = [OcrWord(text=ln.text, confidence=ln.confidence, bbox=ln.bbox,
                         line_index=ln.line_index) for ln in ocr.lines if ln.text.strip()]
    rows = _group_rows(words)
    points: List[ChartPoint] = []
    # numbers alone in a row, in even steps, are an axis: names of columns, not data
    axes = {i for i, row in enumerate(rows) if (vals := [_parse_num(w.text) for w in row])
            and None not in vals and _even_steps(vals)}
    for ri, row in enumerate(rows):
        nums = [(w, _parse_num(w.text)) for w in row]
        nums = [(w, v) for w, v in nums if v is not None]
        texts = [w for w in row if _parse_num(w.text) is None and re.search(r"[A-Za-z]", w.text)]
        if not nums:
            continue
        if ri in axes:
            continue
        for w, val in nums:
            best: Optional[Tuple[float, str]] = None
            for t in texts:
                gap = max(0, max(w.bbox[0], t.bbox[0]) -
                          min(w.bbox[0] + w.bbox[2], t.bbox[0] + t.bbox[2]))
                if best is None or gap < best[0]:
                    best = (float(gap), t.text)
            # Same column in a nearby row: x ranges overlap, label is text.
            for rj in range(max(0, ri - 3), min(len(rows), ri + 4)):
                if rj == ri:
                    continue
                for t in rows[rj]:
                    if _parse_num(t.text) is not None or not re.search(r"[A-Za-z]", t.text):
                        continue
                    ov = _x_overlap(w, t)
                    if ov <= 0.4 * max(1, w.bbox[2]):
                        continue
                    # the clear space between them, above or below alike; on a tie, the better lined up
                    gap = max(0, w.bbox[1] - (t.bbox[1] + t.bbox[3]), t.bbox[1] - (w.bbox[1] + w.bbox[3]))
                    aside = abs((w.bbox[0] + w.bbox[2] / 2) - (t.bbox[0] + t.bbox[2] / 2))
                    dist = 10.0 * abs(rj - ri) + gap + 0.01 * aside
                    if best is None or dist < best[0]:
                        best = (dist, t.text)
            labels: List[str] = []
            if best:
                labels.append(best[1])
            # Every text token on the same row is a candidate label: a bar's
            # number sits between its axis side and its category ("71 Economy"),
            # so the nearest token is not always the name.
            for t in texts:
                if t.text in labels:
                    continue
                if abs((t.bbox[0] + t.bbox[2] / 2) - (w.bbox[0] + w.bbox[2] / 2)) <= 160:
                    labels.append(t.text)
            # The x-axis category under the number (a year, a month, a name)
            # is the other half of the coordinate: "64 in 2014" needs both
            # the series label and the year.
            below = [(abs((w.bbox[0] + w.bbox[2] / 2) - (t.bbox[0] + t.bbox[2] / 2)), t.text)
                     for rj in range(ri + 1, min(len(rows), ri + 8))
                     for t in rows[rj]
                     if (_parse_num(t.text) is None or rj in axes)
                     and re.search(r"[A-Za-z0-9]", t.text)
                     ]
            if below:
                below.sort()
                if below[0][1] not in labels:
                    labels.append(below[0][1])
            anchor = below[0][0] if below else 1e9
            if not labels:
                continue
            points.append(ChartPoint(value=val, raw=w.text.strip(), labels=labels,
                                     row=ri, bbox=w.bbox, distance=best[0] if best else anchor,
                                     is_year=bool(re.fullmatch(r"(?:19|20)\d{2}\.?", w.text.strip())),
                                     anchor_dist=anchor))
    # One point per (label, value): a value echoed by axis and data label is
    # still one statement.
    seen = set()
    unique = []
    for p in sorted(points, key=lambda p: p.distance):
        key = (p.label.lower(), round(p.value, 6))
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    return unique


def _terms(text: str) -> List[str]:
    try:
        from organ.consumer import episodic_scoring as ES
        return list(ES._qterms(text).keys())
    except Exception:
        _fell_back()
        stop = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "is",
                "are", "was", "were", "what", "which", "who", "how", "many",
                "much", "and", "or", "by", "with", "does", "do", "did"}
        return [t for t in (x.lower() for x in re.findall(r"[A-Za-z0-9.]+", text or ""))
                if len(t) > 1 and t not in stop]


def _label_match(label: str, terms: Sequence[str]) -> float:
    toks = set(_terms(label))
    if not toks or not terms:
        return 0.0
    return len(toks & set(terms)) / len(toks)


def _point_match(p: ChartPoint, terms: Sequence[str]) -> float:
    return max((_label_match(lbl, terms) for lbl in p.labels), default=0.0)


def _best_label(p: ChartPoint, terms: Sequence[str]) -> str:
    """The most name-like label of a point: the best term match, then the
    longest alphabetic one (a legend name beats an OCR fragment like "Oy")."""
    if not p.labels:
        return ""
    return max(p.labels,
               key=lambda lbl: (_label_match(lbl, terms),
                                len(re.findall(r"[A-Za-z]", lbl)), len(lbl)))


def _fmt(val: float, like: Optional[ChartPoint] = None) -> str:
    if like is not None and "%" in like.raw:
        return f"{val:g}%"
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def answer_chart(ocr: OcrResult, question: str,
                 image: Optional[Any] = None) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """(answer, reason, citations) for a chart question, or None.

    When ``image`` is given and the chart-geometry flag is on, the Rust
    geometry reader gets the first try; text pairing stays the fallback.
    """
    if image is not None:
        try:
            from organ.visual_chart_geom import answer_chart_geometry

            hit = answer_chart_geometry(image, ocr, question)
            if hit:
                return hit
        except Exception:
            _fell_back()
            pass
    points = extract_points(ocr)
    if not re.search(r"\b(?:year|date|when)\b", question, re.I):
        points = [p for p in points if not p.is_year]
    if not points:
        return None
    terms = _terms(question)
    q_nums = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", question)}
    relevant = [p for p in points
                if _point_match(p, terms) > 0 or p.value in q_nums]
    pool = relevant or points
    if not relevant and not (_MAX_RE.search(question) or _MIN_RE.search(question)
                             or _SUM_RE.search(question) or _AVG_RE.search(question)):
        return None

    def pick(vals):
        return sorted(vals, key=lambda p: (_point_match(p, terms), -p.anchor_dist, -p.distance),
                      reverse=True)

    if _DIFF_RE.search(question):
        named = []
        for p in pick(points):
            if _point_match(p, terms) > 0 and p.label.lower() not in {x.label.lower() for x in named}:
                named.append(p)
            if len(named) == 2:
                break
        if len(named) == 2:
            val = abs(named[0].value - named[1].value)
            return _fmt(val, named[0]), "chart_difference", [n.to_citation() for n in named]
        return None
    if _RATIO_RE.search(question):
        named = []
        for p in pick(points):
            if _point_match(p, terms) > 0 and p.label.lower() not in {x.label.lower() for x in named}:
                named.append(p)
            if len(named) == 2:
                break
        if len(named) == 2 and named[1].value:
            return (_fmt(named[0].value / named[1].value, named[0]),
                    "chart_ratio", [p.to_citation() for p in named])
    if _MEDIAN_RE.search(question):
        vals = [p.value for p in pool]
        if len(vals) >= 3:
            vals.sort()
            mid = len(vals) // 2
            med = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
            return _fmt(med, pool[0]), "chart_median", [p.to_citation() for p in pool[:6]]
    if _MAX_RE.search(question) or _MIN_RE.search(question):
        top = max(pool, key=lambda p: p.value) if _MAX_RE.search(question) \
            else min(pool, key=lambda p: p.value)
        if (re.search(r"\b(?:colou?r)\b", question, re.I)
                or re.match(r"^\s*(?:which|who)\b", question, re.I)):
            return _best_label(top, terms), "chart_extreme_label", [top.to_citation()]
        return _fmt(top.value, top), "chart_extreme_value", [top.to_citation()]
    if _SUM_RE.search(question) or _AVG_RE.search(question):
        vals = [p.value for p in pool]
        if len(vals) < 2:
            return None
        total = sum(vals)
        val = total / len(vals) if _AVG_RE.search(question) else total
        return _fmt(val, pool[0]), "chart_aggregate", [p.to_citation() for p in pool[:6]]
    best = pick(pool)[0]
    return best.raw, "chart_value", [best.to_citation()]
