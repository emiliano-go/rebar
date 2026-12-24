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
_RATIO_RE = re.compile(
    r"\bratio\b|\bper\b|\bdivided by\b|\b(?:many|much)\s+times\b"
    r"|\btimes\s+(?:greater|bigger|larger|higher|more\b)", re.I)
_INCREASE_RE = re.compile(r"\b(?:increased?|decreased?|change)\b", re.I)
_COMPARE_RE = re.compile(
    r"\b(?:more|greater|higher|larger|less|lower|smaller)\s+th[ae]n\b", re.I)
_COUNT_RE = re.compile(r"\b(?:how\s+many|number\s+of)\b", re.I)

# British/American spelling pairs that otherwise make a question name a series
# the OCR text names under the other spelling ("unfavourable" vs "Unfavorable").
_SPELLING = {
    "favour": "favor", "favours": "favors", "favoured": "favored",
    "favourable": "favorable", "unfavourable": "unfavorable",
    "colour": "color", "colours": "colors", "coloured": "colored",
    "centre": "center", "centres": "centers", "metre": "meter",
    "litre": "liter", "programme": "program", "analyse": "analyze",
    "analysed": "analyzed", "defence": "defense", "licence": "license",
    "organisation": "organization", "organisations": "organizations",
    "labour": "labor", "neighbour": "neighbor", "behaviour": "behavior",
    "catalogue": "catalog", "grey": "gray",
}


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
    # A chart's leading-zero decimal is often OCR'd without the point:
    # "0.03" -> "003", "0.96" -> "096". These tokens are not integer 3/96.
    if re.fullmatch(r"0\d+", cleaned) and "." not in raw and "," not in raw:
        cleaned = "0." + cleaned[1:]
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


def extract_points(ocr: OcrResult) -> List[ChartPoint]:
    """Pair each number on the page with its nearest label."""
    words = list(ocr.words)
    if not words:
        words = [OcrWord(text=ln.text, confidence=ln.confidence, bbox=ln.bbox,
                         line_index=ln.line_index) for ln in ocr.lines if ln.text.strip()]
    rows = _group_rows(words)
    page_h = max((w.bbox[1] + w.bbox[3] for w in words), default=1.0) or 1.0
    med_h = _median([max(1, w.bbox[3]) for w in words]) or 18.0
    merge_gap = max(18.0, 1.2 * med_h)
    chrome = {"source", "sources", "note", "notes", "pew", "research", "center",
              "centre", "survey", "ourworldindata", "ccby", "ccay", "ccey",
              "copyright", "data", "www", "http"}
    points: List[ChartPoint] = []
    for ri, row in enumerate(rows):
        nums = [(w, _parse_num(w.text)) for w in row]
        nums = [(w, v) for w, v in nums if v is not None]
        # Alphanumeric non-numbers are row labels: a category can be
        # "20-24 years old", where "20-24" is not a parseable value.
        texts = [w for w in row
                 if _parse_num(w.text) is None
                 and re.search(r"[A-Za-z0-9]", w.text)]
        if not nums:
            continue
        for w, val in nums:
            best: Optional[Tuple[float, str]] = None
            same_row: Optional[Tuple[float, str]] = None
            # Merge the contiguous phrase on the same row instead of taking
            # the single nearest token: "20-24 years old 2%" must label the
            # point with the whole category, not just "old".
            left = [t for t in texts if t.bbox[0] + t.bbox[2] <= w.bbox[0] + 1]
            right = [t for t in texts if t.bbox[0] >= w.bbox[0] + w.bbox[2] - 1]

            def _gl(t: OcrWord) -> float:
                return max(0.0, w.bbox[0] - (t.bbox[0] + t.bbox[2]))

            def _gr(t: OcrWord) -> float:
                return max(0.0, t.bbox[0] - (w.bbox[0] + w.bbox[2]))

            if left and (not right or _gl(left[-1]) <= _gr(right[0])):
                chain = [left[-1]]
                for t in reversed(left[:-1]):
                    if chain[0].bbox[0] - (t.bbox[0] + t.bbox[2]) <= merge_gap:
                        chain.insert(0, t)
                    else:
                        break
                phrase = " ".join(t.text for t in chain)
                same_row = (_gl(left[-1]), phrase)
            elif right:
                chain = [right[0]]
                for t in right[1:]:
                    if t.bbox[0] - (chain[-1].bbox[0] + chain[-1].bbox[2]) <= merge_gap:
                        chain.append(t)
                    else:
                        break
                phrase = " ".join(t.text for t in chain)
                same_row = (_gr(right[0]), phrase)
            best = same_row
            # Same column in a nearby row: x ranges overlap, label is text.
            # A label on the number's own row always wins: a source/caption
            # far below in the same column ("cceY", "Source") must not beat
            # the printed "Incidence" beside the value.
            for rj in range(max(0, ri - 3), min(len(rows), ri + 4)):
                if best is not None:
                    break
                if rj == ri:
                    continue
                for t in rows[rj]:
                    if _parse_num(t.text) is not None or not re.search(r"[A-Za-z]", t.text):
                        continue
                    if t.text.strip().lower().strip(".,:;") in chrome:
                        continue
                    ov = _x_overlap(w, t)
                    if ov <= 0.4 * max(1, w.bbox[2]):
                        continue
                    # Vertical pixel distance, not row count: a crowded page
                    # can put a legend three rows away but 400 px down while
                    # the true label sits one row and 40 px above.
                    dist = abs((w.bbox[1] + w.bbox[3] / 2.0)
                               - (t.bbox[1] + t.bbox[3] / 2.0))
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
                     if (_parse_num(t.text) is None
                         or re.fullmatch(r"(?:19|20)\d{2}\.?", t.text.strip()))
                     and re.search(r"[A-Za-z0-9]", t.text)
                     and t.text.strip().lower().strip(".,:;") not in chrome
                     ]
            if below:
                below.sort()
                if below[0][1] not in labels:
                    labels.append(below[0][1])
            anchor = below[0][0] if below else 1e9
            if not labels:
                # A series name is often printed at the right end of a line,
                # not beside every point. When no row/column label matched
                # (a number-only row), use the nearest right-side name-like
                # word at a similar height; this is how "Favorable" and
                # "Unfavorable" end labels attach to their lines.
                cands = []
                wcy = w.bbox[1] + w.bbox[3] / 2.0
                for row2 in rows:
                    for t in row2:
                        txt = t.text.strip()
                        if (_parse_num(txt) is not None
                                or not re.search(r"[A-Za-z]{3}", txt)
                                or not txt[:1].isupper()
                                or txt.lower().strip(".,:;") in chrome):
                            continue
                        if t.bbox[0] < w.bbox[0] + w.bbox[2]:
                            continue
                        dy = abs((t.bbox[1] + t.bbox[3] / 2.0) - wcy)
                        if dy <= 0.16 * page_h:
                            cands.append((dy, txt))
                if cands:
                    cands.sort()
                    labels.append(cands[0][1])
                    best = (500.0 + cands[0][0], cands[0][1])
            # A number-only row whose only "label" is an axis category below
            # is a tick, not a data point: a real data row has a series/row
            # anchor (same-row text, a column label, or an end label).
            if not texts and best is None:
                continue
            if not labels:
                continue
            points.append(ChartPoint(value=val, raw=w.text.strip(), labels=labels,
                                     row=ri, bbox=w.bbox,
                                     distance=best[0] if best else anchor,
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


def _norm_spelling(text: str) -> str:
    """Map British spellings to the American form before terms are stemmed."""
    return re.sub(r"[A-Za-z]+",
                  lambda m: _SPELLING.get(m.group(0).lower(), m.group(0)),
                  text or "")


def _terms(text: str) -> List[str]:
    text = _norm_spelling(text)
    try:
        from organ.consumer import episodic_scoring as ES
        return [_SPELLING.get(t, t) for t in ES._qterms(text).keys()]
    except Exception:
        stop = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "is",
                "are", "was", "were", "what", "which", "who", "how", "many",
                "much", "and", "or", "by", "with", "does", "do", "did"}
        return [(_SPELLING.get(t, t)) for t in
                (x.lower() for x in re.findall(r"[A-Za-z0-9.]+", text or ""))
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


def _year_terms(question: str) -> set:
    return {x for x in re.findall(r"\b(?:19|20)\d{2}\b", question or "")}


def _point_has_year(p: ChartPoint, years: set) -> bool:
    if not years:
        return False
    return any(str(lbl).strip(".,").replace(",", "") in years for lbl in p.labels)


def _ocr_grounded(answer: str, ocr: OcrResult) -> bool:
    """Whether an answer is literally carried by the page's OCR text."""
    a = (answer or "").strip().lower()
    if not a:
        return False
    text = (ocr.full_text or "").lower()
    if a in text:
        return True
    try:
        nums = re.findall(r"-?\d+(?:\.\d+)?", a.replace(",", ""))
    except Exception:
        return False
    return bool(nums) and all(n in text.replace(",", "") for n in nums)


def _answer_chart_ocr(ocr: OcrResult, question: str
                      ) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """Pure OCR-text pairing and numeric reasoning over the extracted points."""
    chart_ops = any(rx.search(question or "") for rx in (
        _MAX_RE, _MIN_RE, _SUM_RE, _AVG_RE, _MEDIAN_RE, _DIFF_RE,
        _RATIO_RE, _COMPARE_RE))
    if (_COUNT_RE.search(question or "") and not chart_ops
            and not re.search(
                r"\b(?:bars?|slices?|segments?|lines?|points?|series|marks?|"
                r"categories|groups?)\b", question or "", re.I)):
        # "How many pieces are in the table?" is a table count, not a value
        # of one chart point.
        return None
    if re.search(r"\b(?:heading|title)\b", question, re.I) \
            and re.search(r"\b(?:year|date|when)\b", question, re.I):
        for ln in ocr.lines[:2]:
            m = re.search(r"\b(?:19|20)\d{2}\b", ln.text or "")
            if m:
                return m.group(0), "chart_heading_year", [
                    {"source": f"image:ocr:L{ln.line_index}", "text": ln.text}]
    points = extract_points(ocr)
    if not re.search(r"\b(?:year|date|when)\b", question, re.I):
        points = [p for p in points if not p.is_year]
    if not points:
        return None
    terms = _terms(question)
    q_nums = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", question)}
    years = _year_terms(question)
    relevant = [p for p in points
                if _point_match(p, terms) > 0 or p.value in q_nums]
    if not relevant and any(t in _COLORS for t in terms):
        # The question names a colour series ("blue line") that no OCR label
        # carries: answering from an arbitrary other mark is a guess, not a
        # reading of the asked series.
        return None
    pool = relevant or points
    if not relevant and not (_MAX_RE.search(question) or _MIN_RE.search(question)
                             or _SUM_RE.search(question) or _AVG_RE.search(question)):
        return None

    def pick(vals):
        return sorted(vals, key=lambda p: (_point_match(p, terms),
                                           _point_has_year(p, years),
                                           -p.anchor_dist, -p.distance),
                      reverse=True)

    # "What does the value 2122 represent?" asks for the label at a value, not
    # for the value itself.
    if re.search(r"\b(?:what|which)\b.*\b(?:represent|stands? for|means?)\b",
                 question, re.I) and q_nums:
        target = sorted(q_nums)[0]
        near = min(points, key=lambda p: abs(p.value - target))
        if abs(near.value - target) <= max(1e-9, abs(target) * 0.02):
            lbl = _best_label(near, terms)
            if lbl and not re.fullmatch(r"[\d.,%]+", lbl):
                return lbl, "chart_value_label", [near.to_citation()]

    # "Which country has its value 5.97%?" names a printed value whose OCR
    # may have lost the decimal point ("597%"); compare canonical digits and
    # return the category label at that mark.
    if (re.match(r"^\s*(?:which|who)\b", question, re.I)
            and re.search(r"\bvalue\b", question, re.I)
            and q_nums
            and not (_MAX_RE.search(question) or _MIN_RE.search(question))):
        target = sorted(q_nums)[0]
        tdig = re.sub(r"\D", "", str(target))
        matches = [p for p in points
                   if tdig and re.sub(r"\D", "", p.raw) == tdig
                   and re.search(r"[A-Za-z]", p.label)]
        if len(matches) == 1:
            return _best_label(matches[0], terms), "chart_value_lookup", [
                matches[0].to_citation()]

    if _COMPARE_RE.search(question) and re.match(
            r"^\s*(?:is|are|does|do|was|were)\b", question, re.I):
        named: List[ChartPoint] = []
        for p in pick(points):
            if _point_match(p, terms) > 0 and p.label.lower() not in {
                    x.label.lower() for x in named}:
                named.append(p)
            if len(named) == 2:
                break
        if len(named) == 2:
            qmax = bool(re.search(r"\b(?:more|greater|higher|larger)\b", question, re.I))
            yes = named[0].value > named[1].value if qmax \
                else named[0].value < named[1].value
            return ("yes" if yes else "no"), "chart_compare", [
                p.to_citation() for p in named]

    # "difference between the largest and smallest bar" is max-min over the
    # pool even when no series name is repeated in the question.
    if (_DIFF_RE.search(question) or _SUM_RE.search(question)) \
            and _MAX_RE.search(question) and _MIN_RE.search(question):
        vals = [p.value for p in pool]
        if len(vals) >= 2:
            lo, hi = min(vals), max(vals)
            val = hi - lo if _DIFF_RE.search(question) else hi + lo
            return _fmt(val, pool[0]), "chart_extreme_pair", [
                p.to_citation() for p in pool[:6]]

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
        picked = pool
        m = re.search(r"\b(?:bottom|lowest|top|highest)\s+(\d+|three|two|four|five)\b",
                      question, re.I)
        if m:
            words = {"two": 2, "three": 3, "four": 4, "five": 5}
            n = words.get(m.group(1).lower()) or int(m.group(1))
            asc = bool(re.search(r"bottom|lowest", m.group(0), re.I))
            picked = sorted(pool, key=lambda p: p.value)[:n] if asc \
                else sorted(pool, key=lambda p: p.value, reverse=True)[:n]
        vals = [p.value for p in picked]
        if len(vals) < 2:
            return None
        total = sum(vals)
        val = total / len(vals) if _AVG_RE.search(question) else total
        return _fmt(val, picked[0]), "chart_aggregate", [
            p.to_citation() for p in picked[:6]]
    best = pick(pool)[0]
    if not relevant or not any(
            _point_match(p, terms) > 0 or _point_has_year(p, years)
            for p in relevant):
        return None
    return best.raw, "chart_value", [best.to_citation()]


def _prefer_geometry(question: str, ocr: OcrResult,
                     py_hit: Optional[Tuple[str, str, List[Dict[str, Any]]]],
                     geom_hit: Optional[Tuple[str, str, List[Dict[str, Any]]]],
                     geom_confidence: float = 1.0) -> bool:
    """Decide between a geometry answer and an OCR-text answer.

    Geometry is the only source that can see a colour or a bar length, so it
    wins for colour/count/median questions. For a numeric value the OCR text
    is the stronger evidence: a printed data label is literal, while the
    geometry value is derived from tick calibration. When both exist and the
    OCR answer is grounded in the page text, keep the OCR answer.
    """
    if geom_hit is None:
        return False
    if geom_confidence < 0.5:
        # Uncalibrated geometry (no axis scale) is a weak estimate; only let
        # it speak when it is the sole candidate and the question asks for a
        # colour/count the OCR text cannot carry.
        if py_hit is not None:
            return False
        if not re.search(r"\b(?:colou?r|how\s+many|number\s+of|median)\b",
                         question, re.I):
            return False
    if py_hit is None:
        return True
    if re.search(r"\bcolou?r\b", question, re.I):
        return True
    if re.search(r"\b(?:how\s+many|number\s+of|median)\b", question, re.I):
        if _ocr_grounded(py_hit[0], ocr):
            return False
        return True
    return not _ocr_grounded(py_hit[0], ocr)


def _geometry_count_hit(question: str, geores: Optional[Dict[str, Any]]
                        ) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """Count the dominant marks of a geometry result for bar/pie questions.

    A chart's main series are the marks with real area; anti-alias fragments
    and legend swatches are an order of magnitude smaller, so a 10% of the
    largest-area floor keeps the bars/slices and drops the fragments. This
    is how "How many bars are there?" and "Is the pie divided into 3
    segments?" are read from pixels rather than from OCR tokens.
    """
    if not geores or not isinstance(geores.get("series"), list):
        return None
    q = question or ""
    ql = q.lower()
    if re.search(r"\bhow\s+(?:many|much)\s+times\b.*"
                 r"\b(?:greater|bigger|larger|more|higher|less|smaller)\b", ql):
        # "How many times is X greater than Y?" is a ratio, not a count.
        return None
    series = [s for s in geores["series"] if isinstance(s, dict)]
    if not series:
        return None
    shapes = [(s.get("shape") or "").lower() for s in series]
    if "pie" in ql or "segment" in ql:
        want = "pie"
    elif "bar" in ql:
        want = "bar"
    elif "line" in ql:
        want = "line"
    else:
        ct = str(geores.get("chart_type") or "").lower()
        want = ct if ct in ("bar", "pie", "line") else max(
            set(shapes), key=shapes.count) if shapes else ""
    areas = [float(s.get("area") or 0.0)
             for s, sh in zip(series, shapes) if sh == want]
    if not areas:
        # A bar-question on a chart the geometry read as pie still counts
        # the dominant marks instead of refusing.
        areas = [float(s.get("area") or 0.0) for s in series
                 if (s.get("shape") or "").lower() == "pie"]
        want = "pie"
    if not areas:
        return None
    top = max(areas)
    if top <= 0:
        return None
    n = sum(1 for a in areas if a >= 0.10 * top)
    if n <= 0:
        return None
    cite = [{"source": "image:chart:geometry",
             "text": f"{n} {want} mark(s) above 10% of the largest area"}]
    m = re.search(r"\bdivided\s+into\s+(\d+)\b", ql)
    if m:
        return ("yes" if n == int(m.group(1)) else "no"), "chart_count_geometry", cite
    if re.search(r"\bhow\s+many\b|\bnumber\s+of\b", ql):
        return str(n), "chart_count_geometry", cite
    return None


def answer_chart(ocr: OcrResult, question: str,
                 image: Optional[Any] = None) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """(answer, reason, citations) for a chart question, or None.

    Geometry runs first when an image is available, then is reconciled with
    the OCR-text pairing: a grounded printed label outranks a geometry-derived
    number, while colour/count/median questions (which text cannot see) keep
    the geometry answer. The OCR pairing also runs alone when the geometry
    organ is unavailable, so the Python path stays self-contained.
    """
    py_hit = _answer_chart_ocr(ocr, question)
    geom_hit = None
    geom_conf = 0.0
    if image is not None:
        try:
            from organ.visual_chart_geom import (
                analyze_chart_image, answer_from_geometry_result)

            geores = analyze_chart_image(image, ocr, question)
            geom_hit = _geometry_count_hit(question, geores) \
                or answer_from_geometry_result(geores)
            if geores and isinstance(geores.get("answer"), dict):
                geom_conf = float(geores["answer"].get("confidence") or 0.0)
            if geom_hit and geom_hit[1] == "chart_count_geometry":
                geom_conf = 0.6
        except Exception:
            geom_hit = None
    if _prefer_geometry(question, ocr, py_hit, geom_hit, geom_conf):
        return geom_hit
    return py_hit
