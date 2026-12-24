"""Layout grid reader over OCR words.

A document page is not a bag of lines: a table row is several cells on one
baseline, and the answer to "no. of persons present" is the cell where that
column meets the row the question names. This module rebuilds the page grid
from Tesseract word boxes - numeric column regions first, then header text
aligned above them - and answers a question by matching its terms against
row labels, headers and sections before aggregating a column (max/min/sum/
average) when the question asks for one.

Pure Python over the OCR result: no image, no model, no benchmark-specific
table shapes.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import OcrLine, OcrResult, OcrWord

_AGG_MAX = re.compile(r"\b(?:highest|maximum|max|largest|greatest|most|top|peak)\b", re.I)
_AGG_MIN = re.compile(r"\b(?:lowest|minimum|min|smallest|least|bottom)\b", re.I)
_AGG_SUM = re.compile(r"\b(?:total|sum|combined|altogether|aggregate)\b", re.I)
_AGG_AVG = re.compile(r"\b(?:average|mean|typical)\b", re.I)


def _median(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    n = len(ys)
    return float(ys[n // 2]) if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2.0


def _num(text: str) -> Optional[float]:
    """A numeric cell's value, or None when the cell is prose.

    Currency symbols, thousands separators, a percent sign and accounting
    parentheses are layout around the number. OCR noise around an otherwise
    numeric token ("68\\-") is stripped; a token carrying letters or quotes
    is not a number.
    """
    raw = (text or "").strip()
    if not raw or not re.search(r"\d", raw):
        return None
    if re.search(r"[A-Za-z:'\"]", raw):
        return None
    core = raw.strip("\\|_~^ ")
    if core.endswith("-") and not core.startswith("-"):
        core = core[:-1]
    if not core or not re.search(r"\d", core):
        return None
    neg = core.startswith("(") and core.endswith(")") and "%" not in core
    cleaned = core.replace(",", "").replace("$", "").replace("€", "")
    cleaned = cleaned.replace("£", "").replace("₹", "").replace("%", "")
    cleaned = cleaned.strip().strip("()")
    cleaned = re.sub(r"\s*(?:usd|eur|gbp|inr|million|billion|lakh|lakhs|crore)\b",
                     "", cleaned, flags=re.I)
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return -val if neg else val


def _fmt_num(val: float) -> str:
    if not math.isfinite(val):
        return str(val)
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


@dataclass
class GridRow:
    index: int
    words: List[OcrWord] = field(default_factory=list)
    y0: int = 0
    y1: int = 0

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class GridCell:
    row: int
    col: int
    text: str
    value: Optional[float]
    bbox: Tuple[int, int, int, int]


@dataclass
class HeaderCell:
    row: int
    col: Optional[int]  # None means a section title over the whole table
    text: str


@dataclass
class Grid:
    rows: List[GridRow]
    columns: List[Tuple[int, int]]
    values: List[GridCell]
    headers: List[HeaderCell]
    sections: List[Tuple[int, str]]
    page_width: int
    data_rows: List[int] = field(default_factory=list)
    header_rows: List[int] = field(default_factory=list)
    prose_sections: List[Tuple[int, str]] = field(default_factory=list)

    @property
    def n_cols(self) -> int:
        return len(self.columns)

    def header_path(self, row: int, col: int) -> str:
        """Header text above (row, col), nearest first, within its section.

        A prose section (a paragraph or caption) ends the header search but
        contributes no text of its own: a sentence above a table is a
        boundary, not a column label.
        """
        parts: List[str] = []
        prose_rows = {r for r, _s in self.prose_sections}
        for r in range(row - 1, -1, -1):
            if r in prose_rows:
                # A prose boundary stops traversal without leaking its words.
                break
            section = [s for rr, s in self.sections if rr == r]
            for h in sorted((h for h in self.headers if h.row == r),
                            key=lambda h: h.col if h.col is not None else -1,
                            reverse=True):
                if h.col == col and h.text not in parts:
                    parts.append(h.text)
            if section:
                for s in section:
                    if s not in parts:
                        parts.append(s)
                break
        return " ".join(parts)

    def row_label(self, row: int) -> str:
        """The text on a data row that names it (left of the first value)."""
        gr = self.rows[row]
        if not self.columns:
            return gr.text
        # The row's own first value, not the page's first column: a stray
        # number in another row must not turn the label into a value.
        first_x = min((w.bbox[0] for w in gr.words if _num(w.text) is not None),
                      default=self.columns[0][0])
        left = [w.text for w in gr.words if w.bbox[0] + w.bbox[2] <= first_x + 8]
        # A value that Tesseract read as text ("1l stem") is not part of the
        # row's name: the label ends at the first token carrying a digit.
        for i, tok in enumerate(left):
            if re.search(r"\d", tok):
                left = left[:i]
                break
        if left:
            return " ".join(left).strip()
        # Charts and split rows put the category after the value: keep the
        # words that are not themselves numbers.
        return " ".join(w.text for w in gr.words if _num(w.text) is None).strip()

    def cell(self, row: int, col: int) -> Optional[GridCell]:
        for c in self.values:
            if c.row == row and c.col == col:
                return c
        return None


def _words_from_lines(lines: Sequence[OcrLine]) -> List[OcrWord]:
    return [OcrWord(text=ln.text, confidence=ln.confidence, bbox=ln.bbox,
                    line_index=ln.line_index) for ln in lines if ln.text.strip()]


def _group_word_rows(words: Sequence[OcrWord]) -> List[List[OcrWord]]:
    """Cluster words into visual rows by their vertical centre."""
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


def _numeric_columns(num_words: Sequence[Tuple[int, OcrWord, float]]) -> List[Tuple[int, int]]:
    """Merge numeric word x-intervals into column regions."""
    intervals = sorted((w.bbox[0], w.bbox[0] + w.bbox[2]) for _r, w, _v in num_words)
    merged: List[List[int]] = []
    for x0, x1 in intervals:
        if merged and x0 <= merged[-1][1] + 4:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])
    return [(a, b) for a, b in merged]


_SENTENCE_END = re.compile(r"[.!?;:,]['\"”’)]?\s*$")
_SECTION_WORD = re.compile(
    r"\b(?:table|figure|fig\.?|section|appendix|chart|diagram|source|reference|"
    r"references|note|notes|caption|chapter|exhibit)\b", re.I)


def _looks_like_prose_row(row: "GridRow") -> bool:
    """Whether a non-data row is prose, not a table header.

    A table header is a short label ("Age", "No. of meetings", "Initial Wt.")
    that may run over two lines. A paragraph, caption or page note is a
    sentence: it ends with sentence punctuation, starts lowercase (mid-
    sentence continuation), or carries many words that no column can
    reasonably label. Prose must not become a column header, because the
    header path walks upward and would then attach a whole paragraph to the
    cell beneath it.
    """
    text = row.text.strip()
    if not text:
        return True
    # Count space-separated tokens, not OcrWords: a caption may be one word
    # box holding a whole sentence, and a real header is a few short tokens.
    toks = text.split()
    n_words = len([t for t in toks if re.search(r"[A-Za-z0-9]", t)])
    if n_words == 0:
        return True
    # A caption or source note names itself as prose.
    if _SECTION_WORD.search(text) and n_words >= 3:
        return True
    # Mid-sentence continuation ("within two weeks ...", "... previously
    # described ...") is prose; a header almost always starts title-case.
    if re.match(r"^[a-z0-9]", text):
        return True
    # A long run of words is prose, not a label. Headers are short; even a
    # two-line header rarely exceeds ~14 words.
    if n_words > 14:
        return True
    # Sentence punctuation at the end marks a sentence; header labels do not
    # end with periods or commas ("Age." is not a header). A multi-cell header
    # row like "Subject  Age  Final Wt." ends in an abbreviation period, so the
    # sentence test also needs a mid-sentence lowercase word: prose ("... for
    # the seven children.") has one, a title-case header does not.
    if n_words >= 5 and _SENTENCE_END.search(text):
        mid_lower = any(t != toks[0] and t[0:1].islower() and re.search(r"[A-Za-z]", t)
                        for t in toks)
        if mid_lower:
            return True
    return False


def _best_column(word: OcrWord, columns: Sequence[Tuple[int, int]]) -> Optional[int]:
    """The column a word belongs to: most x-overlap, else nearest centre."""
    best, best_ov = None, 0.0
    for i, (x0, x1) in enumerate(columns):
        ov = max(0, min(word.bbox[0] + word.bbox[2], x1) - max(word.bbox[0], x0))
        if ov > best_ov:
            best, best_ov = i, ov
    if best is not None:
        return best
    cx = word.bbox[0] + word.bbox[2] / 2.0
    dists = [(abs(cx - (x0 + x1) / 2.0), i) for i, (x0, x1) in enumerate(columns)]
    if dists and min(dists)[0] <= 80:
        return min(dists)[1]
    return None


def build_grid(ocr: OcrResult) -> Optional[Grid]:
    """Rebuild the page grid from an OCR result, or None when it is not tabular."""
    words = list(ocr.words) or _words_from_lines(ocr.lines)
    if len(words) < 6:
        return None
    word_rows = _group_word_rows(words)
    if len(word_rows) < 3:
        return None
    rows = []
    for wr in word_rows:
        y0 = min(w.bbox[1] for w in wr)
        y1 = max(w.bbox[1] + w.bbox[3] for w in wr)
        rows.append(GridRow(index=len(rows), words=list(wr), y0=y0, y1=y1))

    num_words: List[Tuple[int, OcrWord, float]] = []
    for r in rows:
        for w in r.words:
            v = _num(w.text)
            if v is not None:
                num_words.append((r.index, w, v))
    if not num_words:
        return None
    columns = _numeric_columns(num_words)
    # A column is a region several values share; a lone number is a page
    # number or a stray, not a table column.
    counts = [0] * len(columns)
    for _r, w, _v in num_words:
        c = _best_column(w, columns)
        if c is not None:
            counts[c] += 1
    keep = [i for i in range(len(columns)) if counts[i] >= 2] or list(range(len(columns)))
    columns = [columns[i] for i in keep]
    if not columns:
        return None
    # Text-only columns to the right of the numeric backbone ("City" in a
    # Name/Age/City table) are recovered from the data rows: words that are
    # not numbers and not the row label, clustered by x like the numbers.
    first_x = columns[0][0]
    data_row_set = {r for r, _w, _v in num_words}
    text_intervals = []
    for r in data_row_set:
        for w in rows[r].words:
            if _num(w.text) is not None:
                continue
            if w.bbox[0] + w.bbox[2] <= first_x + 8:
                continue
            text_intervals.append((w.bbox[0], w.bbox[0] + w.bbox[2]))
    text_intervals.sort()
    merged_text: List[List[int]] = []
    for x0, x1 in text_intervals:
        if merged_text and x0 <= merged_text[-1][1] + 6:
            merged_text[-1][1] = max(merged_text[-1][1], x1)
        else:
            merged_text.append([x0, x1])
    for x0, x1 in merged_text:
        hits = sum(1 for a, b in text_intervals
                   if min(b, x1) - max(a, x0) > 0)
        if hits < 2:
            continue
        if any(min(x1, c1) - max(x0, c0) > 0.5 * (x1 - x0) for c0, c1 in columns):
            continue
        columns.append((x0, x1))
    columns.sort()

    page_width = max((w.bbox[0] + w.bbox[2] for w in words), default=0)
    headers: List[HeaderCell] = []
    sections: List[Tuple[int, str]] = []
    prose_sections: List[Tuple[int, str]] = []
    data_rows = sorted({r for r, _w, _v in num_words})
    for r in rows:
        if r.index in data_rows:
            continue
        assigned: Dict[int, List[str]] = {}
        loose: List[str] = []
        for w in r.words:
            c = _best_column(w, columns)
            if c is None:
                loose.append(w.text)
            else:
                assigned.setdefault(c, []).append(w.text)
        # A prose sentence that happens to overlap a numeric column is not a
        # header for that column: a caption, paragraph or page note ends with
        # sentence punctuation and carries more than a label's worth of words,
        # and it must reset header accumulation instead of leaking its words
        # into the header path of every data row below it.
        is_prose = _looks_like_prose_row(r)
        if is_prose:
            sections.append((r.index, r.text))
            prose_sections.append((r.index, r.text))
            continue
        # A row that spreads over many columns is a section title, not a
        # header for each of them.
        if len(assigned) >= 3 or (loose and len(assigned) >= 1 and
                                 sum(len(t) for t in loose) > 0.5 * page_width):
            sections.append((r.index, r.text))
            continue
        for c, toks in assigned.items():
            headers.append(HeaderCell(row=r.index, col=c, text=" ".join(toks)))
        if loose and not assigned:
            sections.append((r.index, " ".join(loose)))

    values: List[GridCell] = []
    by_cell: Dict[Tuple[int, int], List[Tuple[OcrWord, float]]] = {}
    for r, w, v in num_words:
        c = _best_column(w, columns)
        if c is None:
            continue
        by_cell.setdefault((r, c), []).append((w, v))
    for (r, c), items in sorted(by_cell.items()):
        items.sort(key=lambda x: x[0].bbox[0])
        text = " ".join(w.text for w, _v in items).strip()
        x0 = min(w.bbox[0] for w, _v in items)
        y0 = min(w.bbox[1] for w, _v in items)
        x1 = max(w.bbox[0] + w.bbox[2] for w, _v in items)
        y1 = max(w.bbox[1] + w.bbox[3] for w, _v in items)
        values.append(GridCell(row=r, col=c, text=text, value=items[0][1],
                               bbox=(x0, y0, x1, y1)))
    text_cells: Dict[Tuple[int, int], List[OcrWord]] = {}
    for r in data_row_set:
        for w in rows[r].words:
            if _num(w.text) is not None:
                continue
            if re.search(r"\d", w.text):
                continue  # a value OCR read as text, not a column label
            c = _best_column(w, columns)
            if c is None:
                continue
            if any(w.bbox[0] + w.bbox[2] <= c0 for c0, _c1 in columns[:c]):
                continue
            text_cells.setdefault((r, c), []).append(w)
    for (r, c), ws in sorted(text_cells.items()):
        if any(v.row == r and v.col == c for v in values):
            continue
        ws.sort(key=lambda w: w.bbox[0])
        text = " ".join(w.text for w in ws).strip()
        if not text or not re.search(r"[A-Za-z]{2,}", text):
            continue
        x0 = min(w.bbox[0] for w in ws)
        y0 = min(w.bbox[1] for w in ws)
        x1 = max(w.bbox[0] + w.bbox[2] for w in ws)
        y1 = max(w.bbox[1] + w.bbox[3] for w in ws)
        values.append(GridCell(row=r, col=c, text=text, value=None,
                               bbox=(x0, y0, x1, y1)))
    if len(values) < 2:
        return None
    return Grid(rows=rows, columns=columns, values=values, headers=headers,
                sections=sections, page_width=page_width,
                data_rows=data_rows,
                header_rows=sorted({h.row for h in headers} | {s for s, _ in sections}),
                prose_sections=prose_sections)


@dataclass
class Record:
    row: int
    col: int
    row_label: str
    header: str
    value: str
    numeric: Optional[float]
    bbox: Tuple[int, int, int, int]

    def to_citation(self) -> Dict[str, Any]:
        return {"source": f"image:grid:r{self.row}c{self.col}",
                "text": f"{self.row_label} | {self.header} | {self.value}".strip(" |")}


def grid_records(grid: Grid) -> List[Record]:
    """Every (row label, column header, value) triple the grid states."""
    records: List[Record] = []
    for cell in grid.values:
        records.append(Record(row=cell.row, col=cell.col,
                              row_label=grid.row_label(cell.row),
                              header=grid.header_path(cell.row, cell.col),
                              value=cell.text, numeric=cell.value,
                              bbox=cell.bbox))
    return records


def _terms(text: str) -> List[str]:
    """Content stems of a question, reusing the consumer reader when present."""
    try:
        from organ.consumer import episodic_scoring as ES
        return list(ES._qterms(text).keys())
    except Exception:
        stop = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "is",
                "are", "was", "were", "what", "which", "who", "how", "many",
                "much", "and", "or", "by", "with"}
        toks = [t.lower() for t in re.findall(r"[A-Za-z0-9.]+", text or "")]
        return [t for t in toks if len(t) > 1 and t not in stop]


def _want(question: str) -> str:
    ql = (question or "").lower()
    if re.search(r"\bbrands?\b|\bbrand\s+name\b", ql):
        return "brand"
    if re.search(r"\bto\s+whom\b|\brecipient\b|\baddressed\s+to\b|"
                 r"\bsent\s+to\b", ql):
        return "person"
    try:
        from organ.consumer import episodic_scoring as ES
        want = ES._want(question)
        if want == "what":
            if "%" in ql or re.search(r"\bpercent(?:age)?\b", ql):
                return "percent"
            if re.search(r"\byear\b", ql):
                return "year"
        return want
    except Exception:
        return "what"

_GENERIC_GRID_VALUES = frozenset((
    "description", "name", "date", "address", "total", "title", "company",
    "brand", "page", "phone", "email", "signature", "reference", "subject",
    "report", "invoice", "client", "to", "from", "general", "session",
    "meeting", "workshop", "conference", "agenda", "opening", "closing",
    "remarks", "breakfast", "lunch", "break", "registration", "panel",
    "keynote", "none", "n/a", "na",
))
_MONTH_WORDS = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"january|february|march|april|may|june|july|august|september|"
    r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|"
    r"nov|dec)\b", re.I)
_COUNT_WORDS = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million)\b", re.I)

def _valid_grid_date(value: str) -> bool:
    v = (value or "").strip()
    if not v:
        return False
    if _MONTH_WORDS.search(v):
        return True
    if re.fullmatch(r"(?:19|20)\d{2}\.?", v):
        return True
    return bool(re.search(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
        r"\d{1,2}[-.]\d{1,2}[-.]\d{2,4})\b", v))

def _valid_grid_percent(value: str) -> bool:
    v = (value or "").strip()
    if not re.fullmatch(r"\(?\d+(?:[.,]\d+)?%?\)?", v):
        return False
    return "%" in v or "." in v or "," in v

def _valid_grid_value(value: str, want: str, question: str, fits) -> bool:
    v = (value or "").strip()
    if not v:
        return False
    low = v.lower().strip(" .,:;")
    if want == "percent":
        return _valid_grid_percent(v)
    if want == "date":
        return _valid_grid_date(v)
    if want == "year":
        return bool(re.fullmatch(r"(?:19|20)\d{2}\.?", v))
    if want == "count":
        return bool(re.search(r"\d", v) or _COUNT_WORDS.search(v))
    if want in ("money", "amount"):
        if re.fullmatch(r"\(?\d+[.)]?\)?", v):
            digits = re.sub(r"\D", "", v)
            if digits and int(digits) <= 10:
                return False
        return bool(re.search(r"[$€£₹]|\d", v))
    if want in ("name", "org", "person", "brand", "place", "role",
                "address", "phone", "email", "color"):
        if not fits(v, want):
            return False
        if low in _GENERIC_GRID_VALUES:
            return False
        if v[0].islower():
            return False
        if re.search(r"\b(?:and|or|of|the|with|for|to|in|on|at|by)$", v, re.I):
            return False
        if want in ("person", "name") and re.search(
                r"\b(?:session|workshop|conference|meeting|agenda|breakfast|"
                r"lunch|break|registration|opening|closing|remarks|panel|"
                r"keynote|general)\b", v, re.I):
            return False
        if want == "person" and re.search(
                r"\b(?:limited|ltd|inc|corp|corporation|company|co\.?)\b",
                v, re.I):
            return False
        if len(v.split()) > 8:
            return False
        return True
    if want == "what":
        if low in _GENERIC_GRID_VALUES:
            return False
        if (re.fullmatch(r"\(?\d+(?:[.)])?\)?", v)
                and not re.search(
                    r"\b(?:number|no\.?|#|year|date|percent|%|amount|total|"
                    r"count|how many|how much|priority|rank|page|action|"
                    r"age|old|highest|lowest|maximum|minimum|max|min|average|"
                    r"mean|sum|value|score|height|weight|population|revenue|"
                    r"price|cost|salary)\b",
                    question, re.I)):
            return False
        return True
    return True


def _overlap(terms: Sequence[str], text: str) -> Tuple[float, List[str]]:
    if not terms:
        return 0.0, []
    hay = set(_terms(text))
    hits = [t for t in terms if t in hay]
    return len(hits) / len(terms), hits


def _idf_weights(records: Sequence[Record], terms: Sequence[str]) -> Dict[str, float]:
    n = max(1, len(records))
    df: Dict[str, int] = {}
    for rec in records:
        for t in set(_terms(rec.header + " " + rec.row_label)):
            df[t] = df.get(t, 0) + 1
    return {t: math.log((n + 1) / (df.get(t, 0) + 1)) + 1.0 for t in terms}


def query_grid(grid: Grid, question: str) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """(answer, reason, citations) from the grid, or None when it cannot ground one."""
    records = grid_records(grid)
    if not records:
        return None
    terms = _terms(question)
    if not terms:
        return None
    weights = _idf_weights(records, terms)
    total_w = sum(weights.values()) or 1.0
    want = _want(question)
    try:
        from organ.consumer import episodic_scoring as ES
        fits = ES._fits
    except Exception:
        def fits(value, _want):
            return bool(value)

    scored: List[Tuple[float, float, float, Record]] = []
    text_wants = {"name", "person", "org", "brand", "place", "role", "color",
                  "address", "phone", "email"}
    _DATE_WORDS = re.compile(
        r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"january|february|march|april|may|june|july|august|september|"
        r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|"
        r"nov|dec)\b", re.I)
    for rec in records:
        # A table row is a short label and a short cell; a sentence that
        # happens to share the question's words is prose, not a row.
        if (len(rec.row_label.split()) > 10 or len(rec.value.split()) > 6
                or len(rec.header.split()) > 14):
            continue
        if not _valid_grid_value(rec.value, want, question, fits):
            continue
        h_frac, h_hits = _overlap(terms, rec.header)
        r_frac, r_hits = _overlap(terms, rec.row_label)
        h_w = sum(weights[t] for t in h_hits) / total_w
        r_w = sum(weights[t] for t in r_hits) / total_w
        # The asked type decides which cells are plausible: a name question
        # is not answered by the amount on the same row, and a count question
        # is not answered by a prose cell.
        if rec.numeric is not None:
            type_ok = 0.0 if want in text_wants else 1.0
        else:
            type_ok = 1.0 if fits(rec.value, want) else 0.0
            if want == "place" and _DATE_WORDS.search(rec.value):
                continue  # a date is not a place
        scored.append((1.7 * h_w + 1.0 * r_w + 0.6 * type_ok, h_frac, r_frac, rec))

    agg = (_AGG_MAX.search(question) or _AGG_MIN.search(question) or
           _AGG_SUM.search(question) or _AGG_AVG.search(question))
    sum_across_rows = bool(re.search(
        r"\b(?:all|combined|altogether|aggregate|sum\s+of)\b",
        question, re.I))
    if (agg and _AGG_SUM.search(question) and not sum_across_rows
            and not (_AGG_MAX.search(question) or _AGG_MIN.search(question)
                     or _AGG_AVG.search(question))):
        # "total amount of other expenses" names a cell; only "all/combined"
        # asks for a sum across rows.
        agg = False
    if agg:
        col_scores: Dict[int, float] = {}
        for _score, h_frac, _r, rec in scored:
            if rec.numeric is None:
                continue
            col_scores[rec.col] = max(col_scores.get(rec.col, 0.0), h_frac)
        best_cols = sorted(col_scores, key=lambda c: col_scores[c], reverse=True)
        if best_cols and col_scores[best_cols[0]] > 0:
            col = best_cols[0]
            best_h = col_scores[col]
            vals = [(r.numeric, r) for _s, _h, _rf, r in scored
                    if r.col == col and r.numeric is not None and _h >= 0.8 * best_h]
            if len(vals) >= 2:
                nums = [v for v, _ in vals]
                if want in ("person", "name", "org", "place", "role") or re.match(
                        r"^\s*(?:who|which)\b", question, re.I):
                    pick = max(vals, key=lambda v: v[0]) if _AGG_MAX.search(question) \
                        else min(vals, key=lambda v: v[0]) if _AGG_MIN.search(question) \
                        else max(vals, key=lambda v: v[0])
                    rec = pick[1]
                    label = rec.row_label or " ".join(
                        w.text for w in grid.rows[rec.row].words if _num(w.text) is None)
                    if label:
                        return label, "grid_aggregate_row", [rec.to_citation()]
                if _AGG_MAX.search(question):
                    ans, why = _fmt_num(max(nums)), "grid_aggregate_max"
                elif _AGG_MIN.search(question):
                    ans, why = _fmt_num(min(nums)), "grid_aggregate_min"
                elif _AGG_AVG.search(question):
                    ans, why = _fmt_num(sum(nums) / len(nums)), "grid_aggregate_avg"
                else:
                    ans, why = _fmt_num(sum(nums)), "grid_aggregate_sum"
                return ans, why, [r.to_citation() for _v, r in vals[:6]]

    if not scored:
        return None
    scored.sort(key=lambda s: s[0], reverse=True)
    best_score, best_h, best_r, best = scored[0]
    # Grounding, not guessing: a cell is an answer only when the question
    # names both its row and its column (or names the column strongly and
    # the cell is a number). A lone shared word is how the old reader
    # returned section titles and page numbers as answers.
    if best_h == 0.0 and best_r == 0.0:
        return None
    if best_h < 0.25 and best_r < 0.5:
        return None
    if best_h == 0.0 and best.numeric is None:
        return None
    if best.numeric is None and len(re.findall(r"[A-Za-z]", best.value)) < 2:
        return None
    if (re.fullmatch(r"(?:19|20)\d{2}\.?", best.value.strip())
            and not re.search(r"\b(?:year|date|when)\b", question, re.I)):
        return None
    # A name question over a labelled row ("Dealer | A. C. Monk | 597,472")
    # is asking for the label, and the label is not a cell of its own.
    if want in text_wants and best_h >= 0.4:
        label = grid.row_label(best.row)
        if want == "place" and _DATE_WORDS.search(label or ""):
            label = ""
        if (label and _valid_grid_value(label, want, question, fits)
                and 1 <= len(label.split()) <= 8):
            return label, "grid_row_label", [best.to_citation()]
    return best.value, "grid_cell", [best.to_citation()]


def grid_summary(grid: Grid) -> Dict[str, Any]:
    """Small structural digest for debugging and benchmark details."""
    return {
        "rows": len(grid.rows),
        "cols": grid.n_cols,
        "header_rows": grid.header_rows,
        "data_rows": grid.data_rows,
        "records": len(grid_records(grid)),
        "sections": grid.sections[:8],
    }
