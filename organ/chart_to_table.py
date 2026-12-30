"""Chart-to-Table Organ.

A chart page OCRs as loose text: series labels, axis ticks, data labels and a
legend, with no markup saying which value belongs to which mark. This organ
pairs every grounded number with its labels/series/marks, folds them into a
structured table (one row per mark), and answers chart questions from that
table. It exposes calibrated geometry only when the scale is actually known,
plus a chart series/value head interface for mark-label-value pairing.

It reuses ``visual_chart`` (mark-label pairing, numeric reasoning) and
``visual_chart_geom`` (pixel geometry when an image is present). The old
failure mode — returning an arbitrary "best point" when no label/operation
matches — is closed: every path either names the series/label it answers about
or abstains with None.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import OcrResult
from organ.visual_chart import ChartPoint, answer_chart, extract_points

__all__ = [
    "ChartTableRow",
    "ChartTable",
    "CalibratedGeometry",
    "ChartSeriesHead",
    "extract_chart_table",
    "answer_chart_table",
]


# ---------------------------------------------------------------------------
# Structured chart table.
# ---------------------------------------------------------------------------

@dataclass
class ChartTableRow:
    """One grounded mark: a value and the labels/series/axis names around it."""
    value: float
    raw: str
    labels: List[str]
    series: str
    mark: str  # the coordinate label: a year, a category, a slice name
    row: int
    bbox: Tuple[int, int, int, int]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "raw": self.raw,
            "labels": list(self.labels),
            "series": self.series,
            "mark": self.mark,
            "row": self.row,
            "bbox": list(self.bbox),
        }


@dataclass
class ChartTable:
    """The structured table view of a chart page."""
    rows: List[ChartTableRow]
    chart_type: str = ""
    n_marks: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chart_type": self.chart_type,
            "n_marks": self.n_marks,
            "rows": [r.as_dict() for r in self.rows],
        }

    def find(self, name: str) -> Optional[ChartTableRow]:
        """The mark whose series or mark label matches ``name`` (case-folded)."""
        want = name.strip().lower()
        if not want:
            return None
        for r in self.rows:
            cand = {lbl.strip().lower() for lbl in r.labels}
            cand.update({r.series.lower(), r.mark.lower()})
            if want in cand:
                return r
        return None


@dataclass
class CalibratedGeometry:
    """Geometry is exposed only when its scale is known (calibrated)."""
    calibrated: bool
    chart_type: str = ""
    points: List[Dict[str, Any]] = field(default_factory=list)
    legend: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "calibrated": self.calibrated,
            "chart_type": self.chart_type,
            "points": self.points,
            "legend": self.legend,
        }


# ---------------------------------------------------------------------------
# Mark-label-value pairing head.
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"^(?:19|20)\d{2}\.?$")


def _series_and_mark(labels: Sequence[str]) -> Tuple[str, str]:
    """Split a point's labels into (series, mark) by shape.

    ``labels[0]`` is the nearest-label pairing the extractor grounded first
    (same-row text, then the same-column label), so it is the series name;
    ``extract_points`` then appends looser same-row tokens and the x-axis
    category (a year, a month, a slice name). A year/likely axis-category
    label is the mark; everything else is folded into the series side. When
    only one label exists it is the series, leaving the mark empty.
    """
    rest = [lbl.strip() for lbl in labels if lbl and lbl.strip()]
    if not rest:
        return "", ""
    # The grounded nearest label is the series name; later loose tokens are
    # candidates for the mark only.
    first = rest[0]
    others = rest[1:]
    mark = ""
    for lbl in others:
        if _YEAR_RE.match(lbl):
            mark = lbl
            break
    series = first
    if not mark and _YEAR_RE.match(first):
        # A year-only point: the year is the mark and there is no series.
        series = ""
        mark = first
    return series, mark


def _row_from_point(p: ChartPoint) -> ChartTableRow:
    series, mark = _series_and_mark(p.labels)
    return ChartTableRow(value=p.value, raw=p.raw, labels=list(p.labels),
                         series=series, mark=mark, row=p.row, bbox=p.bbox)


def _calibrated_geometry(geom: Any) -> Optional[CalibratedGeometry]:
    """Expose geometry only when it declares its scale known.

    ``geom`` may be a precomputed result dict (from
    ``visual_chart_geom.analyze_chart_image``) or an image payload from which
    the geometry is derived lazily. Uncalibrated geometry is dropped, so a
    caller can never mistake an un-scaled estimate for a measured value.
    """
    result: Optional[Dict[str, Any]] = None
    if isinstance(geom, dict):
        result = geom
    else:
        # An ImagePayload-like object: decode geometry lazily.
        try:
            from organ.visual_chart_geom import analyze_chart_image
            from organ.visual_core import ImagePayload
            if isinstance(geom, ImagePayload):
                result = analyze_chart_image(geom, OcrResult(True, None, "eng", "", []))
        except Exception:
            _fell_back()
            result = None
    if not result:
        return None
    cal = result.get("calibration") or {}
    if not cal.get("ok"):
        return None
    return CalibratedGeometry(
        calibrated=True,
        chart_type=str(result.get("chart_type") or ""),
        points=list(result.get("points") or []),
        legend=[e.get("label") for e in (result.get("legend") or [])],
    )


class ChartSeriesHead:
    """A chart series/value head: mark-label-value pairing over a table.

    ``geometry`` is the calibrated result when the scale is known; otherwise
    it is None and the head answers only from the OCR-derived table, refusing
    to invent an un-scaled value.
    """

    def __init__(self, table: ChartTable, geometry: Optional[CalibratedGeometry] = None):
        self.table = table
        self.geometry = geometry

    def series_values(self) -> Dict[str, List[float]]:
        """All values grouped by their series label."""
        out: Dict[str, List[float]] = {}
        for r in self.table.rows:
            key = r.series or r.mark
            if key:
                out.setdefault(key, []).append(r.value)
        return out

    def value_of(self, name: str) -> Optional[float]:
        row = self.table.find(name)
        return row.value if row is not None else None

    def answer(self, question: str
               ) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
        """Answer a chart question from the table, or abstain.

        Delegates to the shared OCR chart reader, which already closes the
        arbitrary-best-point failure mode; the calibrated geometry is passed
        through when available so colour/count/median questions can be
        answered from pixels, but only when the scale is known.
        """
        return answer_chart_table(self.table, question, self.geometry)


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------

def extract_chart_table(ocr: OcrResult, image: Any = None,
                        geom: Any = None) -> ChartTable:
    """Extract the structured table of a chart page.

    ``image`` is accepted for API symmetry and may carry geometry; ``geom`` is
    a precomputed geometry result dict or an image payload. The table itself
    is built from OCR mark-label-value pairing, so it is deterministic and
    never depends on pixel calibration for its rows.
    """
    points = extract_points(ocr)
    rows = [_row_from_point(p) for p in points]
    chart_type = ""
    if isinstance(geom, dict):
        chart_type = str(geom.get("chart_type") or "")
    return ChartTable(rows=rows, chart_type=chart_type, n_marks=len(rows))


def answer_chart_table(ocr: OcrResult, question: str, image: Any = None,
                       geom: Any = None
                       ) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """Answer a chart question from the extracted table, or abstain.

    The table's mark-label-value pairing drives the answer; pixel geometry is
    consulted only when an image/geometry is present and calibrated. When no
    label or operation matches the question, this returns None rather than an
    arbitrary "best point".
    """
    del image
    if not question or not question.strip():
        return None

    table = extract_chart_table(ocr, geom=geom)
    head = ChartSeriesHead(table, _calibrated_geometry(geom))

    # A question that names a specific series/mark is answered from the table
    # first: the table names the exact series, so a cross-row label cannot
    # make "green" return "blue"'s value (the old best-point failure mode).
    named = _named_series_answer(head, question)
    if named is not None:
        return named

    # Aggregates/operations (max/min/sum/median/difference/colour/count) are
    # the shared reader's strength: it already grounds them and abstains when
    # nothing matches. Delegate to it, then fall back to the table's own
    # max/min/aggregate handling.
    if isinstance(ocr, OcrResult):
        hit = answer_chart(ocr, question)
        if hit is not None:
            return hit

    return _answer_from_table(head, question)


def _named_series_answer(head: ChartSeriesHead, question: str
                         ) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """Answer a question that names one series/mark, from the table only."""
    table = head.table
    if not table.rows:
        return None
    terms = _terms(question)
    if not terms:
        return None
    ql = (question or "").lower()
    # A pure aggregate/operation question names no series: leave it to the
    # shared reader, whose max/min/sum logic is richer than the table's.
    if re.search(r"\b(?:highest|maximum|max|largest|lowest|minimum|min|smallest|"
                 r"total|sum|average|mean|median|difference|ratio)\b", ql) \
            and not re.search(r"\bvalue of\b|\bof\s+the\b", ql):
        return None
    for r in table.rows:
        names = {lbl.strip().lower() for lbl in r.labels}
        names.update({r.series.lower(), r.mark.lower()})
        if any(t in names for t in terms):
            cite = [{"source": f"image:chart:r{r.row}",
                     "text": f"{r.series or r.mark} {r.raw}"}]
            return r.raw, "chart_table_value", cite
    return None


def _answer_from_table(head: ChartSeriesHead, question: str
                       ) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """Answer from a chart table's grounded rows, or abstain."""
    table = head.table
    if not table.rows:
        return None
    terms = _terms(question)
    ql = (question or "").lower()

    named = None
    for r in table.rows:
        names = {lbl.strip().lower() for lbl in r.labels}
        names.update({r.series.lower(), r.mark.lower()})
        if terms and any(t in names for t in terms):
            named = r
            break
    if named is not None:
        cite = [{"source": f"image:chart:r{named.row}",
                 "text": f"{named.series or named.mark} {named.raw}"}]
        return named.raw, "chart_table_value", cite

    # max/min over the grounded marks is a real operation, not a guess.
    vals = [r.value for r in table.rows]
    if re.search(r"\b(?:highest|maximum|max|largest)\b", ql):
        r = max(table.rows, key=lambda x: x.value)
        return r.raw, "chart_table_max", [
            {"source": f"image:chart:r{r.row}", "text": f"{r.series or r.mark} {r.raw}"}]
    if re.search(r"\b(?:lowest|minimum|min|smallest)\b", ql):
        r = min(table.rows, key=lambda x: x.value)
        return r.raw, "chart_table_min", [
            {"source": f"image:chart:r{r.row}", "text": f"{r.series or r.mark} {r.raw}"}]
    if vals and re.search(r"\b(?:total|sum|average|mean)\b", ql):
        val = sum(vals) if re.search(r"\b(?:total|sum)\b", ql) \
            else sum(vals) / len(vals)
        return _fmt(val, table.rows[0]), "chart_table_aggregate", [
            {"source": f"image:chart:r{r.row}", "text": r.raw}
            for r in table.rows[:6]]
    return None


def _terms(text: str) -> List[str]:
    try:
        from organ.visual_chart import _terms as _ct
        return _ct(text)
    except Exception:
        _fell_back()
        stop = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "is",
                "are", "what", "which", "who", "how", "many", "much", "value",
                "and", "or", "by", "with"}
        return [t for t in re.findall(r"[A-Za-z0-9.]+", (text or "").lower())
                if len(t) > 1 and t not in stop]


def _fmt(val: float, like: ChartTableRow) -> str:
    if "%" in like.raw:
        return f"{val:g}%"
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")
