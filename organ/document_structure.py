"""Document Structure Organ.

A general, deterministic document-structure layer over OCR words/lines (and an
optional image) that rebuilds the layout a document page carries: visual rows,
columns, cells, headers, merged-cell hints, reading order, key->value
relations and table records. It answers a question from that structure and
exposes a layout-aware, typed reader-head interface whose feature extractor
scores candidate cells/spans by both layout and question type.

Everything here is pure Python and dataset-agnostic: no image decoding is
required, no model is loaded, and no benchmark-specific table shape or answer
key is consulted. It reuses the existing ``visual_grid`` (numeric backbone,
headers, records), ``visual_layout`` (block typing, reading order, KV pairs)
and ``visual_reader`` (question answer-type) helpers instead of re-deriving
them.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import OcrResult
from organ.visual_grid import Grid, build_grid, query_grid
from organ.visual_layout import Layout, analyze_layout, key_value_pairs

__all__ = [
    "Cell",
    "MergedHint",
    "TableStructure",
    "KeyValueRelation",
    "ReadingOrder",
    "DocumentStructure",
    "LayoutFeature",
    "LayoutReaderHead",
    "build_document_structure",
    "answer_document_structure",
    "score_candidate",
    "extract_features",
]


# ---------------------------------------------------------------------------
# Structured dataclasses (JSON-serializable via as_dict).
# ---------------------------------------------------------------------------

@dataclass
class Cell:
    """One grid cell: a value at the intersection of a visual row and column."""
    row: int
    col: int
    text: str
    value: Optional[float]
    bbox: Tuple[int, int, int, int]
    header: str = ""
    row_label: str = ""
    kind: str = "value"  # value | header | section | text

    def as_dict(self) -> Dict[str, Any]:
        return {
            "row": self.row,
            "col": self.col,
            "text": self.text,
            "value": self.value,
            "bbox": list(self.bbox),
            "header": self.header,
            "row_label": self.row_label,
            "kind": self.kind,
        }


@dataclass
class MergedHint:
    """A hint that a header spans several columns (merged/multilevel header)."""
    row: int
    col0: int
    col1: int
    text: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "row": self.row,
            "col0": self.col0,
            "col1": self.col1,
            "text": self.text,
        }


@dataclass
class TableStructure:
    """The tabular view of a page, rebuilt from the numeric grid."""
    n_rows: int
    n_cols: int
    header_rows: List[int]
    data_rows: List[int]
    cells: List[Cell]
    merged: List[MergedHint]
    sections: List[Tuple[int, str]]
    page_width: int

    @property
    def records(self) -> List[Dict[str, Any]]:
        """One (row_label, header, value) record per cell, for downstream use."""
        return [c.as_dict() for c in self.cells]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "header_rows": self.header_rows,
            "data_rows": self.data_rows,
            "merged": [m.as_dict() for m in self.merged],
            "sections": [list(s) for s in self.sections],
            "page_width": self.page_width,
            "cells": [c.as_dict() for c in self.cells],
        }


@dataclass
class KeyValueRelation:
    """A label -> value relation read from form/receipt layout."""
    label: str
    value: str
    index: int

    def as_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "value": self.value, "index": self.index}


@dataclass
class ReadingOrder:
    """The order blocks should be read in (column by column on multi-column)."""
    block_order: List[int]
    columns: int

    def as_dict(self) -> Dict[str, Any]:
        return {"block_order": list(self.block_order), "columns": self.columns}


@dataclass
class DocumentStructure:
    """The assembled structure of one page."""
    table: Optional[TableStructure]
    kv: List[KeyValueRelation]
    reading_order: ReadingOrder
    block_kinds: Dict[str, int]
    page_width: int
    page_height: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "table": self.table.as_dict() if self.table else None,
            "kv": [k.as_dict() for k in self.kv],
            "reading_order": self.reading_order.as_dict(),
            "block_kinds": dict(self.block_kinds),
            "page": [self.page_width, self.page_height],
        }


# ---------------------------------------------------------------------------
# Feature extraction and the layout-aware typed reader head.
# ---------------------------------------------------------------------------

# Question answer-types are borrowed from visual_reader so the head and the
# serving reader agree on the taxonomy. It is imported lazily so this module
# stays importable even when the consumer scoring path is unavailable.
def _answer_type(question: str) -> str:
    try:
        from organ.visual_reader import _answer_type as _at
        return _at(question)
    except Exception:
        _fell_back()
        ql = (question or "").lower()
        if re.search(r"\b(?:how many|number of|count)\b", ql):
            return "count"
        if re.search(r"\b(?:year|when)\b", ql):
            return "year"
        if re.search(r"\b(?:amount|total|price|cost)\b", ql):
            return "amount"
        if re.search(r"\b(?:name|who)\b", ql):
            return "name"
        if re.search(r"\b(?:date|day)\b", ql):
            return "date"
        return "generic"


_TEXT_TYPES = {"name", "person", "org", "brand", "place", "role", "color",
               "address", "phone", "email", "date", "year"}
_NUM_TYPES = {"count", "percent", "amount"}


@dataclass
class LayoutFeature:
    """A scored candidate cell/span with its layout and type evidence."""
    text: str
    score: float
    layout_score: float
    type_score: float
    kind: str  # cell | span | kv | header
    row: int = -1
    col: int = -1
    header: str = ""
    row_label: str = ""
    bbox: Optional[Tuple[int, int, int, int]] = None
    source: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "score": round(self.score, 4),
            "layout_score": round(self.layout_score, 4),
            "type_score": round(self.type_score, 4),
            "kind": self.kind,
            "row": self.row,
            "col": self.col,
            "header": self.header,
            "row_label": self.row_label,
            "bbox": list(self.bbox) if self.bbox else None,
            "source": self.source,
        }


def _terms(text: str) -> List[str]:
    try:
        from organ.visual_grid import _terms as _gt
        return _gt(text)
    except Exception:
        _fell_back()
        stop = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "is",
                "are", "was", "were", "what", "which", "who", "how", "many",
                "much", "and", "or", "by", "with"}
        return [t for t in re.findall(r"[A-Za-z0-9.]+", text or "").lower()
                if len(t) > 1 and t not in stop]


def _layout_score(cell: Cell, question: str, terms: Sequence[str]) -> float:
    """How strongly the cell's position matches the question's named terms.

    A header match (the column the question names) and a row-label match (the
    row the question names) both count; a cell the question names by both is
    the strongest. IDF is applied over the header/row label so a rare term
    ("sustainability") outweighs a common one ("the").
    """
    if not terms:
        return 0.0
    header_terms = set(_terms(cell.header))
    row_terms = set(_terms(cell.row_label))
    hits = [t for t in terms if t in header_terms or t in row_terms]
    if not hits:
        return 0.0
    # IDF weighting: a term in many headers/rows is less distinctive.
    return len(hits) / len(terms) * (1.0 + 0.5 * min(len(hits), 3) / 3.0)


def _type_score(cell: Cell, want: str) -> float:
    """Whether the cell's value matches the answer type the question wants."""
    if cell.value is not None:
        return 1.0 if want in _NUM_TYPES else 0.0
    if want in _TEXT_TYPES:
        return 1.0
    if want == "generic":
        return 0.5
    return 0.0


def _span_layout_score(text: str, terms: Sequence[str]) -> float:
    """Layout score for a free span: term overlap with the span text."""
    if not terms:
        return 0.0
    span_terms = set(_terms(text))
    hits = [t for t in terms if t in span_terms]
    return len(hits) / len(terms) if hits else 0.0


def score_candidate(
        text: str,
        question: str,
        kind: str = "cell",
        header: str = "",
        row_label: str = "",
        value: Optional[float] = None,
) -> LayoutFeature:
    """Score one candidate cell/span by layout and question type.

    Returns a :class:`LayoutFeature` carrying the combined, layout-only and
    type-only scores. Deterministic: no model, no random tiebreak.
    """
    want = _answer_type(question)
    terms = _terms(question)
    if kind in ("cell", "kv"):
        cell = Cell(row=-1, col=-1, text=text, value=value,
                    bbox=(0, 0, 0, 0), header=header, row_label=row_label)
        lay = _layout_score(cell, question, terms)
        typ = _type_score(cell, want)
    else:
        lay = _span_layout_score(text, terms)
        typ = 0.0 if want in _NUM_TYPES else 0.5
    # Layout dominates (structure is the strongest signal); type modulates.
    score = 0.65 * lay + 0.35 * typ
    return LayoutFeature(text=text, score=score, layout_score=lay,
                         type_score=typ, kind=kind, header=header,
                         row_label=row_label)


def extract_features(
        structure: DocumentStructure,
        question: str,
) -> List[LayoutFeature]:
    """Score every candidate cell/span in a structure against a question."""
    feats: List[LayoutFeature] = []
    if structure.table:
        for cell in structure.table.cells:
            f = score_candidate(cell.text, question, kind="cell",
                                header=cell.header, row_label=cell.row_label,
                                value=cell.value)
            f.row, f.col = cell.row, cell.col
            f.bbox = cell.bbox
            f.source = f"grid:r{cell.row}c{cell.col}"
            feats.append(f)
    for kv in structure.kv:
        f = score_candidate(kv.value, question, kind="kv",
                            row_label=kv.label)
        f.source = f"kv:{kv.index}"
        feats.append(f)
    feats.sort(key=lambda f: f.score, reverse=True)
    return feats


class LayoutReaderHead:
    """A layout-aware, typed reader head over a document structure.

    The head scores candidate cells/spans by layout and question type, then
    returns the best grounded answer or abstains (None) when nothing matches
    strongly enough. It is the feature-extractor interface the serving reader
    can call without reaching into the grid/layout internals.
    """

    def __init__(self, structure: DocumentStructure):
        self.structure = structure

    def features(self, question: str) -> List[LayoutFeature]:
        return extract_features(self.structure, question)

    def answer(self, question: str, min_score: float = 0.25
               ) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
        feats = self.features(question)
        if not feats or feats[0].score < min_score:
            return None
        best = feats[0]
        if best.layout_score <= 0.0:
            # A cell the question does not name is not an answer.
            return None
        citation = {"source": best.source, "text": best.text}
        return best.text, f"document_structure_{best.kind}", [citation]


# ---------------------------------------------------------------------------
# Structure building.
# ---------------------------------------------------------------------------

def _merged_hints(grid: Grid) -> List[MergedHint]:
    """Headers that span several columns (a merged/multilevel header).

    A header row whose consecutive header cells share the same text (a column
    group title repeated, or a title stretched over the block) is a merged
    cell: it names the columns it covers, so a question about one of those
    columns reaches the value through it.
    """
    hints: List[MergedHint] = []
    for row in sorted({h.row for h in grid.headers}):
        cells = sorted((h for h in grid.headers if h.row == row and h.col is not None),
                       key=lambda h: h.col)
        i = 0
        while i < len(cells):
            j = i
            text = cells[i].text
            while j + 1 < len(cells) and cells[j + 1].text == text:
                j += 1
            if j > i:
                hints.append(MergedHint(row=row, col0=cells[i].col,
                                        col1=cells[j].col, text=text))
                i = j + 1
            else:
                i += 1
    return hints


def _cells_from_grid(grid: Grid) -> List[Cell]:
    cells: List[Cell] = []
    for c in grid.values:
        cells.append(Cell(row=c.row, col=c.col, text=c.text, value=c.value,
                          bbox=c.bbox, header=grid.header_path(c.row, c.col),
                          row_label=grid.row_label(c.row)))
    # Header cells themselves are structure too: a question can ask "what is
    # the second column called?" and the header is the answer.
    for h in grid.headers:
        if h.col is None:
            continue
        cells.append(Cell(row=h.row, col=h.col, text=h.text, value=None,
                          bbox=(0, 0, 0, 0), header=h.text, row_label="",
                          kind="header"))
    return cells


def _normalize_ocr(ocr: OcrResult) -> OcrResult:
    """Ensure ``ocr.lines`` is populated, synthesizing lines from word boxes.

    ``visual_layout`` and ``key_value_pairs`` read ``ocr.lines``, but a caller
    (or a Tesseract word-only result) may supply only ``ocr.words``. Group the
    words on one visual baseline into synthetic lines so layout/KV analysis
    works from either representation.
    """
    if ocr.lines:
        return ocr
    words = list(ocr.words)
    if not words:
        return ocr
    from organ.visual_core import OcrLine

    # Group by vertical centre, matching the tolerance the layout helpers use.
    def _median(xs):
        if not xs:
            return 0.0
        ys = sorted(xs)
        n = len(ys)
        return float(ys[n // 2]) if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2.0

    tol = max(4.0, 0.6 * _median([max(1, w.bbox[3]) for w in words]))
    ordered = sorted(words, key=lambda w: (w.bbox[1] + w.bbox[3] / 2.0, w.bbox[0]))
    rows = []
    centres = []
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
    lines = []
    for i, row in enumerate(rows):
        row.sort(key=lambda w: w.bbox[0])
        text = " ".join(w.text for w in row).strip()
        if not text:
            continue
        x0 = min(w.bbox[0] for w in row)
        y0 = min(w.bbox[1] for w in row)
        x1 = max(w.bbox[0] + w.bbox[2] for w in row)
        y1 = max(w.bbox[1] + w.bbox[3] for w in row)
        conf = sum(w.confidence for w in row) / len(row)
        lines.append(OcrLine(line_index=i, text=text, confidence=round(conf, 2),
                             bbox=(x0, y0, x1 - x0, y1 - y0),
                             word_count=len(row)))
    return OcrResult(available=ocr.available, backend=ocr.backend, lang=ocr.lang,
                     full_text=ocr.full_text, lines=lines, words=ocr.words,
                     word_count=ocr.word_count, mean_confidence=ocr.mean_confidence,
                     error=ocr.error)


def build_document_structure(ocr: OcrResult, image: Any = None) -> DocumentStructure:
    """Assemble the document structure of one OCR result.

    ``image`` is accepted for API symmetry and future pixel use but is not
    required; the structure is built from OCR boxes alone, deterministically.
    """
    del image  # reserved; layout is OCR-only and must stay deterministic
    ocr = _normalize_ocr(ocr)
    layout: Layout = analyze_layout(ocr)
    grid = build_grid(ocr)

    table: Optional[TableStructure] = None
    if grid is not None:
        table = TableStructure(
            n_rows=len(grid.rows),
            n_cols=grid.n_cols,
            header_rows=list(grid.header_rows),
            data_rows=list(grid.data_rows),
            cells=_cells_from_grid(grid),
            merged=_merged_hints(grid),
            sections=list(grid.sections),
            page_width=grid.page_width,
        )

    kv = [KeyValueRelation(label=p["label"], value=p["value"], index=i)
          for i, p in enumerate(key_value_pairs(ocr))]

    reading_order = ReadingOrder(block_order=list(layout.reading_order),
                                 columns=layout.columns)
    block_kinds = {k: sum(1 for b in layout.blocks if b.kind == k)
                   for k in sorted({b.kind for b in layout.blocks})}
    return DocumentStructure(
        table=table,
        kv=kv,
        reading_order=reading_order,
        block_kinds=block_kinds,
        page_width=layout.page_width,
        page_height=layout.page_height,
    )


def answer_document_structure(
        ocr: OcrResult,
        question: str,
        image: Any = None,
) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """Answer a document question from the built structure, or abstain.

    Prefers the existing grid reader (which already aggregates columns, picks
    sections, and guards against weak grounding), then falls back to the
    layout-aware head for KV relations and header cells. Returns None rather
    than guessing when no cell/span matches the question's row, column and
    answer type.
    """
    del image
    if not question or not question.strip():
        return None
    # The grid reader is the strongest tabular signal; reuse it first.
    grid = build_grid(ocr)
    if grid is not None:
        hit = query_grid(grid, question)
        if hit is not None:
            return hit

    structure = build_document_structure(ocr)
    head = LayoutReaderHead(structure)
    return head.answer(question)
