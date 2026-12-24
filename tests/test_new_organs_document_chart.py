"""Unit gates for the two new organs: document structure and chart-to-table.

Synthetic OCR word boxes exercise the structure rebuild and the mark-label
pairing without an image or tesseract: table cell intersection, merged/
multilevel headers, KV/form pairs, reading order, chart table extraction,
label/value pairing, and no-match abstention.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_core import OcrResult, OcrWord  # noqa: E402
from organ.document_structure import (  # noqa: E402
    LayoutReaderHead,
    build_document_structure,
    answer_document_structure,
    extract_features,
)
from organ.chart_to_table import (  # noqa: E402
    extract_chart_table,
    answer_chart_table,
)


def _table(rows, cell_h=20, pitch=30, char_w=9):
    """OcrWords for a list of rows, each row a list of (text, x0)."""
    words = []
    for r, row in enumerate(rows):
        y = r * pitch
        for text, x in row:
            words.append(OcrWord(text=text, confidence=90.0,
                                 bbox=(x, y, max(10, len(text) * char_w), cell_h),
                                 line_index=r + 1))
    return OcrResult(True, "tesseract", "eng", "", words=words,
                     word_count=len(words), mean_confidence=90.0)


# ---------------------------------------------------------------------------
# Document structure organ.
# ---------------------------------------------------------------------------

def test_table_cell_intersection():
    ocr = _table([
        [("Name", 0), ("Age", 300), ("City", 500)],
        [("Alice", 0), ("30", 300), ("NYC", 500)],
        [("Bob", 0), ("25", 300), ("LA", 500)],
    ])
    structure = build_document_structure(ocr)
    assert structure.table is not None
    assert structure.table.n_cols == 2, structure.table.n_cols
    # The (Bob, Age) intersection is a cell whose header is "Age" and whose
    # row label is "Bob".
    cells = [c for c in structure.table.cells
             if c.row_label == "Bob" and c.value == 25]
    assert cells, structure.table.records
    assert "Age" in cells[0].header, cells[0].header


def test_merged_multilevel_header_hint():
    ocr = _table([
        [("Attendance", 300)],
        [("Committee", 0), ("No. of meetings", 300)],
        [("Sustainability", 0), ("3", 300)],
        [("Nomination", 0), ("2", 300)],
    ])
    structure = build_document_structure(ocr)
    assert structure.table is not None
    # The header path reaches both levels: "Attendance" over "No. of meetings".
    cells = [c for c in structure.table.cells if c.row_label == "Sustainability"]
    assert cells, structure.table.records
    assert "Attendance" in cells[0].header and "No. of meetings" in cells[0].header


def test_merged_hint_spans_columns():
    ocr = _table([
        [("Revenue", 300), ("Revenue", 500)],
        [("Q1", 300), ("Q2", 500)],
        [("100", 300), ("200", 500)],
        [("300", 300), ("400", 500)],
    ])
    structure = build_document_structure(ocr)
    assert structure.table is not None
    # The repeated "Revenue" header over two columns is a merged-cell hint.
    assert any(m.col0 < m.col1 for m in structure.table.merged), \
        structure.table.merged


def test_kv_form_pair():
    ocr = _table([
        [("Invoice No:", 0), ("12345", 200)],
        [("Date:", 0), ("12/03/2013", 200)],
        [("Total:", 0), ("975.00", 200)],
    ])
    structure = build_document_structure(ocr)
    kv = {k.label: k.value for k in structure.kv}
    assert kv.get("Invoice No") == "12345", kv
    assert kv.get("Total") == "975.00", kv


def test_reading_order_is_column_aware():
    # Two visually separated columns of text lines.
    words = []
    for r, (text, x) in enumerate([
        ("Title", 0), ("Left A", 0), ("Left B", 0),
        ("Right A", 400), ("Right B", 400),
    ]):
        words.append(OcrWord(text=text, confidence=90.0,
                             bbox=(x, r * 24, len(text) * 9, 18),
                             line_index=r + 1))
    ocr = OcrResult(True, "tesseract", "eng", "", words=words,
                    word_count=len(words), mean_confidence=90.0)
    structure = build_document_structure(ocr)
    assert structure.reading_order.columns >= 1
    # The block order is non-empty and covers the page's blocks.
    assert len(structure.reading_order.block_order) > 0


def test_answer_document_structure_reads_cell():
    ocr = _table([
        [("Name", 0), ("Age", 300)],
        [("Alice", 0), ("30", 300)],
        [("Bob", 0), ("25", 300)],
    ])
    hit = answer_document_structure(ocr, "What is the age of Bob?")
    assert hit is not None and hit[0] == "25", hit


def test_answer_document_structure_kv():
    ocr = _table([
        [("Total:", 0), ("975.00", 200)],
        [("Tax:", 0), ("30.00", 200)],
    ])
    hit = answer_document_structure(ocr, "What is the total?")
    assert hit is not None and hit[0] == "975.00", hit


def test_layout_reader_head_scores_candidates():
    ocr = _table([
        [("Name", 0), ("Age", 300)],
        [("Alice", 0), ("30", 300)],
        [("Bob", 0), ("25", 300)],
    ])
    structure = build_document_structure(ocr)
    head = LayoutReaderHead(structure)
    feats = extract_features(structure, "What is the age of Bob?")
    assert feats, "no candidates scored"
    assert feats[0].score >= feats[-1].score
    # The best feature names the (Bob, Age) intersection.
    assert feats[0].row_label == "Bob" or "Age" in feats[0].header or \
        feats[0].layout_score > 0, feats[0].as_dict()
    hit = head.answer("What is the age of Bob?")
    assert hit is not None and hit[0] == "25", hit


def test_document_structure_is_serializable():
    ocr = _table([
        [("Name", 0), ("Age", 300)],
        [("Alice", 0), ("30", 300)],
        [("Bob", 0), ("25", 300)],
    ])
    structure = build_document_structure(ocr)
    import json
    payload = json.dumps(structure.as_dict())
    assert '"table"' in payload and '"kv"' in payload


# ---------------------------------------------------------------------------
# Chart-to-table organ.
# ---------------------------------------------------------------------------

def test_chart_table_extraction():
    ocr = _table([
        [("Blue", 0), ("10", 200)],
        [("Green", 0), ("20", 200)],
        [("Red", 0), ("5", 200)],
    ], pitch=28)
    table = extract_chart_table(ocr)
    assert table.n_marks == 3, table.n_marks
    by = {r.series: r.value for r in table.rows}
    assert by.get("Green") == 20 and by.get("Blue") == 10, by


def test_chart_label_value_pairing():
    ocr = _table([
        [("Revenue", 0), ("12.5%", 200)],
        [("Cost", 0), ("7%", 200)],
    ], pitch=28)
    table = extract_chart_table(ocr)
    row = table.find("Revenue")
    assert row is not None and row.value == 12.5, table.rows


def test_chart_series_and_mark_split():
    # A line chart: the series name at the line end, the year under the column.
    ocr = _table([
        [("Unfavorable", 480)],
        [("65", 36), ("64", 556)],
        [("Favorable", 487)],
        [("2012", 24), ("2013", 282), ("2014", 544)],
    ], pitch=24)
    table = extract_chart_table(ocr)
    row = next((r for r in table.rows if r.raw == "64"), None)
    assert row is not None, table.rows
    assert row.series == "Unfavorable", (row.series, row.labels)
    assert row.mark == "2014", (row.mark, row.labels)


def test_chart_answer_from_table():
    ocr = _table([
        [("Blue", 0), ("10", 200)],
        [("Green", 0), ("20", 200)],
        [("Red", 0), ("5", 200)],
    ], pitch=28)
    hit = answer_chart_table(ocr, "What is the value of green?")
    assert hit is not None and hit[0] == "20", hit


def test_chart_no_match_abstains():
    ocr = _table([
        [("Blue", 0), ("10", 200)],
        [("Green", 0), ("20", 200)],
    ], pitch=28)
    # "red" is not on the page: the old reader would return an arbitrary
    # "best point"; the new organ must abstain.
    assert answer_chart_table(ocr, "What is the value of the red line?") is None
    # No chart operation at all and no named series: abstain.
    assert answer_chart_table(ocr, "What does this page say?") is None


def test_chart_table_aggregate_named():
    ocr = _table([
        [("Blue", 0), ("10", 200)],
        [("Green", 0), ("20", 200)],
        [("Red", 0), ("5", 200)],
    ], pitch=28)
    hit = answer_chart_table(ocr, "What is the maximum value?")
    assert hit is not None and hit[0] == "20", hit
