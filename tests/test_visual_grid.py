"""Unit gates for the OCR word grid reader.

The grid is rebuilt from word boxes: columns are page regions many cells
share, headers are the text rows above a numeric block, and a record is the
(row label, column header, value) triple at their intersection. These cases
pin that structure with synthetic tables, so no image or tesseract is needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_core import OcrResult, OcrWord  # noqa: E402
from organ.visual_grid import (  # noqa: E402
    build_grid,
    grid_records,
    query_grid,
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


def test_grid_rebuilds_columns_and_headers():
    ocr = _table([
        [("Name", 0), ("Age", 300), ("City", 500)],
        [("Alice", 0), ("30", 300), ("NYC", 500)],
        [("Bob", 0), ("25", 300), ("LA", 500)],
    ])
    grid = build_grid(ocr)
    assert grid is not None
    # The numeric backbone (Age) plus the text column to its right (City):
    # Name is the row label, not a value column.
    assert grid.n_cols == 2, grid.n_cols
    recs = grid_records(grid)
    alice_age = [r for r in recs if r.row_label == "Alice" and "Age" in r.header]
    assert alice_age and alice_age[0].value == "30", recs
    bob_city = [r for r in recs if r.row_label == "Bob" and "City" in r.header]
    assert bob_city and bob_city[0].value == "LA", recs


def test_query_reads_the_cell_the_row_and_column_name():
    ocr = _table([
        [("Name", 0), ("Age", 300), ("City", 500)],
        [("Alice", 0), ("30", 300), ("NYC", 500)],
        [("Bob", 0), ("25", 300), ("LA", 500)],
    ])
    grid = build_grid(ocr)
    hit = query_grid(grid, "What is the age of Bob?")
    assert hit is not None and hit[0] == "25", hit


def test_query_aggregates_a_column():
    ocr = _table([
        [("Name", 0), ("Age", 300)],
        [("Alice", 0), ("30", 300)],
        [("Bob", 0), ("25", 300)],
    ])
    grid = build_grid(ocr)
    hit = query_grid(grid, "What is the highest age?")
    assert hit is not None and hit[0] == "30", hit


def test_query_returns_the_row_of_a_maximum():
    ocr = _table([
        [("Name", 0), ("Options", 300)],
        [("Alice", 0), ("30", 300)],
        [("Bob", 0), ("25", 300)],
    ])
    grid = build_grid(ocr)
    hit = query_grid(grid, "Who has the highest number of options?")
    assert hit is not None and hit[0] == "Alice", hit


def test_prose_is_not_a_grid():
    words = [OcrWord("The quick brown fox", 90.0, (0, i * 24, 180, 18), i + 1)
             for i in range(6)]
    ocr = OcrResult(True, "tesseract", "eng", "", words=words, word_count=6)
    assert build_grid(ocr) is None


def test_page_title_does_not_collapse_the_columns():
    ocr = _table([
        [("ITC Limited Report and Accounts 2013", 0)],
        [("Name", 0), ("Age", 300), ("City", 500)],
        [("Alice", 0), ("30", 300), ("NYC", 500)],
        [("Bob", 0), ("25", 300), ("LA", 500)],
    ])
    grid = build_grid(ocr)
    assert grid is not None
    assert grid.n_cols == 2, grid.n_cols


def test_multilevel_header_path_reaches_the_value():
    ocr = _table([
        [("Attendance", 300)],
        [("Committee", 0), ("No. of meetings", 300)],
        [("Sustainability", 0), ("3", 300)],
        [("Nomination", 0), ("2", 300)],
    ])
    grid = build_grid(ocr)
    assert grid is not None
    recs = grid_records(grid)
    row = [r for r in recs if r.row_label == "Sustainability" and r.value == "3"]
    assert row, recs
    assert "Attendance" in row[0].header and "No. of meetings" in row[0].header, row[0].header


def test_query_picks_the_section_the_question_names():
    ocr = _table([
        [("Nomination Committee", 0)],
        [("Name", 0), ("No. of meetings attended", 300)],
        [("Y. C. Deveshwar", 0), ("2", 300)],
        [("Sustainability Committee", 0)],
        [("Name", 0), ("No. of meetings attended", 300)],
        [("Y. C. Deveshwar", 0), ("3", 300)],
    ])
    grid = build_grid(ocr)
    assert grid is not None
    hit = query_grid(grid, "How many sustainability committee meetings has Y. C. Deveshwar attended?")
    assert hit is not None and hit[0] == "3", hit


def test_query_uses_row_date_and_column_measure():
    ocr = _table([
        [("V. SUSTAINABILITY COMMITTEE", 0)],
        [("Meeting", 0), ("No. of persons present", 300), ("Strength", 550)],
        [("5th April, 2012", 0), ("6", 300), ("6", 550)],
        [("12th June, 2012", 0), ("4", 300), ("6", 550)],
    ])
    grid = build_grid(ocr)
    assert grid is not None
    hit = query_grid(grid, "What is the no. of persons present for the sustainability committee meeting held on 5th April, 2012?")
    assert hit is not None and hit[0] == "6", hit


def test_prose_above_a_table_does_not_become_a_header():
    # A scan has a caption paragraph above the numeric block. The paragraph
    # must reset header accumulation, so a query on a data row does not pull
    # the paragraph's words into its header path.
    ocr = _table([
        [("These children were studied during the entire period.", 0)],
        [("Subject", 0), ("Age", 300), ("Final Wt.", 500)],
        [("J.W.", 0), ("40", 300), ("58.5", 500)],
        [("B.L.", 0), ("5", 300), ("37.0", 500)],
    ])
    grid = build_grid(ocr)
    assert grid is not None
    recs = grid_records(grid)
    bl = [r for r in recs if r.row_label == "B.L." and "Age" in r.header]
    assert bl, recs
    # The prose paragraph must not appear in the header path.
    assert "studied" not in bl[0].header.lower(), bl[0].header


def test_prose_caption_is_not_a_grid_answer():
    # A sentence above a small table is prose, not a cell: it must not appear
    # as a record value or leak into a header path.
    ocr = _table([
        [("Details are given in Table 2 for the seven children.", 0)],
        [("Subject", 0), ("Days on baseline diet", 300), ("Final Wt.", 550)],
        [("J.W.", 0), ("40", 300), ("58.5", 550)],
        [("B.L.", 0), ("25", 300), ("37.0", 550)],
        [("C.R.", 0), ("33", 300), ("35.0", 550)],
    ])
    grid = build_grid(ocr)
    assert grid is not None
    recs = grid_records(grid)
    # No record may carry the prose caption as its value or header.
    for rec in recs:
        assert "children" not in rec.value.lower(), rec.value
        assert "children" not in rec.header.lower(), rec.header
    # The caption is registered as a prose boundary, not a header.
    assert any("children" in s for _r, s in grid.prose_sections)
