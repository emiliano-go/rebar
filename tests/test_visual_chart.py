"""Unit gates for chart OCR numeric reasoning."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_chart import (  # noqa: E402
    _geometry_count_hit,
    _parse_num,
    _prefer_geometry,
    _terms,
    answer_chart,
    extract_points,
)
from organ.visual_reader import _answer_from_ocr_units  # noqa: E402
from organ.visual_core import OcrLine, OcrResult, OcrWord  # noqa: E402


def _ocr(rows, pitch=28, char_w=9):
    words = []
    for r, row in enumerate(rows):
        for text, x in row:
            words.append(OcrWord(text=text, confidence=90.0,
                                 bbox=(x, r * pitch, max(10, len(text) * char_w), 18),
                                 line_index=r + 1))
    return OcrResult(True, "tesseract", "eng", "", words=words,
                     word_count=len(words), mean_confidence=90.0)


def test_points_pair_numbers_with_their_row_labels():
    ocr = _ocr([[("Blue", 0), ("10", 200)],
                [("Green", 0), ("20", 200)],
                [("Red", 0), ("5", 200)]])
    pts = extract_points(ocr)
    by = {p.label: p.value for p in pts}
    assert by.get("Green") == 20 and by.get("Blue") == 10, by


def test_max_value_and_argmax():
    ocr = _ocr([[("Blue", 0), ("10", 200)],
                [("Green", 0), ("20", 200)],
                [("Red", 0), ("5", 200)]])
    ans, _why, _c = answer_chart(ocr, "What is the maximum value?")
    assert ans == "20", ans
    ans, _why, _c = answer_chart(ocr, "Which color has the highest value?")
    assert ans == "Green", ans


def test_minimum_and_difference():
    ocr = _ocr([[("Blue", 0), ("10", 200)],
                [("Green", 0), ("20", 200)],
                [("Red", 0), ("5", 200)]])
    ans, _why, _c = answer_chart(ocr, "What is the lowest value?")
    assert ans == "5", ans
    ans, _why, _c = answer_chart(ocr, "What is the difference between blue and green?")
    assert ans == "10", ans


def test_value_of_a_named_series_keeps_its_surface():
    ocr = _ocr([[("Revenue", 0), ("12.5%", 200)],
                [("Cost", 0), ("7%", 200)]])
    ans, _why, _c = answer_chart(ocr, "What is the value of revenue?")
    assert ans == "12.5%", ans


def test_axis_tick_rows_are_not_data():
    ocr = _ocr([[("0", 0), ("10", 100), ("20", 200)],
                [("Blue", 0), ("10", 200)]])
    pts = extract_points(ocr)
    assert all(p.raw != "20" or p.label.lower() != "blue" for p in pts)


def test_number_only_row_gets_its_series_and_year_labels():
    # A line chart prints the data numbers on a number-only row; the series
    # name sits beside the end of the line and the year under the column.
    ocr = _ocr([[("Unfavorable", 480)],
                [("65", 36), ("64", 556)],
                [("Favorable", 487)],
                [("2012", 24), ("2013", 282), ("2014", 544)]])
    by = {p.raw: p.labels for p in extract_points(ocr)}
    assert "Unfavorable" in by["64"], by
    assert "2014" in by["64"], by
    ans, _why, _c = answer_chart(ocr, "What is the unfavourable value in 2014?")
    assert ans == "64", ans


def test_british_spelling_matches_american_ocr():
    assert _terms("unfavourable") == _terms("unfavorable")
    assert _terms("colour") == _terms("color")
    ocr = _ocr([[("Unfavorable", 0), ("10", 200)],
                [("2014", 0), ("2014", 200)]])
    ans, _why, _c = answer_chart(ocr, "What is the unfavourable value in 2014?")
    assert ans == "10", ans


def test_same_row_label_beats_source_text_in_the_same_column():
    # "Incidence 2122" on one row; the source credit "cceY" sits directly
    # below the number and must not steal the label.
    ocr = _ocr([[("Incidence", 20), ("2122", 797)],
                [("Source:", 16), ("cceY", 798)]])
    pt = next(p for p in extract_points(ocr) if p.raw == "2122")
    assert "Incidence" in pt.labels, pt.labels
    ans, why, _c = answer_chart(ocr, "What does the value 2122 represent?")
    assert ans == "Incidence" and why == "chart_value_label", (ans, why)


def test_named_colour_series_does_not_fall_back_to_another_series():
    ocr = _ocr([[("Blue", 0), ("10", 200)],
                [("Green", 0), ("20", 200)]])
    assert answer_chart(ocr, "What is the maximum value of the red line?") is None


def test_comparison_between_two_named_series_is_yes_no():
    ocr = _ocr([[("Denmark", 0), ("0.03", 200)],
                [("Croatia", 0), ("0.01", 200)]])
    ans, why, _c = answer_chart(ocr, "Is the value of Denmark more then Croatia?")
    assert ans == "yes" and why == "chart_compare", (ans, why)


def test_geometry_yields_to_a_grounded_ocr_value_but_keeps_colour():
    ocr = _ocr([[("Unfavorable", 0), ("64", 200)]])
    ocr = OcrResult(True, "tesseract", "eng", "Unfavorable 64", words=ocr.words,
                    word_count=2, mean_confidence=90.0)
    py = ("64", "chart_value", [])
    geom = ("100", "chart_extreme_value", [])
    assert not _prefer_geometry("What is the unfavourable value?", ocr, py, geom, 0.6)
    assert _prefer_geometry("What is the colour of the bar?", ocr, py, geom, 0.6)
    assert not _prefer_geometry("What is the value?", ocr, None, geom, 0.45)


def test_primary_reader_threads_image_and_classification_to_chart(monkeypatch):
    ocr = _ocr([[("Blue", 0), ("10", 200)]])
    ocr.lines = [OcrLine(line_index=1, text="Blue 10", confidence=90.0,
                         bbox=(0, 0, 200, 18), word_count=2)]
    sentinel = object()
    seen = {}

    def fake_answer_chart(ocr_arg, question, image=None):
        seen["image"] = image
        return ("10", "chart_fake", [])

    import organ.visual_chart as VC
    monkeypatch.setattr(VC, "answer_chart", fake_answer_chart)
    ans, abstained, why, _c = _answer_from_ocr_units(
        ocr, "What is the value of the blue line in the chart?",
        image=sentinel, classification=object())
    assert not abstained and ans == "10" and why == "chart_fake", (ans, why)
    assert seen["image"] is sentinel


def test_chart_likeness_accepts_plot_classifications_but_not_forms():
    from organ.visual_chart_geom import looks_like_chart

    class _C:
        def __init__(self, top):
            self.top_label = top

    ocr = _ocr([[("68%", 100)], [("Dissatisfied", 80)],
                [("32%", 200)], [("Satisfied", 180)], [("Spain", 20)]])
    assert looks_like_chart("What is the percentage of dissatisfied people?",
                            ocr, _C("screenshot_ui"))
    assert looks_like_chart("What is the percentage of dissatisfied people?",
                            ocr, _C("table_spreadsheet"))
    assert not looks_like_chart("What is the percentage of dissatisfied people?",
                                ocr, _C("invoice"))
    assert not looks_like_chart(
        "What is the value of 'Mostly bad news' increased from Jan 2011 to Sep 2011?",
        ocr, _C("table_spreadsheet"))


def test_leading_zero_decimal_ocr_tokens_are_repaired():
    assert _parse_num("003") == 0.03
    assert _parse_num("096") == 0.96
    assert _parse_num("01") == 0.1
    assert _parse_num("10") == 10.0


def test_geometry_count_uses_dominant_marks_and_drops_fragments():
    geores = {"chart_type": "bar", "series": [
        {"shape": "bar", "area": 10000.0},
        {"shape": "bar", "area": 3000.0},
        {"shape": "bar", "area": 100.0},   # anti-alias fragment
        {"shape": "line", "area": 9000.0},  # axis/label noise
    ]}
    hit = _geometry_count_hit("How many bars are there in the graph?", geores)
    assert hit and hit[0] == "2", hit
    hit = _geometry_count_hit("Is the pie chart divided into 2 segments?",
                              {"chart_type": "pie", "series": [
                                  {"shape": "pie", "area": 10000.0},
                                  {"shape": "pie", "area": 9000.0},
                                  {"shape": "pie", "area": 20.0}]})
    assert hit and hit[0] == "yes", hit
    # A "how many times" question is a ratio, never a mark count.
    assert _geometry_count_hit(
        "How many times is green bar greater than Agriculture bar?", geores) is None
