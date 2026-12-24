"""Unit gates for the printed-OCR ensemble and lexicon post-correction.

The OCRBench failures on receipts and handwriting are mostly page-reading
misses, so these tests pin the general mechanics: agreement between passes
beats a lone reading, a confident primary is not overwritten by a weak extra
pass, novel lines are rescued, and the lexicon only fixes unambiguous
non-words on low-confidence lines.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ import visual_ocr as vo  # noqa: E402
from organ.visual_core import OcrLine, OcrWord  # noqa: E402


def _line(idx, text, conf=60.0, bbox=(0, 0, 200, 18)):
    return OcrLine(idx, text, conf, bbox, len(text.split()))


def _word(idx, text, conf=60.0, bbox=(0, 0, 50, 18)):
    return OcrWord(text, conf, bbox, idx)


def test_default_extra_passes_cover_block_and_sparse_layouts(monkeypatch):
    monkeypatch.delenv("REBAR_OCR_MULTIPASS_PSM", raising=False)
    assert vo._multipass_psms() == (6, 11)
    monkeypatch.setenv("REBAR_OCR_MULTIPASS_PSM", "4,12")
    assert vo._multipass_psms() == (4, 12)
    monkeypatch.setenv("REBAR_OCR_MULTIPASS_PSM", "0")
    assert vo._multipass_psms() == ()


def test_agreement_between_two_passes_replaces_a_lone_primary():
    primary = [_line(1, "ptaying", conf=40.0)]
    extra1 = ([_line(1, "paying", conf=55.0)], [_word(1, "paying", 55.0)])
    extra2 = ([_line(1, "paying", conf=58.0)], [_word(1, "paying", 58.0)])
    lines, _words = vo._fuse_ocr_passes(primary, [], [extra1, extra2])
    assert lines[0].text == "paying"


def test_agreement_does_not_overwrite_a_confident_primary():
    primary = [_line(1, "TOTAL 203.00", conf=88.0)]
    extra1 = ([_line(1, "TOTAL 202.00", conf=60.0)], [])
    extra2 = ([_line(1, "TOTAL 202.00", conf=61.0)], [])
    lines, _words = vo._fuse_ocr_passes(primary, [], [extra1, extra2])
    assert lines[0].text == "TOTAL 203.00"


def test_lone_extra_pass_does_not_overwrite_a_confident_primary():
    primary = [_line(1, "Confident text", conf=92.0)]
    extra = ([_line(1, "Confjdent text", conf=80.0)], [])
    lines, _words = vo._fuse_ocr_passes(primary, [], [extra])
    assert lines[0].text == "Confident text"


def test_moderately_confident_primary_is_kept_even_against_stronger_extra():
    primary = [_line(1, "TOTAL 203.00", conf=60.0)]
    extra = ([_line(1, "TOTAL 203.0G", conf=90.0)], [])
    lines, _words = vo._fuse_ocr_passes(primary, [], [extra])
    assert lines[0].text == "TOTAL 203.00"


def test_lone_extra_pass_replaces_only_when_clearly_more_confident():
    primary = [_line(1, "Becorne", conf=35.0)]
    extra = ([_line(1, "Become", conf=88.0)], [])
    lines, _words = vo._fuse_ocr_passes(primary, [], [extra])
    assert lines[0].text == "Become"


def test_novel_extra_line_is_appended_but_duplicate_is_not():
    primary = [_line(1, "TOTAL 9.00", conf=80.0, bbox=(0, 0, 200, 18))]
    extra = ([
        _line(1, "TOTAL 9.00", conf=85.0, bbox=(0, 0, 200, 18)),
        _line(2, "INVOICE 123", conf=90.0, bbox=(0, 40, 200, 18)),
    ], [])
    lines, _words = vo._fuse_ocr_passes(primary, [], [extra])
    assert [l.text for l in lines] == ["TOTAL 9.00", "INVOICE 123"]
    assert [l.line_index for l in lines] == [1, 2]


def test_lexicon_fixes_unambiguous_non_word_on_low_confidence_line():
    out = vo._lexicon_post_correct([_line(1, "T0TAL", conf=45.0)])
    assert out[0].text == "TOTAL"
    # A clean word on a low-confidence line is unchanged.
    clean = _line(1, "total", conf=45.0)
    out2 = vo._lexicon_post_correct([clean])
    assert out2[0].text == clean.text
    # High-confidence text is never rewritten.
    high = _line(1, "T0TAL", conf=95.0)
    out3 = vo._lexicon_post_correct([high])
    assert out3[0].text == high.text


def test_lexicon_leaves_ambiguous_and_clean_words_alone():
    # Unknown proper nouns stay unchanged when no single confusion candidate
    # is a dictionary word.
    out = vo._lexicon_post_correct([_line(1, "TEBRAU", conf=40.0)])
    assert out[0].text == "TEBRAU"
    out2 = vo._lexicon_post_correct([_line(1, "total", conf=40.0)])
    assert out2[0].text == "total"


def test_lexicon_requires_one_candidate_only():
    # Direct check of the ambiguity rule with a tiny injected lexicon.
    # "1ate" can become "late" (1->l) or "iate" (1->i): ambiguous, so leave it.
    assert vo._lexicon_candidate("1ate", frozenset({"late", "iate"})) is None
    assert vo._lexicon_candidate("1ate", frozenset({"late"})) == "late"
    assert vo._lexicon_candidate("c0at", frozenset({"coat"})) == "coat"


def test_cache_key_changes_with_ensemble_configuration(monkeypatch):
    from organ.visual_core import ImagePayload

    img = ImagePayload(b"x", "png", 10, 10, 1, "abc", "bytes", "x.png")
    k1 = vo._ocr_cache_key(img, "eng", "default", (6, 11), True)
    k2 = vo._ocr_cache_key(img, "eng", "default", (6,), True)
    assert k1 != k2
