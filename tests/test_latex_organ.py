"""Unit checks for organ/latex: escaping, parsing, the run() status contract.
These need pdflatex only (no OCR models)."""
import os

import pytest

from organ.latex.escape import UNC_CLOSE, UNC_OPEN, inline_to_latex
from organ.latex.organ import run
from organ.latex.parse import parse_markdown

HAS_PDFLATEX = os.path.exists("/usr/bin/pdflatex") or bool(
    __import__("shutil").which("pdflatex"))


def test_nfc_keeps_superscript_and_fraction():
    # NFKC would have turned these into "x2" and "1/2".
    assert "x²" in inline_to_latex("x²")
    assert "½" in parse_markdown("½").blocks[0].text


def test_dollar_amounts_are_not_math():
    assert inline_to_latex("costs $5 and $10") == "costs \\$5 and \\$10"


def test_brackets_cannot_start_an_optional_argument():
    assert "\\lbrack{}" in inline_to_latex("[a] item")


def test_uncertain_span_becomes_macro():
    out = inline_to_latex(UNC_OPEN + "Sochai" + UNC_CLOSE)
    assert out == "\\uncertain{Sochai}"


def test_missing_file_is_missing(tmp_path):
    r = run(None, [str(tmp_path / "nope.md")], outdir=str(tmp_path / "o"))
    assert r["status"] == "missing"
    assert r["produced"] == []


def test_empty_request_is_missing(tmp_path):
    r = run("please write my thesis", None, outdir=str(tmp_path / "o"))
    assert r["status"] == "missing"


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not installed")
def test_markdown_compiles_and_is_produced(tmp_path):
    src = tmp_path / "n.md"
    src.write_text("# Title\n\nA [b] line with $5 and $10.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n",
                   encoding="utf-8")
    r = run(None, [str(src)], outdir=str(tmp_path / "o"))
    assert r["status"] == "done"
    assert any(p.endswith(".tex") for p in r["produced"])
    assert any(p.endswith(".pdf") for p in r["produced"])


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not installed")
def test_broken_tex_is_repaired_and_reported(tmp_path):
    src = tmp_path / "b.tex"
    src.write_text("\\documentclass{article}\n\\begin{document}\nPrice & cost\n\\end{document}\n",
                   encoding="utf-8")
    r = run(None, [str(src)], outdir=str(tmp_path / "o"))
    assert r["status"] == "done"
    assert r["items"][0]["repairs"]
    assert src.read_text(encoding="utf-8").count("&") == 1  # input never overwritten
