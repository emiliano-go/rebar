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
    assert inline_to_latex("[a] item").startswith("{[}a{]}")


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


# ---- regression tests for the review items -------------------------------

from organ.latex.compile import compile_tex  # noqa: E402
from organ.latex.escape import flagged_to_latex, guard_line_start  # noqa: E402
from organ.latex.parse import parse_markdown as _pm  # noqa: E402
from organ.latex.model import MathBlock  # noqa: E402


def test_display_math_is_math_not_text():
    d = _pm("Intro $$x^2$$ ok\n\n\\[\na = b\n\\]\n\n\\begin{align}\nx &= 1\n\\end{align}\n")
    maths = [b for b in d.blocks if isinstance(b, MathBlock)]
    assert [m.raw for m in maths] == [False, True]          # \[..\] wrapped, align raw
    assert "$x^2$" in inline_to_latex("$$x^2$$")


def test_math_only_latex_line_is_wrapped_and_other_commands_raw():
    d = _pm("\\frac{a}{b}\n\n\\section{X}\n")
    assert [(b.tex, b.raw) for b in d.blocks] == [("\\frac{a}{b}", False), ("\\section{X}", True)]


def test_ocr_text_is_not_markdown():
    s = flagged_to_latex("price $5 *n_1")
    assert "\\$5" in s and "\\*" not in s and "$5" not in s.replace("\\$5", "")
    assert "\\uncertain{" in flagged_to_latex("a " + UNC_OPEN + "Sochai" + UNC_CLOSE)


def test_leading_star_and_bracket_are_guarded():
    assert guard_line_start("*x") == "{}*x"
    assert guard_line_start("[x") == "{}[x"


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not installed")
def test_produced_tex_is_the_text_that_compiled(tmp_path):
    src = tmp_path / "v.md"
    src.write_text("Code:\n\n```\nline one   \n\n\n\nline two\n```\n", encoding="utf-8")
    r = run(None, [str(src)], outdir=str(tmp_path / "o"))
    assert r["status"] == "done"
    written = open(r["items"][0]["tex"], encoding="utf-8").read()
    again = compile_tex(written, str(tmp_path / "b"))
    assert again.ok
    assert "line one   " in written  # verbatim content is kept exactly


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not installed")
def test_one_missing_input_makes_status_missing(tmp_path):
    good = tmp_path / "g.md"
    good.write_text("# Ok\n\nText.\n", encoding="utf-8")
    r = run(None, [str(good), str(tmp_path / "absent.md")], outdir=str(tmp_path / "o"))
    assert r["status"] == "missing"
    assert "absent.md" in r["text"]
    assert len(r["produced"]) == 2  # the good file is still produced


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not installed")
def test_unicode_outside_pdftex_compiles_through_lualatex(tmp_path):
    src = tmp_path / "u.md"
    src.write_text("Angle θ and sum ∑ and arrow ⇒ here.\n", encoding="utf-8")
    r = run(None, [str(src)], outdir=str(tmp_path / "o"))
    assert r["status"] == "done"


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not installed")
def test_tex_repair_never_creates_accent_commands(tmp_path):
    src = tmp_path / "r.tex"
    src.write_text("\\documentclass{article}\n\\begin{document}\nValue x^2 and a_b here\n"
                   "\\end{document}\n", encoding="utf-8")
    r = run(None, [str(src)], outdir=str(tmp_path / "o"))
    assert r["status"] == "done", r["text"]
    out = open(r["items"][0]["tex"], encoding="utf-8").read()
    assert "\\^" not in out
    assert "\\textasciicircum{}" in out


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not installed")
def test_tex_input_resolves_files_next_to_source(tmp_path):
    (tmp_path / "part.tex").write_text("Included text.\n", encoding="utf-8")
    main = tmp_path / "main.tex"
    main.write_text("\\documentclass{article}\n\\begin{document}\n\\input{part}\n\\end{document}\n",
                    encoding="utf-8")
    r = run(None, [str(main)], outdir=str(tmp_path / "o"))
    assert r["status"] == "done", r["text"]


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not installed")
def test_unicode_in_code_block_compiles(tmp_path):
    src = tmp_path / "c.md"
    src.write_text("```\nx → y and θ\n```\n", encoding="utf-8")
    r = run(None, [str(src)], outdir=str(tmp_path / "o"))
    assert r["status"] == "done"
