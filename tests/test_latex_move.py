import shutil

import pytest

import api_big_loop
from organ.latex import turn
from organ.latex.compile import compile_tex

needs_tex = pytest.mark.skipif(not (shutil.which("pdflatex") and shutil.which("bwrap")), reason="needs TeX and bwrap")


class Ctl:
    def __init__(self, data):
        self.data = data

    def _strip_polite_wrapper(self, text):
        return text


def run_move(tmp_path, text):
    req = {"messages": [{"role": "user", "content": text}]}
    move = next(m for m in api_big_loop.moves(req, Ctl(tmp_path), "u", None) if m.name == "latex")
    return move.run(text, None)


def test_a_question_about_latex_is_not_ours(tmp_path):
    assert turn.body("How do I write a fraction in LaTeX?") is None
    assert run_move(tmp_path, "How do I write a fraction in LaTeX?") is None
    assert run_move(tmp_path, "What is 12 times 8?") is None


def test_the_asking_line_is_not_typeset():
    assert turn.body("Convert this to LaTeX:\n# Title\n\n$x^2$") == "# Title\n\n$x^2$"


@needs_tex
def test_source_in_the_message_becomes_working_files(tmp_path):
    got = run_move(tmp_path, "Make this LaTeX:\n# Notes\n\nThe area is $\\pi r^2$.")
    assert got.status == "done" and ".pdf" in got.text and "\\documentclass" in got.text


@needs_tex
def test_tex_cannot_read_the_servers_files(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRETWORD")
    doc = "\\documentclass{article}\\begin{document}\\input{%s}\\end{document}" % secret
    assert not compile_tex(doc, str(tmp_path / "build")).ok
