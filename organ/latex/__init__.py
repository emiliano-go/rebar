"""Deterministic document model -> LaTeX renderer with a compile gate.

Pipeline: source (markdown / text / CSV / OCR text) -> Document model
-> LaTeX source (render.py) -> pdflatex (compile.py). Output is only
reported as ok when pdflatex finishes with no errors in its log.
"""
from .model import Document, Heading, Paragraph, ListBlock, Table, CodeBlock, MathBlock, Rule, Quote
from .render import render_document
from .compile import compile_tex, CompileResult
from .parse import parse_markdown, parse_text, parse_csv

__all__ = [
    "Document", "Heading", "Paragraph", "ListBlock", "Table", "CodeBlock",
    "MathBlock", "Rule", "Quote", "render_document", "compile_tex",
    "CompileResult", "parse_markdown", "parse_text", "parse_csv",
]
