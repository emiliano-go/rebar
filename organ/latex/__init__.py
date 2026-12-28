"""LaTeX organ: documents, notes and scans -> compiled .tex (and .pdf).

Entry point for the big loop:  run(request, files) -> dict with status
"done" | "failed" | "missing", text, produced paths and compile_log.
See organ/latex/organ.py. Importing this package needs no torch and no PIL.
"""
from .model import Document, Heading, Paragraph, ListBlock, Table, CodeBlock, MathBlock, Rule, Quote, Lines
from .render import render_document
from .compile import compile_tex, CompileResult
from .parse import parse_markdown, parse_text, parse_csv
from .organ import run

__all__ = [
    "run", "Document", "Heading", "Paragraph", "ListBlock", "Table", "CodeBlock",
    "MathBlock", "Rule", "Quote", "Lines", "render_document", "compile_tex",
    "CompileResult", "parse_markdown", "parse_text", "parse_csv",
]
