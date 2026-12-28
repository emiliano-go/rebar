"""Document model -> LaTeX source. Deterministic; no model calls."""
from __future__ import annotations

import re
import textwrap
from typing import List, Sequence

from .escape import escape_text, flagged_to_latex, guard_line_start, inline_to_latex
from .model import (Document, Heading, Paragraph, ListBlock, Table, CodeBlock,
                    MathBlock, Rule, Quote, Lines)

PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage[expansion=false]{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{enumitem}
\usepackage{array}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\newcommand{\uncertain}[1]{\textcolor{red!70!black}{\underline{#1}}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em}
\setlength{\emergencystretch}{2em}
\linespread{1.08}
\setlist{itemsep=0.2em,topsep=0.4em}
\sloppy
"""

CODE_WIDTH = 88
_NUM = re.compile(r"^[+-]?(\d[\d,]*)(\.\d+)?%?$")


def _is_numeric(cells: Sequence[str]) -> bool:
    vals = [c.strip() for c in cells if c.strip()]
    return bool(vals) and all(_NUM.match(v) for v in vals)


def _table(t: Table) -> str:
    ncol = max([len(t.header)] + [len(r) for r in t.rows]) if (t.header or t.rows) else 0
    if ncol == 0:
        return ""
    header = list(t.header) + [""] * (ncol - len(t.header))
    has_header = any(h.strip() for h in header)
    rows = [list(r) + [""] * (ncol - len(r)) for r in t.rows]
    cols = []
    for j in range(ncol):
        col_cells = [r[j] for r in rows]
        if _is_numeric(col_cells):
            cols.append("r")
        else:
            longest = max([len(header[j])] + [len(c) for c in col_cells])
            # Long text columns wrap within an even share of the line, so the
            # table never overflows the text width.
            if longest > 28:
                cols.append(r"p{\dimexpr(\linewidth-%d\tabcolsep)/%d\relax}" % (2 * ncol, ncol))
            else:
                cols.append("l")
    total_chars = sum(max(len(c) for c in [header[j]] + [r[j] for r in rows]) for j in range(ncol))
    spec = "".join(cols)
    head = " & ".join(r"\textbf{" + inline_to_latex(h) + "}" if h else "" for h in header)
    body = [" & ".join(guard_line_start(inline_to_latex(c)) for c in r) + r" \\" for r in rows]
    top = [r"\toprule"] + ([head + r" \\", r"\midrule"] if has_header else [])
    # The size command sits inside a group around the whole environment. A
    # size command between \begin{longtable} and \toprule is a TeX error.
    size = r"\small" if total_chars > 110 else ""
    if len(rows) > 40:
        inner = top + ([r"\endhead"] if has_header else []) + body + [r"\bottomrule"]
        table = (r"\begin{longtable}{" + spec + "}\n" + "\n".join(inner) + "\n"
                 + r"\end{longtable}")
        if size:
            table = "{" + size + "\n" + table + "\n}"
    else:
        inner = top + body + [r"\bottomrule"]
        table = (r"\begin{center}" + "\n"
                 + ("{" + size + "\n" if size else "")
                 + r"\begin{tabular}{" + spec + "}\n" + "\n".join(inner) + "\n"
                 + r"\end{tabular}"
                 + ("\n}" if size else "") + "\n"
                 + r"\end{center}")
    if t.caption:
        table = r"\par\medskip\noindent\textit{" + inline_to_latex(t.caption) + "}\n" + table
    return table


def _code_lines(text: str) -> List[str]:
    """Code lines wrapped to CODE_WIDTH. Continuation rows are indented so a
    wrapped line still reads as one source line."""
    out: List[str] = []
    for ln in text.rstrip("\n").replace("\t", "    ").split("\n"):
        if len(ln) <= CODE_WIDTH:
            out.append(ln)
        else:
            out.extend(textwrap.wrap(ln, CODE_WIDTH, break_long_words=True,
                                     break_on_hyphens=False, subsequent_indent="    "))
    return out


def _verbatim(text: str) -> str:
    lines = _code_lines(text)
    body = "\n".join(lines)
    # verbatim passes characters through untouched, so a non-ASCII character
    # that the font lacks would be a missing glyph. Those blocks go through the
    # escaper instead, which maps known symbols to TeX commands.
    if body.isascii() and r"\end{verbatim}" not in body:
        return "{\\small\\begin{verbatim}\n" + body + "\n\\end{verbatim}}"
    # verbatim cannot contain its own end marker, so these lines are set as
    # escaped tt rows instead. The characters are unchanged.
    rows = [escape_text(l) for l in lines]
    return "{\\small\\ttfamily\\raggedright\n" + " \\\\\n".join(rows) + "\n}"


def render_block(b) -> str:
    if isinstance(b, Heading):
        cmd = ["section", "subsection", "subsubsection", "paragraph"][max(1, min(b.level, 4)) - 1]
        return "\\" + cmd + "*{" + inline_to_latex(b.text) + "}"
    if isinstance(b, Paragraph):
        return inline_to_latex(b.text)
    if isinstance(b, Lines):
        return "\\raggedright\n" + " \\\\\n".join(guard_line_start(flagged_to_latex(l)) for l in b.lines if l.strip())
    if isinstance(b, ListBlock):
        env = "enumerate" if b.ordered else "itemize"
        # "{}" keeps a leading [ from being read as an optional \item argument.
        items = "\n".join("  \\item{} " + inline_to_latex(i) for i in b.items)
        return "\\begin{" + env + "}\n" + items + "\n\\end{" + env + "}"
    if isinstance(b, Table):
        return _table(b)
    if isinstance(b, CodeBlock):
        return _verbatim(b.text)
    if isinstance(b, MathBlock):
        if b.raw:
            return b.tex.strip()
        return "\\[\n" + b.tex.strip() + "\n\\]"
    if isinstance(b, Rule):
        return "\\noindent\\rule{\\linewidth}{0.4pt}"
    if isinstance(b, Quote):
        return "\\begin{quote}\n" + inline_to_latex(b.text) + "\n\\end{quote}"
    raise TypeError(f"unknown block {type(b).__name__}")


def render_document(doc: Document) -> str:
    head = [PREAMBLE]
    if doc.title:
        head.append("\\title{" + inline_to_latex(doc.title) + "}")
    if doc.author:
        head.append("\\author{" + inline_to_latex(doc.author) + "}")
    head.append("\\date{}")
    body: List[str] = []
    if doc.title:
        body.append("\\maketitle")
    for b in doc.blocks:
        body.append(render_block(b))
    return "".join(head) + "\n\\begin{document}\n" + "\n\n".join(body) + "\n\\end{document}\n"


def plain_reference(doc: Document) -> str:
    """Plain text the renderer is supposed to show, used as the fidelity reference."""
    from .escape import plain_text
    parts: List[str] = []
    if doc.title:
        parts.append(doc.title)
    if doc.author:
        parts.append(doc.author)
    for b in doc.blocks:
        if isinstance(b, (Heading, Paragraph, Quote)):
            parts.append(plain_text(b.text))
        elif isinstance(b, ListBlock):
            parts.extend(plain_text(i) for i in b.items)
        elif isinstance(b, Table):
            parts.append(" ".join(b.header))
            parts.extend(" ".join(r) for r in b.rows)
        elif isinstance(b, CodeBlock):
            parts.append(b.text)
        elif isinstance(b, MathBlock):
            parts.append(b.tex)
        elif isinstance(b, Lines):
            parts.extend(plain_text(l) for l in b.lines)
    return "\n".join(p for p in parts if p)
