"""Source parsers: markdown, plain text, CSV -> Document. Deterministic."""
from __future__ import annotations

import csv
import io
import re
import unicodedata
from typing import List

from .model import (Document, Heading, Paragraph, ListBlock, Table, CodeBlock,
                    MathBlock, Rule, Quote)

_UL = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_H = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^```\s*([\w-]*)\s*$")
_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _split_row(line: str) -> List[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def parse_markdown(text: str) -> Document:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\t", "    ")
    lines = text.split("\n")
    doc = Document()
    i = 0
    para: List[str] = []

    def flush():
        if para:
            doc.blocks.append(Paragraph(" ".join(s.strip() for s in para)))
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            flush(); i += 1; continue
        m = _FENCE.match(stripped)
        if m:
            flush()
            lang = m.group(1).lower()
            i += 1
            body = []
            while i < len(lines) and not _FENCE.match(lines[i].strip()):
                body.append(lines[i]); i += 1
            if i >= len(lines):
                doc.warnings.append("unclosed code fence; block kept to end of file")
            i += 1
            if lang in ("math", "latex", "tex"):
                doc.blocks.append(MathBlock("\n".join(body)))
            else:
                doc.blocks.append(CodeBlock("\n".join(body)))
            continue
        if stripped == "$$":
            flush()
            i += 1
            body = []
            while i < len(lines) and lines[i].strip() != "$$":
                body.append(lines[i]); i += 1
            if i >= len(lines):
                doc.warnings.append("unclosed $$ display math")
            i += 1
            doc.blocks.append(MathBlock("\n".join(body)))
            continue
        if re.match(r"^(\*\s*){3,}$|^(-\s*){3,}$|^(_\s*){3,}$", stripped):
            flush(); doc.blocks.append(Rule()); i += 1; continue
        h = _H.match(stripped)
        if h:
            flush()
            doc.blocks.append(Heading(min(len(h.group(1)), 4), h.group(2)))
            i += 1; continue
        if stripped.startswith("|") and i + 1 < len(lines) and _SEP.match(lines[i + 1].strip()):
            flush()
            header = _split_row(stripped)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i])); i += 1
            doc.blocks.append(Table(header, rows))
            continue
        if stripped.startswith(">"):
            flush()
            q = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q.append(lines[i].strip()[1:].strip()); i += 1
            doc.blocks.append(Quote(" ".join(q)))
            continue
        um, om = _UL.match(line), _OL.match(line)
        if um or om:
            flush()
            ordered = om is not None
            pat = _OL if ordered else _UL
            items = []
            while i < len(lines):
                mm = pat.match(lines[i])
                if mm:
                    items.append(mm.group(1).strip()); i += 1
                elif lines[i].strip() and lines[i].startswith(" ") and items:
                    items[-1] += " " + lines[i].strip(); i += 1
                else:
                    break
            doc.blocks.append(ListBlock(ordered, items))
            continue
        para.append(line); i += 1
    flush()
    return doc


def parse_text(text: str) -> Document:
    """Plain text: blank-line separated paragraphs; a line that looks like a
    heading (short, no final period, title case or ALL CAPS, followed by a
    blank line) becomes a section heading."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n")
    doc = Document()
    chunks = [c for c in re.split(r"\n\s*\n", text) if c.strip()]
    for chunk in chunks:
        lines = [l.rstrip() for l in chunk.split("\n") if l.strip()]
        if len(lines) == 1 and len(lines[0]) <= 60 and not lines[0].endswith((".", ",", ";", ":")) \
                and (lines[0].isupper() or lines[0].istitle()) and len(lines[0].split()) <= 8:
            doc.blocks.append(Heading(2, lines[0].strip()))
        else:
            doc.blocks.append(Paragraph(" ".join(l.strip() for l in lines)))
    return doc


def parse_csv(text: str, caption: str | None = None) -> Document:
    text = unicodedata.normalize("NFKC", text)
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    doc = Document()
    if rows:
        header, body = rows[0], rows[1:]
        doc.blocks.append(Table(header, body, caption))
    return doc
