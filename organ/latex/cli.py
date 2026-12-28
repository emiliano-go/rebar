"""Command line: python -m organ.latex.cli INPUT OUTDIR [--kind md|txt|csv]

Writes OUTDIR/<stem>.tex and, if it compiles, OUTDIR/<stem>.pdf. Prints a JSON
report. Exit status is 1 when the compile gate fails; no file is marked good
unless pdflatex accepted it."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

from .compile import compile_tex
from .metrics import cer, pdf_text
from .parse import parse_csv, parse_markdown, parse_text
from .render import plain_reference, render_document


def convert(src_text: str, kind: str, outdir: str, stem: str, title: str | None = None) -> dict:
    if kind == "md":
        doc = parse_markdown(src_text)
    elif kind == "txt":
        doc = parse_text(src_text)
    elif kind == "csv":
        doc = parse_csv(src_text)
    else:
        raise ValueError("kind must be md, txt or csv")
    if title and not doc.title:
        doc.title = title
    tex = render_document(doc)
    os.makedirs(outdir, exist_ok=True)
    res = compile_tex(tex, os.path.join(outdir, ".build"), stem)
    tex_out = os.path.join(outdir, stem + ".tex")
    with open(tex_out, "w", encoding="utf-8") as f:
        f.write(tex)
    report = {"tex": tex_out, "ok": res.ok, "errors": res.errors,
              "overfull": res.overfull, "max_overfull_pt": res.max_overfull_pt,
              "underfull": res.underfull, "missing_chars": res.missing_chars,
              "warnings": doc.warnings, "reference": plain_reference(doc)}
    if res.ok:
        pdf_out = os.path.join(outdir, stem + ".pdf")
        shutil.copy(res.pdf_path, pdf_out)
        report["pdf"] = pdf_out
        report["render_cer"] = round(cer(report["reference"], pdf_text(pdf_out)), 4)
    else:
        report["log_tail"] = res.log_tail
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("outdir")
    ap.add_argument("--kind", choices=["md", "txt", "csv"])
    ap.add_argument("--title")
    a = ap.parse_args(argv)
    kind = a.kind or {".md": "md", ".markdown": "md", ".csv": "csv"}.get(
        os.path.splitext(a.input)[1].lower(), "txt")
    with open(a.input, encoding="utf-8") as f:
        text = f.read()
    stem = os.path.splitext(os.path.basename(a.input))[0]
    rep = convert(text, kind, a.outdir, stem, a.title)
    rep.pop("reference", None)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
