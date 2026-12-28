"""Compile gate. pdflatex is run twice (nonstopmode, halt-on-error); the log
is parsed for errors and spacing warnings. `ok` is True only when pdflatex
exits 0, produced a PDF, and the log has no `!` errors or missing characters."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional

PDFLATEX = shutil.which("pdflatex") or "/usr/bin/pdflatex"
_OVER = re.compile(r"Overfull \\hbox \(([\d.]+)pt too wide\)")
_UNDER = re.compile(r"Underfull \\hbox")
_MISSING = re.compile(r"Missing character|Unicode character")


@dataclass
class CompileResult:
    ok: bool
    pdf_path: Optional[str]
    errors: List[str] = field(default_factory=list)
    overfull: int = 0
    max_overfull_pt: float = 0.0
    underfull: int = 0
    missing_chars: int = 0
    log_tail: str = ""


def compile_tex(tex: str, workdir: str, name: str = "doc", passes: int = 2) -> CompileResult:
    os.makedirs(workdir, exist_ok=True)
    tex_path = os.path.join(workdir, name + ".tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex)
    log_text = ""
    rc = 0
    for _ in range(passes):
        p = subprocess.run(
            [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
             "-no-shell-escape", name + ".tex"],
            cwd=workdir, capture_output=True, text=True, timeout=180,
        )
        rc = p.returncode
        log_text = p.stdout
        if rc != 0:
            break
    log_path = os.path.join(workdir, name + ".log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log_text)
    errors = [l for l in log_text.splitlines()
              if l.startswith("!") or "Error:" in l or re.match(r"^\S+\.tex:\d+: ", l)]
    overfull = [float(m.group(1)) for m in _OVER.finditer(log_text)]
    missing = len(_MISSING.findall(log_text))
    pdf = os.path.join(workdir, name + ".pdf")
    has_pdf = os.path.exists(pdf)
    ok = rc == 0 and has_pdf and not errors and missing == 0
    return CompileResult(
        ok=ok,
        pdf_path=pdf if ok else None,
        errors=errors[:20],
        overfull=len(overfull),
        max_overfull_pt=max(overfull) if overfull else 0.0,
        underfull=len(_UNDER.findall(log_text)),
        missing_chars=missing,
        log_tail="\n".join(log_text.splitlines()[-25:]),
    )
