"""Compile gate. pdflatex runs twice in a fresh build directory with a fixed
jobname, nonstopmode and halt-on-error. The real .log file written by TeX is
the source of truth. `ok` is True only when pdflatex exits 0, produced a PDF,
and the log has no error lines and no missing-glyph warnings."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional

PDFLATEX = shutil.which("pdflatex") or "/usr/bin/pdflatex"
JOBNAME = "doc"
TIMEOUT_S = 120
_OVER = re.compile(r"Overfull \\hbox \(([\d.]+)pt too wide\)")
_UNDER = re.compile(r"Underfull \\hbox")
_MISSING = re.compile(r"Missing character|Unicode character|not set up for use with LaTeX")


@dataclass
class CompileResult:
    ok: bool
    pdf_path: Optional[str]
    errors: List[str] = field(default_factory=list)
    overfull: int = 0
    max_overfull_pt: float = 0.0
    underfull: int = 0
    missing_chars: int = 0
    log: str = ""
    log_path: Optional[str] = None
    log_tail: str = ""


def _error_lines(log: str) -> List[str]:
    return [l for l in log.splitlines()
            if l.startswith("!") or re.match(r"^\S+\.tex:\d+: ", l)]


def compile_tex(tex: str, build_root: str, name: str = "doc", passes: int = 2) -> CompileResult:
    """Compile tex in a fresh directory under build_root. The pdf_path (only
    when ok) is inside that directory; callers copy what they keep. `name` is
    unused: the jobname is always JOBNAME, so odd file names cannot break it."""
    os.makedirs(build_root, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="build-", dir=build_root)
    with open(os.path.join(workdir, JOBNAME + ".tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    rc = 0
    log = ""
    log_path = os.path.join(workdir, JOBNAME + ".log")
    try:
        for _ in range(passes):
            p = subprocess.run(
                [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
                 "-no-shell-escape", "-jobname=" + JOBNAME, JOBNAME + ".tex"],
                cwd=workdir, capture_output=True, timeout=TIMEOUT_S,
            )
            rc = p.returncode
            if os.path.exists(log_path):
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    log = f.read()
            else:
                log = p.stdout.decode("utf-8", "replace")
            if rc != 0:
                break
    except subprocess.TimeoutExpired:
        log += "\n[compile timed out after %ds]" % TIMEOUT_S
        rc = 1
    except OSError as e:
        log += "\n[pdflatex could not run: %s]" % e
        rc = 1
    errors = _error_lines(log)
    if rc != 0 and not errors:
        errors = ["pdflatex exited with status %d" % rc]
    overfull = [float(m.group(1)) for m in _OVER.finditer(log)]
    missing = len(_MISSING.findall(log))
    pdf = os.path.join(workdir, JOBNAME + ".pdf")
    ok = rc == 0 and os.path.exists(pdf) and not errors and missing == 0
    return CompileResult(
        ok=ok,
        pdf_path=pdf if ok else None,
        errors=errors[:20],
        overfull=len(overfull),
        max_overfull_pt=max(overfull) if overfull else 0.0,
        underfull=len(_UNDER.findall(log)),
        missing_chars=missing,
        log=log,
        log_path=log_path if os.path.exists(log_path) else None,
        log_tail="\n".join(log.splitlines()[-25:]),
    )
