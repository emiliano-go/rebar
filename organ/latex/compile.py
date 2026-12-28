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
LUALATEX = shutil.which("lualatex") or "/usr/bin/lualatex"
# pdfTeX cannot typeset characters outside its font encodings. LuaLaTeX reads
# UTF-8 directly, so a source that pdfTeX rejects for Unicode is rebuilt with it.
_UNICODE_FAIL = re.compile(r"Unicode character|not set up for use with LaTeX")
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


BWRAP = shutil.which("bwrap")


def _jailed(workdir: str, texinputs: Optional[str]) -> List[str]:
    """TeX can read files and LuaTeX can run code, and the source is the user's: the engine sees
    the TeX installation, the build directory and the source's own directory, and no network."""
    if not BWRAP:
        raise RuntimeError("bubblewrap (bwrap) is needed to compile LaTeX safely")
    jail = [BWRAP, "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for path in ("/etc/texmf", "/etc/fonts", "/var/lib/texmf"):
        jail += ["--ro-bind-try", path, path]
    if texinputs:
        jail += ["--ro-bind", os.path.abspath(texinputs), os.path.abspath(texinputs)]
    work = os.path.abspath(workdir)
    return jail + ["--bind", work, work, "--chdir", work]


def _run_engine(engine: str, workdir: str, env: dict, passes: int, texinputs: Optional[str] = None):
    """Run the engine `passes` times. Returns (returncode, log text)."""
    rc, log = 0, ""
    log_path = os.path.join(workdir, JOBNAME + ".log")
    try:
        for _ in range(passes):
            p = subprocess.run(
                [*_jailed(workdir, texinputs), engine, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
                 "-no-shell-escape", "-jobname=" + JOBNAME, JOBNAME + ".tex"],
                cwd=workdir, capture_output=True, timeout=TIMEOUT_S, env=env,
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
    except (OSError, RuntimeError) as e:
        log += "\n[%s could not run: %s]" % (engine, e)
        rc = 1
    return rc, log


def _error_lines(log: str) -> List[str]:
    return [l for l in log.splitlines()
            if l.startswith("!") or re.match(r"^\S+\.tex:\d+: ", l)]


def compile_tex(tex: str, build_root: str, name: str = "doc", passes: int = 2,
                texinputs: Optional[str] = None) -> CompileResult:
    """Compile tex in a fresh directory under build_root. The pdf_path (only
    when ok) is inside that directory; callers copy what they keep. `name` is
    unused: the jobname is always JOBNAME, so odd file names cannot break it."""
    os.makedirs(build_root, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="build-", dir=build_root)
    with open(os.path.join(workdir, JOBNAME + ".tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    env = {"PATH": "/usr/bin", "HOME": "/tmp", "TEXMFVAR": "/tmp/texmf-var"}   # none of ours
    if texinputs:
        # Trailing separator keeps TeX's default search path after the source dir.
        env["TEXINPUTS"] = os.path.abspath(texinputs) + os.pathsep
    engine = PDFLATEX
    rc, log = _run_engine(engine, workdir, env, passes, texinputs)
    if rc != 0 and _UNICODE_FAIL.search(log) and os.path.exists(LUALATEX):
        for f in os.listdir(workdir):
            if f.startswith(JOBNAME + ".") and not f.endswith(".tex"):
                os.remove(os.path.join(workdir, f))
        rc, log = _run_engine(LUALATEX, workdir, env, passes, texinputs)
        log = "[engine: lualatex after pdfTeX Unicode failure]\n" + log
    pdf = os.path.join(workdir, JOBNAME + ".pdf")
    log_path = os.path.join(workdir, JOBNAME + ".log")
    errors = _error_lines(log)
    if rc != 0 and not errors:
        errors = ["TeX exited with status %d" % rc]
    overfull = [float(m.group(1)) for m in _OVER.finditer(log)]
    missing = len(_MISSING.findall(log))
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
