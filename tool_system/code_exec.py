"""code_exec: bounded runners, diagnostics and patch application.

The code lane could parse Python and check a little JavaScript; it could
not *run* anything but pytest, and a patch was only ever applied by the
scaffold path. This module gives every language in code_lang the same two
verbs, honestly bounded:

  run     compile and execute a snippet in a scratch directory with a
          timeout, then report stdout/stderr/exit and the diagnostics the
          toolchain itself printed (parsed by code_lang.parse_errors).
  patch   apply SEARCH/REPLACE blocks or a unified diff to a source text,
          then re-parse the result so a patch that breaks the file is
          reported instead of trusted.

No network, no writes outside the scratch directory, and 'na' when the
toolchain is not installed - the same contract as the gate ladder.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import code_lang

_PYTHON = sys.executable or "python3"

#: ext, optional compile step, run step, and the binaries they need.
_SPEC = {
    "python": {"ext": ".py", "bins": [_PYTHON],
               "run": ["{python}", "{src}"]},
    "javascript": {"ext": ".js", "bins": ["node"],
                   "run": ["node", "{src}"]},
    "typescript": {"ext": ".ts", "bins": ["esbuild", "node"],
                   "compile": ["esbuild", "{src}", "--format=cjs",
                               "--outfile={out_js}"],
                   "run": ["node", "{out_js}"]},
    "rust": {"ext": ".rs", "bins": ["rustc"],
             "compile": ["rustc", "--edition", "2021", "-o", "{bin}",
                         "{src}"],
             "run": ["{bin}"]},
    "go": {"ext": ".go", "bins": ["go"], "run": ["go", "run", "{src}"]},
    "c": {"ext": ".c", "bins": ["gcc"],
          "compile": ["gcc", "-O0", "-o", "{bin}", "{src}", "-lm"],
          "run": ["{bin}"]},
    "cpp": {"ext": ".cpp", "bins": ["g++"],
            "compile": ["g++", "-O0", "-o", "{bin}", "{src}"],
            "run": ["{bin}"]},
    "java": {"ext": ".java", "name": "{type}.java",
             "bins": ["javac", "java"],
             "compile": ["javac", "-d", "{dir}", "{src}"],
             "run": ["java", "-cp", "{dir}", "{type}"]},
    "shell": {"ext": ".sh", "bins": ["bash"], "run": ["bash", "{src}"]},
    "sql": {"ext": ".sql", "bins": ["sqlite3"],
            "run": ["sqlite3", "-bail", ":memory:"], "stdin": ".read {src}\n"},
}


def _tool(token):
    if os.path.isabs(token):
        return token if os.path.exists(token) else None
    return shutil.which(token)


def _missing(spec):
    return [b for b in spec.get("bins", []) if _tool(b) is None]


def _fill(cmd, env):
    return [part.format(**env) if "{" in part else part for part in cmd]


def _java_type(code):
    m = re.search(r"\bpublic\s+(?:final\s+|abstract\s+)?"
                  r"(?:class|interface|enum|record)\s+(\w+)", code)
    if m:
        return m.group(1)
    m = re.search(r"\b(?:class|interface|enum|record)\s+(\w+)", code)
    return m.group(1) if m else "Main"


def _child_env(td):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONSTARTUP", None)
    env["TMPDIR"] = td
    env["GO111MODULE"] = "off"
    return env


def _exec(argv, td, timeout, stdin="", env=None):
    try:
        proc = subprocess.run(argv, cwd=td, env=env,
                              input=stdin.encode("utf-8"),
                              capture_output=True, timeout=timeout)
        return (proc.returncode,
                proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"), False)
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace")
        err = (exc.stderr or b"").decode("utf-8", "replace")
        return 124, out, err + "\ntimeout after %ss" % timeout, True
    except (OSError, ValueError) as exc:
        return 127, "", str(exc)[:200], False


def _exit_text(rc):
    return ("signal %d" % -rc) if rc < 0 else str(rc)


def run(code, target="", timeout=15, stdin=""):
    """Compile and run `code` as `target`; bounded by `timeout` seconds.

    Returns {'lang', 'status' ('ok'/'error'/'na'/'timeout'), 'phase',
    'exit', 'stdout', 'stderr', 'errors', 'timed_out', 'elapsed_ms'}.
    'na' names the missing toolchain instead of pretending to run.
    """
    started = time.time()
    lang = (code_lang.lang_of(target) if target
            else code_lang.detect("", code)["lang"])
    out = {"lang": lang, "status": "na", "phase": "none", "exit": None,
           "stdout": "", "stderr": "", "errors": [], "timed_out": False,
           "elapsed_ms": 0.0}
    spec = _SPEC.get(lang)
    if spec is None:
        out.update(reason="not_runnable",
                   detail="no runner for %s" % lang)
        return out
    missing = _missing(spec)
    if missing:
        out.update(reason="no_tool",
                   detail="missing: " + ", ".join(missing))
        return out
    with tempfile.TemporaryDirectory(prefix="rebar_run_") as td:
        env = _child_env(td)
        src = os.path.join(td, spec.get("name", "snippet{ext}").format(
            ext=spec["ext"], type=_java_type(code)))
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(code)
        place = {"src": src, "dir": td, "bin": os.path.join(td, "prog"),
                 "out_js": os.path.join(td, "out.js"),
                 "type": _java_type(code), "python": _PYTHON}
        if spec.get("compile"):
            rc, sout, serr, timed = _exec(_fill(spec["compile"], place), td,
                                         timeout, env=env)
            if timed or rc != 0:
                out.update(
                    status="timeout" if timed else "error",
                    phase="compile", exit=_exit_text(rc),
                    stdout=sout, stderr=serr, timed_out=timed,
                    errors=code_lang.parse_errors(lang, sout + serr))
                out["elapsed_ms"] = round(
                    (time.time() - started) * 1000, 2)
                return out
        feed = spec.get("stdin", "").format(src=src) if spec.get("stdin") \
            else stdin
        rc, sout, serr, timed = _exec(_fill(spec["run"], place), td,
                                     timeout, stdin=feed, env=env)
        status = ("timeout" if timed else "ok" if rc == 0 else "error")
        errors = (code_lang.parse_errors(lang, sout + serr)
                  if status != "ok" else [])
        if status == "error" and not errors and (sout or serr):
            tail = (serr or sout).strip().splitlines()[-1]
            errors = [code_lang._err(0, tail)]
        out.update(status=status, phase="run", exit=_exit_text(rc),
                   stdout=sout, stderr=serr, timed_out=timed,
                   errors=errors)
    out["elapsed_ms"] = round((time.time() - started) * 1000, 2)
    return out


# ---------- patching ----------

_SEARCH = re.compile(
    r"^<{5,9}\s*SEARCH\s*$\n([\s\S]*?)^={5,9}\s*$\n([\s\S]*?)"
    r"^>{5,9}\s*REPLACE\s*$", re.M)


def apply_search_replace(text, blocks, replace_all=False):
    """Apply SEARCH/REPLACE blocks in order.

    Returns {'ok', 'text', 'applied', 'rejected', 'errors'}. A block whose
    SEARCH is absent, or matches more than once, is rejected and reported -
    never applied to a guess.
    """
    errors, applied, rejected = [], 0, 0
    for m in _SEARCH.finditer(blocks):
        old, new = m.group(1), m.group(2)
        if not old.strip():
            errors.append("empty SEARCH block")
            rejected += 1
            continue
        count = text.count(old)
        if count == 0 and old.endswith("\n") \
                and text.count(old[:-1]):
            old = old[:-1]
            count = text.count(old)
        if count == 0:
            errors.append("SEARCH not found: %r"
                          % old.strip().splitlines()[0][:80])
            rejected += 1
        elif count > 1 and not replace_all:
            errors.append("SEARCH is ambiguous (%d matches): %r"
                          % (count, old.strip().splitlines()[0][:80]))
            rejected += 1
        else:
            text = text.replace(old, new) if replace_all \
                else text.replace(old, new, 1)
            applied += 1
    return {"ok": rejected == 0 and applied > 0, "text": text,
            "applied": applied, "rejected": rejected, "errors": errors}


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)


def _hunks(diff):
    hunks, cur = [], None
    for raw in diff.splitlines():
        if _HUNK.match(raw):
            cur = {"old": [], "new": [], "start": int(
                _HUNK.match(raw).group(1))}
            hunks.append(cur)
            continue
        if cur is None or raw.startswith(("--- ", "+++ ")):
            continue
        tag, body = (raw[:1], raw[1:]) if raw else (" ", "")
        if tag == " ":
            cur["old"].append(body)
            cur["new"].append(body)
        elif tag == "-":
            cur["old"].append(body)
        elif tag == "+":
            cur["new"].append(body)
    return hunks


def _find(lines, block, start):
    if not block:
        return start
    for i in range(start, len(lines) - len(block) + 1):
        if lines[i:i + len(block)] == block:
            return i
    return -1


def apply_unified(text, diff):
    """Apply a unified diff to one file's text, in hunk order.

    Returns the same shape as apply_search_replace. Context must match
    exactly; a hunk that does not is rejected and the text is left as it
    was before that hunk.
    """
    trailing = text.endswith("\n")
    lines = text.splitlines()
    errors, applied, rejected, cursor = [], 0, 0, 0
    for hunk in _hunks(diff):
        idx = _find(lines, hunk["old"], cursor)
        if idx < 0:
            errors.append("hunk at line %d does not match"
                          % hunk["start"])
            rejected += 1
            continue
        lines[idx:idx + len(hunk["old"])] = hunk["new"]
        cursor = idx + len(hunk["new"])
        applied += 1
    out = "\n".join(lines) + ("\n" if trailing else "")
    return {"ok": rejected == 0 and applied > 0, "text": out,
            "applied": applied, "rejected": rejected, "errors": errors}


def patch(code, patch_text, target=""):
    """Apply a patch to `code` and re-parse the result.

    Accepts SEARCH/REPLACE blocks or a unified diff. Returns the apply
    result plus 'lang' and 'parse' (True/False/'na') for the patched text,
    so a syntactically broken patch is visible in the same call.
    """
    if _SEARCH.search(patch_text or ""):
        res = apply_search_replace(code, patch_text)
    elif _HUNK.search(patch_text or ""):
        res = apply_unified(code, patch_text)
    else:
        return {"ok": False, "applied": 0, "rejected": 0, "text": code,
                "errors": ["no SEARCH/REPLACE block and no diff hunk"],
                "lang": code_lang.lang_of(target), "parse": "na"}
    chk = code_lang.check(res["text"], target or "")
    res["lang"] = chk["lang"]
    res["parse"] = chk["parse"]
    res["parse_errors"] = chk["errors"][:5]
    if chk["parse"] is False:
        res["ok"] = False
    return res
