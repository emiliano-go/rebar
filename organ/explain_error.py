"""The error recipe: a trace parsed into type, frames and a cited cause.

The error line and frame source lines are quoted verbatim; a local frame is
resolved against the workspace and shown with context; a targeted web lookup
of the exact error signature may add a cause or a fix, and both are copied
from the page that stated them. Nothing is inferred into a cause: when the
lookup returns nothing, the card says so in its trace instead of guessing.
"""
from __future__ import annotations

from core_py.voice_lines import say

import os
import re

try:
    from .explain_card import (
        Card, Row, Source, _ERR_CUES, _block, _choose_span, _display, _file_token, _lang,
        _lines, _read_text, _sentences, _web_rows)
except ImportError:  # flat: organ/ on sys.path
    from explain_card import (
        Card, Row, Source, _ERR_CUES, _block, _choose_span, _display, _file_token, _lang,
        _lines, _read_text, _sentences, _web_rows)


# ------------------------------------------------------------------ error recipe

_PY_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+?)\s*$')
_ERR_LINE = re.compile(
    r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt|Exit|Fault)?)\s*:\s*(.*)$")
_SIGNAL = re.compile(r"Program received signal (\w+), (.+)")
_C_FRAME = re.compile(r"^#(\d+)\s+0x[0-9a-f]+\s+in\s+(\w+)\s+\(.*?\)\s+at\s+([\w./-]+):(\d+)")
_C_ERROR = re.compile(r"^(.+?):(\d+)(?::(\d+))?:\s+(?:fatal )?error:\s+(.*)$")
_RUST_PANIC = re.compile(r"panicked at '?(.+?)'?,?\s+([\w./-]+):(\d+):(\d+)")


def _error_text(text, root):
    """The trace itself: the prompt, or a file the prompt names.

    A prompt that already carries the trace wins over any path inside it -
    a frame's own ``File "demo.py"`` is not a request to read demo.py - and
    a named file is used only when its content really is an error trace.
    """
    if _ERR_CUES.search(text):
        return str(text or ""), ""
    _token, path = _file_token(text, root)
    if path:
        body = _read_text(path)
        if _ERR_CUES.search(body):
            return body, path
    return str(text or ""), ""


def _parse_error(raw):
    lines = _lines(raw)
    frames = []
    for i, line in enumerate(lines):
        match = _PY_FRAME.match(line)
        if match:
            code = ""
            if i + 1 < len(lines) and lines[i + 1].startswith((" ", "\t")) \
                    and not _PY_FRAME.match(lines[i + 1]):
                code = lines[i + 1].strip()
            frames.append({"path": match.group(1), "line": int(match.group(2)),
                           "func": match.group(3).strip(), "code": code})
            continue
        match = _C_FRAME.match(line)
        if match:
            frames.append({"path": match.group(3), "line": int(match.group(4)),
                           "func": match.group(2), "code": line.strip()})
            continue
        match = _RUST_PANIC.search(line)
        if match:
            frames.append({"path": match.group(2), "line": int(match.group(3)),
                           "func": "", "code": line.strip()})
    error = ""
    for line in reversed(lines):
        if not line.strip():
            continue
        match = _ERR_LINE.match(line.strip())
        if match and (match.group(1).lower().endswith(
                ("error", "exception", "warning", "interrupt", "exit", "fault"))
                or "." in match.group(1) or match.group(1)[:1].isupper()):
            error = line.strip()
            break
        match = _C_ERROR.match(line.strip())
        if match:
            error = line.strip()
            break
        if _SIGNAL.search(line) or re.match(
                r"^[A-Z]\w*(?:Error|Exception|Interrupt|Exit)$", line.strip()):
            error = line.strip()
            break
    signal = ""
    match = _SIGNAL.search(raw)
    if match:
        signal = match.group(1)
        if not error:
            error = next((ln.strip() for ln in lines
                          if _SIGNAL.search(ln)), "")
    return {"frames": frames, "error": error, "signal": signal}


def _frame_snippet(frame, root):
    """(source, start_line, path) for a frame that resolves locally.

    Several windows around the frame line are plausible; spanselect picks
    the one that covers the frame's own source line and the most of its
    identifiers, and the selector's guarantee (a span of the source) is what
    keeps the fenced block copy-exact.
    """
    path = frame["path"]
    candidates = []
    if os.path.isabs(path):
        candidates.append(path)
    else:
        candidates.extend([os.path.join(root, path),
                           os.path.join(os.getcwd(), path)])
    local = next((c for c in candidates if os.path.isfile(c)), "")
    if not local:
        return "", 0, ""
    lines = _lines(_read_text(local))
    at = frame["line"]
    if not 1 <= at <= len(lines):
        return "", 0, ""
    source = "\n".join(lines)
    pool = []
    for lo in range(max(1, at - 3), at + 1):
        for hi in range(at, min(len(lines), at + 3) + 1):
            pool.append(("\n".join(lines[lo - 1:hi]), lo, hi))
    wanted = set(re.findall(r"[A-Za-z_]\w{2,}", frame.get("code") or ""))

    def score(span):
        hit = 1.0 if (frame.get("code") or "").strip() in span else 0.0
        words = set(re.findall(r"[A-Za-z_]\w{2,}", span))
        return hit + len(words & wanted) / max(1, len(wanted))

    chosen = _choose_span(source, [item[0] for item in pool], score)
    pick = next((item for item in pool if item[0] == chosen), pool[0])
    return pick[0], pick[1], os.path.abspath(local)


def _error_card(text, root=None):
    root = root or os.getcwd()
    raw, trace_path = _error_text(text, root)
    card = Card(title=say(None, "explain.explain_error"), kind="error")
    card.remember(raw)
    if trace_path:
        card.remember(_read_text(trace_path))
    parsed = _parse_error(raw)
    if not parsed["error"] and not parsed["frames"]:
        card.abstained = True
        card.reason = say(None, "explain.no_exception_line_or_stack_frame_was")
        card.trace["tried"] = [say(None, "explain.parsed_python_c_rust_and_signal_frames")]
        return card
    if parsed["error"]:
        line = parsed["error"]
        card.add(say(None, "explain.error"), [Row(line, Source(
            kind="file", label=trace_path or "trace",
            path=_display(trace_path, root) if trace_path else "trace",
            line=next((i for i, ln in enumerate(_lines(raw)) if ln.strip() == line), None)
            if trace_path else None))])
    if parsed["frames"]:
        rows = []
        for frame in parsed["frames"][:6]:
            snippet, start, local = _frame_snippet(frame, root)
            where = Source(kind="file", label=frame["path"],
                           path=_display(frame["path"], root)
                           if not local else _display(local, root),
                           line=frame["line"])
            if snippet:
                card.remember(snippet)
                rows.append(Row(snippet, where, block=True, lang=_lang(local)))
            elif frame["code"]:
                rows.append(Row(frame["code"], where))
            else:
                rows.append(Row("%s:%d in %s" % (frame["path"], frame["line"],
                                                frame["func"] or "?"), where))
        card.add(say(None, "explain.location"), rows)
    # a targeted lookup of the exact error signature, not the topic
    query = parsed["error"] or parsed["signal"]
    cause, fix = [], []
    if query:
        rows, reason = _web_rows(query, limit=3)
        for row in rows:
            snippet = row["snippet"]
            card.remember(snippet)
            src = Source(kind="web", label=row["title"], url=row["url"])
            for sentence in _sentences(snippet):
                low = sentence.lower()
                if any(cue in low for cue in (
                        "because", "caused", "occurs", "happens", "means",
                        "unsupported", "cannot", "can't", "undefined", "missing",
                        "expected", "requires", "instead")):
                    cause.append(Row(sentence, src))
                command = _command_in(sentence)
                if command:
                    fix.append(Row(command, src, block=False))
        if not rows and reason:
            card.trace["web"] = reason
    if cause:
        card.add(say(None, "explain.likely_cause_cited"), cause[:4])
    if fix:
        card.add(say(None, "explain.fix_command_copied_verbatim"), fix[:4])
    # the deepest local frame is the one that raised: quote it as the locus
    local = [(f, _frame_snippet(f, root)) for f in parsed["frames"]]
    local = [(f, s) for f, s in local if s[0]]
    if local:
        frame, (snippet, _start, _path) = local[-1]
        lines = _lines(snippet)
        focus = next((ln for ln in lines if ln.strip() == frame["code"].strip()),
                     lines[min(len(lines) - 1, 2)] if lines else "")
        if focus:
            card.add(say(None, "explain.where_it_raised"), [Row(focus.strip(), Source(
                kind="file", label=frame["path"],
                path=_display(_path, root), line=frame["line"]))])
    if not cause and not fix:
        card.trace["cause"] = "no cited cause or fix was retrieved"
    return card.finalize()


_COMMAND = re.compile(
    r"(?:^|\s)((?:\$ |sudo |pip3? |python3? -m |git |apt(?:-get)? |brew |npm |"
    r"cargo |docker |systemctl |export |tar |curl |wget |rg |grep )[^\n]{2,120})")


def _command_in(text):
    """A command copied out of a source line, or ""."""
    match = _COMMAND.search(text)
    if not match:
        return ""
    return match.group(1).strip().rstrip("`.,;:")

