"""Front-door payload detachment: typed request slots + a short routing view.

A request that pastes 32 KB of article, stack trace, diff or code is not a
32 KB command.  The command is the sentence around the paste, and the paste
is an argument: it must reach the tool that consumes it byte-for-byte, but it
must not decide which tool that is, and it must not be handed to a decoder
whose window is 120 text bytes.

`detach(text)` splits one request into

  * a ``Payload`` that keeps every detached span exactly as written - the
    original substring, its character and UTF-8 byte offsets, its line range
    and a sha256 of its bytes - in typed slots (``urls``, ``paths``,
    ``code_blocks``, ``error_trace``, ``pasted_text``), and
  * ``Payload.routing_text``: the request with detached spans replaced by
    short canonical placeholders (``<URL_1>``, ``<CODE_1>``, ``<TEXT_1>``),
    kept within the routing budget (120 bytes by default).

A request that already fits the budget keeps its routing text unchanged: the
typed slots are still filled for the tools, but the router and decoder read
the real words.  Detachment engages exactly when the request would not fit.

Losslessness is a structural property, not a promise: spans never overlap,
they are ordered by offset, and ``payload.reattach(payload.routing_text)``
returns the original request exactly.  Placeholders are numbered past any
literal placeholder-looking text already present in the request.

Nothing here reads a gold label or a tool name: detection is by shape
(scheme, fence, traceback frame, path separator, size), so the same rules
apply to any registry.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import bisect
import hashlib
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Sequence, Tuple

# A routing view stays short: it carries the command with pasted payload
# detached, so a router reads the request instead of a 32 KB paste.
MAX_ROUTING_BYTES = 120

URL = "url"
PATH = "path"
CODE = "code"
TRACE = "error_trace"
TEXT = "pasted_text"

KINDS = (URL, PATH, CODE, TRACE, TEXT)

_TAG = {URL: "URL", PATH: "PATH", CODE: "CODE", TRACE: "TRACE", TEXT: "TEXT"}

PLACEHOLDER_RE = re.compile(r"<(URL|PATH|CODE|TRACE|TEXT)_(\d+)>", re.IGNORECASE)

# Shortest span worth a placeholder (the placeholder itself costs bytes).
_MIN_SPAN = {URL: 8, PATH: 5, CODE: 0, TRACE: 0, TEXT: 8}

# A remaining run must look pasted before it is detached as pasted_text: a
# 150-byte sentence with no typed span is a long command, not a payload.
_PASTE_MIN_BYTES = 200
_PASTE_MIN_LINES = 3
_PASTE_MIN_MULTILINE = 120

_UTF8 = "surrogatepass"  # a lone surrogate must never raise; it is 3 bytes


def utf8_len(text: str) -> int:
    """UTF-8 byte length that never raises on malformed (surrogate) text."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return len(text.encode("utf-8", _UTF8))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", _UTF8)).hexdigest()


# ---------------------------------------------------------------------------
# Detectors.  Each yields (kind, start, end) character spans of the original.
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"\b(?:https?|ftp)://[^\s<>\"'`]+", re.IGNORECASE)
_URL_TRAIL = ".,;:!?'\""


def _trim_url(url: str) -> str:
    """Drop sentence punctuation glued to a URL, keep balanced brackets."""
    while url:
        last = url[-1]
        if last in _URL_TRAIL:
            url = url[:-1]
            continue
        if last == ")" and url.count("(") < url.count(")"):
            url = url[:-1]
            continue
        if last == "]" and url.count("[") < url.count("]"):
            url = url[:-1]
            continue
        if last == "}" and url.count("{") < url.count("}"):
            url = url[:-1]
            continue
        break
    return url


def _urls(text: str) -> Iterator[Tuple[str, int, int]]:
    for m in _URL_RE.finditer(text):
        raw = _trim_url(m.group(0))
        if len(raw) >= _MIN_SPAN[URL]:
            yield (URL, m.start(), m.start() + len(raw))


_PATH_RE = re.compile(
    r"(?<![\w.@%+-])(?:[A-Za-z]:\\[^\s<>\"'`|]+"
    r"|(?:~|\.{1,2})?/[A-Za-z0-9_.@%+-]+(?:/[A-Za-z0-9_.@%+-]+)*"
    r"|[A-Za-z0-9_.@%+-]+(?:/[A-Za-z0-9_.@%+-]+)+)")
_PATH_EDGE = ".,;:!?'\")]}>"


def _paths(text: str) -> Iterator[Tuple[str, int, int]]:
    for m in _PATH_RE.finditer(text):
        raw = m.group(0)
        # A single slash ("and/or") is prose, not a path: require a second
        # segment and something file-like (a dot or real depth), or a
        # dot-relative / absolute / drive prefix.
        relative = not raw.startswith(("/", "./", "../", "~")) \
            and not re.match(r"[A-Za-z]:\\", raw)
        if relative and "." not in raw and raw.count("/") < 2:
            continue
        end = m.end()
        while end > m.start() and text[end - 1] in _PATH_EDGE:
            end -= 1
        if end - m.start() >= _MIN_SPAN[PATH]:
            yield (PATH, m.start(), end)


_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*$")
_DIFF_START_RE = re.compile(r"^(?:diff --git |@@ -\d|Index: |--- [^\n]+\n\+\+\+ )",
                            re.MULTILINE)
_DIFF_LINE_RE = re.compile(
    r"^(?:diff --git |index [0-9a-f]|@@ |--- |\+\+\+ |\+|-| |\\ No newline)")


def _code_blocks(text: str) -> Iterator[Tuple[str, int, int]]:
    fences = []
    offset = 0
    open_at = None
    open_mark = ""
    for line in text.splitlines(keepends=True):
        m = _FENCE_RE.match(line.rstrip("\n"))
        if m:
            mark = m.group(1)
            if open_at is None:
                open_at, open_mark = offset, mark
            elif mark[0] == open_mark[0] and len(mark) >= len(open_mark):
                fences.append((open_at, offset + len(line)))
                open_at = None
        offset += len(line)
    if open_at is not None:
        # an unclosed fence runs to the end: everything after it is still
        # code the person pasted
        fences.append((open_at, len(text)))
    for start, end in fences:
        yield (CODE, start, end)
    # Unified diffs pasted without a fence: a run of diff lines starting at a
    # hunk header or "diff --git".  Two lines minimum, so a lone "--- file"
    # sentence is not swallowed.
    covered = -1
    for m in _DIFF_START_RE.finditer(text):
        if m.start() < covered:
            continue  # inside a hunk already detached: one scan, not n
        start = text.rfind("\n", 0, m.start()) + 1
        if any(s <= start < e for s, e in fences):
            continue
        pos = start
        end = start
        count = 0
        for line in text[start:].splitlines(keepends=True):
            if line.strip() and not _DIFF_LINE_RE.match(line.rstrip("\n")):
                break
            pos += len(line)
            end = pos
            count += 1
            if count > 1 and not line.strip():
                nxt = text[end:end + 40].split("\n")[0]
                if not _DIFF_LINE_RE.match(nxt):
                    break
        if count >= 2:
            yield (CODE, start, end)
            covered = end


_TRACEBACK_RE = re.compile(r"^\s*Traceback \(most recent call last\):")
_FRAME_RE = re.compile(r"^\s+(?:File \"|at |\tat |in )")
_EXC_LINE_RE = re.compile(
    r"^[A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit|Warning|Fault)\b")
_JS_AT_RE = re.compile(r"^\s+at\s+\S+.*:\d+:\d+")
_JAVA_LINE_RE = re.compile(r"^\s*(?:Exception in thread|Caused by:)\b.*"
                           r"|^\s*[A-Za-z_][\w.]*(?:Error|Exception)\b.*$")


def _tracebacks(text: str) -> Iterator[Tuple[str, int, int]]:
    lines = text.splitlines(keepends=True)
    starts = []
    pos = 0
    for line in lines:
        starts.append(pos)
        pos += len(line)
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        if _TRACEBACK_RE.match(line):
            j = i + 1
            seen_frame = False
            while j < n:
                cur = lines[j]
                if not cur.strip():
                    break
                if _FRAME_RE.match(cur):
                    seen_frame = True
                    j += 1
                    continue
                if seen_frame and not cur[:1].isspace():
                    if _TRACEBACK_RE.match(cur):
                        break  # the next traceback starts its own span
                    if _EXC_LINE_RE.match(cur):
                        j += 1  # the exception line closes the traceback
                    break
                j += 1
            yield (TRACE, starts[i], starts[j] if j < n else len(text))
            i = j
            continue
        if _JS_AT_RE.match(line) or _JAVA_LINE_RE.match(line):
            j = i
            frames = 0
            while j < n and (_JS_AT_RE.match(lines[j])
                             or re.match(r"^\tat ", lines[j])
                             or (j == i and _JAVA_LINE_RE.match(lines[j]))):
                if _JS_AT_RE.match(lines[j]) or re.match(r"^\tat ", lines[j]):
                    frames += 1
                j += 1
            if frames >= 2:
                yield (TRACE, starts[i], starts[j] if j < n else len(text))
            i = max(j, i + 1)
            continue
        i += 1


# Lower rank wins an overlap: a fence owns the URLs and paths inside it; a
# traceback owns the file paths in its frames.
_RANK = {CODE: 0, TRACE: 1, URL: 2, PATH: 3}


def _detectors(text: str):
    for fn in (_code_blocks, _tracebacks, _urls, _paths):
        for kind, start, end in fn(text):
            yield (_RANK[kind], kind, start, end)


def _resolve(candidates) -> List[Tuple[str, int, int]]:
    """Greedy non-overlapping selection: precedence, longest, then leftmost.

    Adjacent spans of the same kind are then merged: with no text between
    them they are one contiguous paste, and one slot for it keeps the
    routing view short (400 stacked tracebacks are one 32 KB error trace,
    not 400 placeholders)."""
    taken: List[Tuple[str, int, int]] = []
    occupied: List[Tuple[int, int]] = []  # sorted by start, disjoint
    for _rank, kind, start, end in sorted(
            candidates, key=lambda c: (c[0], -(c[3] - c[2]), c[2])):
        # Accepted spans never overlap, so only the neighbours of `start`
        # can collide with this one: the check stays O(log n) even when a
        # 32 KB paste carries hundreds of candidate paths.
        i = bisect.bisect_left(occupied, (start, end))
        if i > 0 and occupied[i - 1][1] > start:
            continue
        if i < len(occupied) and occupied[i][0] < end:
            continue
        occupied.insert(i, (start, end))
        taken.append((kind, start, end))
    taken.sort(key=lambda c: c[1])
    merged: List[Tuple[str, int, int]] = []
    for kind, start, end in taken:
        if merged and merged[-1][0] == kind and merged[-1][2] == start:
            merged[-1] = (kind, merged[-1][1], end)
        else:
            merged.append((kind, start, end))
    return merged


# ---------------------------------------------------------------------------
# The payload
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetachedSpan:
    """One detached span, byte-exact and locatable in the original request."""

    kind: str
    index: int
    placeholder: str
    text: str
    start: int          # character offset in the original request
    end: int
    byte_start: int     # UTF-8 byte offset
    byte_end: int
    line_start: int     # 1-based
    line_end: int
    sha256: str

    def to_dict(self, include_text: bool = True) -> dict:
        out = {
            "kind": self.kind,
            "index": self.index,
            "placeholder": self.placeholder,
            "start": self.start,
            "end": self.end,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "sha256": self.sha256,
            "bytes": self.byte_end - self.byte_start,
        }
        if include_text:
            out["text"] = self.text
        return out


@dataclass(frozen=True)
class Payload:
    """Typed request slots plus the routing view they were detached from.

    ``error_trace`` and ``pasted_text`` are tuples because one request can
    paste two traces or a trace beside an article; a slot is never dropped to
    keep a shape.  ``original`` is the untouched request, so every span can be
    re-checked against it (``original[start:end] == span.text``).
    """

    original: str
    routing_text: str
    spans: Tuple[DetachedSpan, ...] = ()
    routing_bytes: int = 0
    within_budget: bool = True

    # -- typed slots -------------------------------------------------------
    def slot(self, kind: str) -> Tuple[DetachedSpan, ...]:
        return tuple(s for s in self.spans if s.kind == kind)

    @property
    def urls(self) -> Tuple[DetachedSpan, ...]:
        return self.slot(URL)

    @property
    def paths(self) -> Tuple[DetachedSpan, ...]:
        return self.slot(PATH)

    @property
    def code_blocks(self) -> Tuple[DetachedSpan, ...]:
        return self.slot(CODE)

    @property
    def error_trace(self) -> Tuple[DetachedSpan, ...]:
        return self.slot(TRACE)

    @property
    def pasted_text(self) -> Tuple[DetachedSpan, ...]:
        return self.slot(TEXT)

    @property
    def detached(self) -> bool:
        """Whether the routing text differs from the request."""
        return self.routing_text != self.original

    # -- provenance --------------------------------------------------------
    def placeholder_map(self) -> Dict[str, DetachedSpan]:
        return {s.placeholder: s for s in self.spans}

    def missing(self, routing_text: str) -> Tuple[DetachedSpan, ...]:
        """Spans neither represented by a placeholder nor present verbatim.

        A repair arm that dropped a placeholder cannot have carried that
        payload; the caller decides whether that is fatal, but it is never
        silent.  A span whose exact text survives in the string is not
        missing - nothing of it was lost.
        """
        body = routing_text or ""
        seen = {m.group(0).upper() for m in PLACEHOLDER_RE.finditer(body)}
        return tuple(s for s in self.spans
                     if s.placeholder.upper() not in seen
                     and s.text not in body)

    def reattach(self, routing_text: str) -> str:
        """Put every detached span back where its placeholder stands.

        Placeholders are matched case-insensitively (a decoder lowercases its
        input); unknown placeholders are left alone, so this can only restore
        text, never invent it.
        """
        if routing_text is None:
            return self.original
        if not self.spans:
            return routing_text
        by_name = {s.placeholder.upper(): s.text for s in self.spans}

        def _sub(m):
            return by_name.get(m.group(0).upper(), m.group(0))

        return PLACEHOLDER_RE.sub(_sub, routing_text)

    def to_dict(self, include_text: bool = False) -> dict:
        return {
            "routing_text": self.routing_text,
            "routing_bytes": self.routing_bytes,
            "within_budget": self.within_budget,
            "original_bytes": utf8_len(self.original),
            "original_sha256": _sha(self.original),
            "slots": {
                URL: [s.to_dict(include_text) for s in self.urls],
                PATH: [s.to_dict(include_text) for s in self.paths],
                CODE: [s.to_dict(include_text) for s in self.code_blocks],
                TRACE: [s.to_dict(include_text) for s in self.error_trace],
                TEXT: [s.to_dict(include_text) for s in self.pasted_text],
            },
        }

    def __bool__(self) -> bool:
        return bool(self.spans)


# ---------------------------------------------------------------------------
# Building the routing view
# ---------------------------------------------------------------------------

def _span(original: str, kind: str, start: int, end: int,
          index: int = 0, placeholder: str = "") -> DetachedSpan:
    text = original[start:end]
    return DetachedSpan(
        kind=kind,
        index=index,
        placeholder=placeholder,
        text=text,
        start=start,
        end=end,
        byte_start=utf8_len(original[:start]),
        byte_end=utf8_len(original[:end]),
        line_start=original.count("\n", 0, start) + 1,
        line_end=(original.count("\n", 0, start)
                  + text.rstrip("\n").count("\n") + 1),
        sha256=_sha(text),
    )


def _layout(original: str, cuts: Sequence[Tuple[str, int, int]]) -> List[DetachedSpan]:
    """Assign canonical placeholders to ordered, non-overlapping cuts."""
    used = set()
    counters: Dict[str, int] = {}
    spans: List[DetachedSpan] = []
    prev_end = 0
    prev_bytes = 0
    prev_lines = 0
    for kind, start, end in sorted(cuts, key=lambda c: c[1]):
        if end <= start:
            continue
        tag = _TAG[kind]
        index = counters.get(kind, 0) + 1
        while True:
            name = "<%s_%d>" % (tag, index)
            if name not in original and name.upper() not in used:
                break
            index += 1
        counters[kind] = index
        used.add(name.upper())
        gap = original[prev_end:start]
        body = original[start:end]
        byte_start = prev_bytes + utf8_len(gap)
        line_start = prev_lines + gap.count("\n") + 1
        spans.append(DetachedSpan(
            kind=kind, index=index, placeholder=name, text=body,
            start=start, end=end,
            byte_start=byte_start,
            byte_end=byte_start + utf8_len(body),
            line_start=line_start,
            line_end=line_start + body.rstrip("\n").count("\n"),
            sha256=_sha(body)))
        prev_end = end
        prev_bytes = byte_start + utf8_len(body)
        prev_lines = line_start + body.count("\n")
    return spans


def _render(original: str, spans: Sequence[DetachedSpan]) -> str:
    out = []
    pos = 0
    for s in spans:
        out.append(original[pos:s.start])
        out.append(s.placeholder)
        pos = s.end
    out.append(original[pos:])
    return "".join(out)


def _empty(text: str) -> Payload:
    return Payload(original=text, routing_text=text, spans=(),
                   routing_bytes=utf8_len(text),
                   within_budget=utf8_len(text) <= MAX_ROUTING_BYTES)


def enabled() -> bool:
    """Operational kill switch: REBAR_PAYLOAD=0 restores the pre-detachment
    routing view for an A/B measurement or a rollback without a code edit."""
    return os.environ.get("REBAR_PAYLOAD", "1").strip().lower() not in (
        "0", "off", "false", "no")


def detach(text, max_routing_bytes: int = MAX_ROUTING_BYTES) -> Payload:
    """Split one request into typed slots and a routing string.

    The request is examined by shape, never by tool name.  Detached spans are
    kept byte-exact in the returned payload; the routing string substitutes
    them with canonical placeholders and, when the request is over the
    budget, detaches pasted runs until it fits.  Never raises: a non-string
    input is an empty request.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    if not text or not enabled():
        return _empty(text)
    try:
        return _detach(text, max_routing_bytes)
    except Exception:
        # Detachment is an optimisation of the routing view; a failure must
        # cost the short view, never the request itself.
        _fell_back()
        return _empty(text)


def _detach(text: str, max_routing_bytes: int) -> Payload:
    budget = max(16, int(max_routing_bytes or MAX_ROUTING_BYTES))
    typed = _resolve(list(_detectors(text)))
    cuts: List[Tuple[str, int, int]] = [
        (kind, start, end) for kind, start, end in typed
        if utf8_len(text[start:end]) >= _MIN_SPAN[kind]]
    spans = _layout(text, cuts)
    routing = _render(text, spans)
    fits = utf8_len(text) <= budget
    if fits:
        # The request already fits the window: the router and decoder read
        # the real words.  The typed slots above are still available to the
        # tools that consume them.
        return Payload(original=text, routing_text=text, spans=tuple(spans),
                       routing_bytes=utf8_len(text), within_budget=True)
    guard = 0
    while utf8_len(routing) > budget and guard < 64:
        guard += 1
        # uncovered runs: the text between consecutive cuts
        covered = sorted((s.start, s.end) for s in spans)
        runs = []
        pos = 0
        for s, e in covered:
            if s > pos:
                runs.append((pos, s))
            pos = max(pos, e)
        if pos < len(text):
            runs.append((pos, len(text)))
        runs = [(s, e) for s, e in runs if text[s:e].strip()]
        if not runs:
            break
        start, end = max(runs, key=lambda r: (utf8_len(text[r[0]:r[1]]), -r[0]))
        run = text[start:end]
        if _pastelike(run) and len(runs) > 1:
            # Several runs: this one is pure payload beside a command that
            # lives elsewhere, so it is detached whole.
            cut_start, cut_end = start, end
        else:
            # Keep a head (the command lead) and a tail (a command that
            # follows the paste, or the object noun); the middle is what a
            # pasted body occupies.
            if utf8_len(run) < 24:
                # The only thing left is a short command: cutting it would
                # lose the words that decide the route for no real gain.
                break
            head = _fit_prefix(run, min(32, utf8_len(run) // 2))
            rest = run[head:]
            tail = _fit_suffix(rest, min(24 if len(runs) == 1 else 16,
                                        utf8_len(rest) // 2))
            cut_start = start + head
            cut_end = end - tail
            if cut_end <= cut_start:
                cut_start, cut_end = start, end
        piece = text[cut_start:cut_end]
        if not piece.strip():
            break
        cuts.append((TEXT, cut_start, cut_end))
        spans = _layout(text, cuts)
        routing = _render(text, spans)
    return Payload(original=text, routing_text=routing, spans=tuple(spans),
                   routing_bytes=utf8_len(routing),
                   within_budget=utf8_len(routing) <= budget)


def _pastelike(run: str) -> bool:
    if utf8_len(run) >= _PASTE_MIN_BYTES:
        return True
    lines = [ln for ln in run.splitlines() if ln.strip()]
    if len(lines) >= _PASTE_MIN_LINES:
        return True
    return "\n" in run.strip() and utf8_len(run) >= _PASTE_MIN_MULTILINE


def _fit_prefix(text: str, limit: int) -> int:
    """Longest prefix within ``limit`` UTF-8 bytes, backed to a word edge."""
    if limit <= 0:
        return 0
    used = 0
    n = 0
    for ch in text:
        cost = utf8_len(ch)
        if used + cost > limit:
            break
        used += cost
        n += 1
    if n < len(text):
        cut = text[:n]
        at = max(cut.rfind(" "), cut.rfind("\n"))
        if at > 0:
            n = at + 1
    return n


def _fit_suffix(text: str, limit: int) -> int:
    """Longest suffix within ``limit`` UTF-8 bytes, backed to a word edge."""
    if limit <= 0:
        return 0
    used = 0
    n = 0
    for ch in reversed(text):
        cost = utf8_len(ch)
        if used + cost > limit:
            break
        used += cost
        n += 1
    if n < len(text):
        cut = text[len(text) - n:]
        at = min((i for i, c in enumerate(cut) if c in " \n"), default=-1)
        if at >= 0:
            n = len(text) - (len(cut) - at)
    return n


# ---------------------------------------------------------------------------
# Controller-facing helpers (used by routing.py and fallback.py)
# ---------------------------------------------------------------------------

def routing_view(text) -> Tuple[str, Payload]:
    """(text the router may read, payload it must not lose)."""
    p = detach(text)
    return p.routing_text, p


def decode_view(text, limit: int = MAX_ROUTING_BYTES) -> Tuple[str, Payload]:
    """(decoder input, payload) - the request only when it already fits."""
    p = detach(text)
    if not p.detached:
        return p.original, p
    if utf8_len(p.original) <= limit:
        # It fits the window as written: the decoder reads the real words
        # (a URL it can see is evidence), and nothing needs restoring.
        return p.original, p
    return p.routing_text, p


def restore(proposal: str, payload: Payload) -> str:
    """Reattach surviving placeholders in a decoder proposal."""
    return payload.reattach(proposal)
