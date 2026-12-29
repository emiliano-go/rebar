"""Bounded, layout-agnostic structural scan for arbitrary long text.

The map is produced in one streaming pass over byte chunks with O(1) retained
metadata (counters, first/last snippets, and bounded pattern tables).  Semantic
line-role and quantity detection come from the small neural heads in
``organ.grounded.neural``; this module uses no regular expressions and does
not require markdown, headings, a particular file extension, or small input.
"""
from __future__ import annotations

import os

from organ.grounded.neural import line_role, number_spans

_MAX_SNIPPET = 240
_MAX_PATTERNS = 4096
_MAX_MAP_BYTES = 64_000
_ALWAYS_BOUNDARY = set("。！？؟।…")
_BOUNDARY = set(".!?。！？؟।…")
_STRIP_PATTERN = set(" \t\r\n.,:;-—–_()[]'\"“”‘’")
_BULLET_START = set("-*•●◦▪–—‣")


def _chunks_from_data(data, chunk_size: int = 1 << 20):
    if isinstance(data, str):
        data = data.encode("utf-8", "replace")
    for offset in range(0, len(data), chunk_size):
        yield data[offset:offset + chunk_size]


def _chunks_from_file(path: str, chunk_size: int = 1 << 20):
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            yield block


def _iter_line_parts(chunks, max_part: int = 512):
    """Yield (raw_bytes, is_line_start, is_line_end) without loading a line whole."""
    buf = bytearray()
    first = True
    line_open = False
    for chunk in chunks:
        start = 0
        while start < len(chunk):
            nl = chunk.find(b"\n", start)
            end = len(chunk) if nl < 0 else nl
            pos = start
            line_complete = False
            while pos < end:
                room = max_part - len(buf)
                take = min(room, end - pos)
                buf.extend(chunk[pos:pos + take])
                pos += take
                if len(buf) == max_part:
                    is_last = bool(nl >= 0 and pos == end)
                    yield bytes(buf), first, is_last
                    buf.clear()
                    if is_last:
                        line_complete = True
                        line_open = False
                        first = True
                    else:
                        line_open = True
                        first = False
            if nl >= 0:
                if not line_complete:
                    yield bytes(buf), first, True
                    buf.clear()
                    line_open = False
                    first = True
            start = end + 1 if nl >= 0 else len(chunk)
    if buf:
        yield bytes(buf), first, True
    elif line_open:
        yield b"", False, True


def _clean(text: str) -> str:
    return " ".join(text.replace("\x00", " ").split())


def _snippet(text: str, limit: int = _MAX_SNIPPET) -> str:
    text = _clean(text)
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


class _SentenceScanner:
    """Line-based streaming sentence scanner; no regular expressions."""

    def __init__(self):
        self.buf: list[str] = []
        self.count = 0
        self.first: str | None = None
        self.last: str | None = None

    def _append(self, text: str):
        room = _MAX_SNIPPET - len(self.buf)
        if room > 0 and text:
            self.buf.append(text[:room])

    def _close(self):
        sentence = "".join(self.buf).strip()
        self.buf = []
        if sentence:
            self.count += 1
            if self.first is None:
                self.first = _snippet(sentence)
            self.last = _snippet(sentence)

    def feed_line(self, text: str):
        text = text + "\n"
        pos = 0
        n = len(text)
        while pos < n:
            nxt = None
            nxt_ch = None
            for ch in _BOUNDARY:
                i = text.find(ch, pos)
                if i >= 0 and (nxt is None or i < nxt):
                    nxt = i
                    nxt_ch = ch
            if nxt is None:
                self._append(text[pos:])
                break
            after = text[nxt + 1] if nxt + 1 < n else "\n"
            if nxt_ch == "." and (after.isdigit() or (after.isalpha() and after.islower())):
                self._append(text[pos:nxt + 1])
                pos = nxt + 1
                continue
            self._append(text[pos:nxt + 1])
            self._close()
            pos = nxt + 1

    def finish(self):
        self._close()


def _pattern(clean: str) -> str:
    spans = number_spans(clean)
    if spans:
        parts = []
        pos = 0
        for start, end, _value in spans:
            parts.append(clean[pos:start].lower())
            parts.append("{n}")
            pos = end
        parts.append(clean[pos:].lower())
        pattern = "".join(parts)
    else:
        pattern = clean.lower()
    pattern = " ".join(pattern.split())
    while pattern and pattern[0] in _STRIP_PATTERN:
        pattern = pattern[1:]
    while pattern and pattern[-1] in _STRIP_PATTERN:
        pattern = pattern[:-1]
    while "{n}{n}" in pattern:
        pattern = pattern.replace("{n}{n}", "{n}")
    return pattern[:80]


def _role_candidate(clean: str) -> bool:
    """Cheap structural prefilter before the neural line-role head.

    This is not a classifier: it only avoids running the network over every
    long prose line in a multi-gigabyte file.  The neural head still decides
    list vs label vs prose for every candidate line.
    """
    stripped = clean.strip()
    if not stripped:
        return False
    first = stripped[:1]
    parts = stripped.split()
    words = len(parts)
    if first in _BULLET_START or first.isdigit() or first in "#>":
        return True
    if len(stripped) <= 120 and (words <= 6 or not stripped.endswith((".", "!", "?"))):
        return True
    return False


def _scan(chunks, size: int, max_bytes: int) -> bytes:
    lines = nonempty = blank = paragraphs = words = list_items = label_lines = 0
    first_line = last_line = None
    first_paragraph = last_paragraph = None
    first_list = last_list = None
    first_label = last_label = None
    current_paragraph = ""
    paragraph_active = False
    patterns: dict[str, list] = {}
    scanner = _SentenceScanner()

    line_has_content = False
    word_partial = ""

    for raw, is_first, is_last in _iter_line_parts(chunks):
        text = raw.decode("utf-8", "replace")
        clean = _clean(text)
        if is_first:
            lines += 1
            line_has_content = False
            word_partial = ""
        if text:
            scanner.feed_line(text)
            combined = word_partial + text
            parts = combined.split()
            if combined and not combined[-1].isspace():
                word_partial = parts.pop() if parts else combined
            else:
                word_partial = ""
            if is_last:
                if word_partial:
                    parts.append(word_partial)
                word_partial = ""
            words += len(parts)
        elif is_last and word_partial:
            words += 1
            word_partial = ""
        if clean:
            line_has_content = True
            if first_line is None:
                first_line = _snippet(clean)
            last_line = _snippet(clean)
            if not paragraph_active:
                paragraph_active = True
                current_paragraph = clean[:300]
            elif len(current_paragraph) < 300:
                current_paragraph = (current_paragraph + " " + clean)[:300]
            if is_first and is_last:
                if _role_candidate(clean):
                    role = line_role(clean)
                    if role == "list":
                        list_items += 1
                        item = _snippet(clean, 180)
                        if first_list is None:
                            first_list = item
                        last_list = item
                    elif role == "label":
                        label_lines += 1
                        if first_label is None:
                            first_label = _snippet(clean, 120)
                        last_label = _snippet(clean, 120)
                        pat = _pattern(clean)
                        if pat:
                            entry = patterns.get(pat)
                            if entry is None:
                                patterns[pat] = [1, _snippet(clean, 100), _snippet(clean, 100)]
                            else:
                                entry[0] += 1
                                entry[2] = _snippet(clean, 100)
                            if len(patterns) > _MAX_PATTERNS:
                                top = sorted(patterns.items(), key=lambda kv: (-kv[1][0], kv[0]))
                                patterns = dict(top[: _MAX_PATTERNS // 2])
        if is_last:
            if line_has_content:
                nonempty += 1
            else:
                blank += 1
                if paragraph_active:
                    paragraphs += 1
                    if first_paragraph is None:
                        first_paragraph = _snippet(current_paragraph)
                    last_paragraph = _snippet(current_paragraph)
                    current_paragraph = ""
                    paragraph_active = False

    scanner.finish()
    if paragraph_active:
        paragraphs += 1
        if first_paragraph is None:
            first_paragraph = _snippet(current_paragraph)
        last_paragraph = _snippet(current_paragraph)

    statements = [
        f"Document scan: {size} bytes, {lines} lines ({blank} blank), "
        f"{paragraphs} paragraphs, about {words} words, about {scanner.count} sentences.",
    ]
    if list_items:
        statements.append(f"There are {list_items} list items.")
        statements.append(f"The first list item is: {first_list}.")
        statements.append(f"The last list item is: {last_list}.")
    if label_lines:
        statements.append(f"There are {label_lines} short label-like lines.")
        repeated = sorted(
            ((pat, entry) for pat, entry in patterns.items() if entry[0] >= 2),
            key=lambda kv: (-kv[1][0], kv[0]))[:10]
        extras = sorted(
            ((pat, entry) for pat, entry in patterns.items() if entry[0] < 2),
            key=lambda kv: kv[0])[:max(0, 5 - len(repeated))]
        for pat, (count, first, last) in repeated + extras:
            statements.append(
                f"Short label pattern '{pat}' occurred {count} times; "
                f"first was '{first}', last was '{last}'.")
        if first_label:
            statements.append(f"The first short label-like line is '{first_label}'.")
            statements.append(f"The last short label-like line is '{last_label}'.")
    if first_line is not None:
        statements.append(f"The first non-empty line reads: {first_line}.")
        statements.append(f"The last non-empty line reads: {last_line}.")
    if first_paragraph:
        statements.append(f"The first paragraph begins: {first_paragraph}.")
        statements.append(f"The last paragraph begins: {last_paragraph}.")
    if scanner.first:
        statements.append(f"The first sentence is: {scanner.first}.")
        statements.append(f"The last sentence is: {scanner.last}.")
    body = "Document map\n\n" + "\n\n".join(statements) + "\n"
    encoded = body.encode("latin-1", "replace")
    return encoded[:max_bytes]


def build_document_map(data, max_bytes: int = _MAX_MAP_BYTES) -> bytes:
    """Return a compact structural summary for text bytes/str."""
    if isinstance(data, str):
        data = data.encode("utf-8", "replace")
    return _scan(_chunks_from_data(data), len(data), max_bytes)


def build_document_map_file(path: str, max_bytes: int = _MAX_MAP_BYTES) -> bytes:
    """Return a compact structural summary for a file without loading it whole."""
    return _scan(_chunks_from_file(path), os.path.getsize(path), max_bytes)


__all__ = ["build_document_map", "build_document_map_file"]
