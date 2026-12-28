"""Text analysis for the universal summarizer: sentences, blocks, segments.

Structure-aware chunking over one source: prose paragraphs split into exact
sentence spans, headings tracked as sections, list items kept whole, code
fences and code files read as symbol units, and unified diffs parsed into
hunks.  Nothing here generates text: every span is a slice of the source.

This module is the lower half of :mod:`organ.summarize`; the public entry
points and the summary modes live there.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import bisect
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Small text primitives
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+#.-]*")
_WS_RE = re.compile(r"\s+")

#: Function words: they say how a sentence is built, not what it is about.
_STOP = frozenset("""
a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing down
during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself
no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours
yourself yourselves
""".split())

#: Words of the request that describe the *task*, not the subject.  Dropping
#: them keeps query focus on what the summary should be about.
_META = frozenset("""
summarize summarise summarized summarised summary summarising summarizing
tldr tl dr give me please read and of the a an this that these those it its
file files document documents doc docs text content article thread email
release notes note short paragraph few lines line brief briefly highlights
key points point action items item takeaway takeaways gist main idea what
does say says said about actual total changed change diff output last
previous command result into on at from with for in
""".split())

_ABBREV = frozenset("""
e.g i.e etc vs v mr mrs ms dr prof inc ltd co corp fig figs no nos approx cf
al eq ref sec ch pp vol ed eds st jan feb mar apr jun jul aug sep sept oct nov
dec mon tue wed thu fri sat sun
""".split())

_SENT_BREAK = re.compile(r"[.!?][\"')\]]*\s+")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+")
_TABLE_RE = re.compile(r"^\s*\|")
_CHECKBOX_RE = re.compile(r"^\s*[-*+]\s*\[[ xX]\]\s*")
_DIFF_START_RE = re.compile(r"^(?:diff --git |@@ -\d)")
_DIFF_LINE_RE = re.compile(
    r"^(?:diff --git |index |--- |\+\+\+ |@@ |new file mode|deleted file mode|"
    r"similarity index|rename (?:from|to) |old mode|new mode|Binary files)")

_URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.I)
_PATH_RE = re.compile(
    r"(?<![\w.@%+-])(?:~|\.{1,2})?/[A-Za-z0-9_.@%+-]+(?:/[A-Za-z0-9_.@%+-]+)*"
    r"|[A-Za-z0-9_.@%+-]+(?:/[A-Za-z0-9_.@%+-]+)+")

_CODE_EXT = frozenset("""
.py .pyi .rs .js .jsx .ts .tsx .go .java .c .h .cpp .hpp .rb .sh .bash .zsh
.md .markdown .txt .rst .json .jsonl .toml .yaml .yml .xml .csv .tsv .sql .html
.htm .css .scss .patch .diff .log .ini .cfg .conf .tex
""".split())


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def _words(text: str) -> List[str]:
    # the counter the product's word budgets use: punctuation separates a
    # word, so "demo.py:L3" is three tokens, not one. Over-counting is the
    # safe side of a maximum.
    return re.findall(r"[\w'-]+", text or "")


def _content(text: str) -> List[str]:
    """Lowercased content words: no stopwords, no one-letter noise."""
    out = []
    for w in _WORD_RE.findall(text or ""):
        w = w.lower().strip(".-_")
        if not w or w in _STOP:
            continue
        if len(w) == 1 and not w.isdigit():
            continue
        out.append(w)
    return out


def _line_starts(text: str) -> List[int]:
    starts = [0]
    for m in re.finditer("\n", text):
        starts.append(m.end())
    return starts


class _Doc:
    """A text and its line index, so a span becomes file:L12-L18 once."""

    def __init__(self, text: str):
        self.text = text
        self.starts = _line_starts(text)

    def line(self, offset: int) -> int:
        """1-based line number of a character offset."""
        if offset <= 0:
            return 1
        return bisect.bisect_right(self.starts, offset - 1)

    def lines(self, start: int, end: int) -> Tuple[int, int]:
        return self.line(start), self.line(max(start, end - 1))


def _line_spans(text: str) -> Iterator[Tuple[int, int, str]]:
    """(start, end_without_newline, line) for each line, offsets into text."""
    pos = 0
    for raw in text.splitlines(keepends=True):
        body = raw.rstrip("\r\n")
        yield pos, pos + len(body), body
        pos += len(raw)


def _trim(text: str, start: int, end: int) -> Tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


# ---------------------------------------------------------------------------
# Sentence splitting (exact spans, no rewriting)
# ---------------------------------------------------------------------------

def _sentence_spans(text: str, start: int = 0,
                    end: Optional[int] = None) -> Iterator[Tuple[int, int]]:
    """Yield (start, end) of finished sentences inside [start, end).

    A boundary is punctuation followed by whitespace, accepted only when it
    is not an abbreviation, an initial, a decimal, or a wrap into a
    lowercase continuation.  Spans are exact substrings of `text`.
    """
    end = len(text) if end is None else end
    s = start
    i = start
    while i < end:
        m = _SENT_BREAK.search(text, i, end)
        if not m:
            break
        cut = m.start()
        after = m.end()
        if _is_boundary(text, s, cut, end, after):
            a, b = _trim(text, s, cut + 1)
            if b > a:
                yield a, b
            s = after
        i = m.end()
    a, b = _trim(text, s, end)
    if b > a:
        yield a, b


def _is_boundary(text: str, sent_start: int, cut: int, end: int,
                 after: int) -> bool:
    if cut <= sent_start:
        return False
    # inside a code span (`x.y`) the period is not prose punctuation
    if text.count("`", sent_start, cut) % 2:
        return False
    before = text[sent_start:cut]
    token = re.search(r"([A-Za-z0-9_.-]+)$", before)
    word = token.group(1).lower() if token else ""
    if word in _ABBREV:
        return False
    if len(word) == 1 and word.isalpha():
        return False
    nxt = after
    while nxt < end and text[nxt] in " \t":
        nxt += 1
    if nxt < end and text[nxt].islower() and "\n" not in text[cut:after]:
        return False
    return True


# ---------------------------------------------------------------------------
# Sources and segments
# ---------------------------------------------------------------------------

@dataclass
class Source:
    """One document to summarize, with where it came from."""

    text: str
    label: str = ""
    kind: str = "text"          # text|file|folder|web|diff|bash|code
    path: str = ""
    url: str = ""
    slot: str = ""              # TEXT_1, URL_1, CODE_1 ...
    rows: Tuple[dict, ...] = ()  # web results: {title,url,content}
    root: str = ""


@dataclass
class Segment:
    """A candidate unit: one sentence, list item, code unit or diff hunk."""

    text: str
    start: int
    end: int
    kind: str = "sentence"       # sentence|list|code|diff|heading|fact
    section: str = ""
    rank: int = 0               # web result index, when the source is web
    symbol: str = ""
    score: float = 0.0


@dataclass
class Item:
    """One selected line of the summary."""

    text: str                   # what is rendered (verbatim pieces joined)
    pieces: Tuple[str, ...]      # each piece must be a substring of the source
    provenance: str
    section: str = ""
    start: int = 0
    end: int = 0
    score: float = 0.0
    kind: str = "sentence"


@dataclass
class Summary:
    """The result: mode, selected items, and the source they came from."""

    mode: str
    source: Source
    items: List[Item] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def words(self) -> int:
        return len(_words(self.text()))

    def text(self) -> str:
        from .summarize import render
        return render(self)

    def grounding(self) -> dict:
        from .summarize import verify
        return verify(self)


# ---------------------------------------------------------------------------
# Structure-aware chunking
# ---------------------------------------------------------------------------

def _section(stack: Sequence[str]) -> str:
    """The immediate heading a block lives under (the last one)."""
    return stack[-1] if stack else ""


def _blocks(text: str) -> Iterator[Tuple[str, int, int, str]]:
    """(kind, start, end, section) blocks: headings, prose, lists, fences, diffs."""
    lines = list(_line_spans(text))
    stack: List[str] = []
    i = 0
    n = len(lines)
    para: Optional[Tuple[int, int]] = None

    def flush():
        nonlocal para
        if para is not None:
            yield ("para", para[0], para[1], _section(stack))
            para = None

    while i < n:
        start, stop, raw = lines[i]
        stripped = raw.strip()
        lead = raw.lstrip()
        if lead[:3] in ("```", "~~~"):
            fence = _FENCE_RE.match(raw)
            yield from flush()
            marker = fence.group(1)[:3]
            j = i + 1
            while j < n and not lines[j][2].strip().startswith(marker):
                j += 1
            block_end = lines[j][1] if j < n else lines[-1][1]
            yield ("code", start, block_end, _section(stack))
            i = j + 1
            continue
        if not stripped:
            yield from flush()
            i += 1
            continue
        if lead.startswith("#"):
            heading = _HEADING_RE.match(raw)
        else:
            heading = None
        if heading:
            yield from flush()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            stack[:] = stack[:level - 1] + [title]
            yield ("heading", start, stop, _section(stack))
            i += 1
            continue
        if _diff_start(lead):
            yield from flush()
            j = i
            while j < n and (_DIFF_LINE_RE.match(lines[j][2])
                             or lines[j][2].startswith(("+", "-", " "))):
                j += 1
            yield ("diff", start, lines[j - 1][1], _section(stack))
            i = j
            continue
        if _list_start(lead):
            yield from flush()
            j = i + 1
            while j < n:
                nxt = lines[j][2]
                nlead = nxt.lstrip()
                if not nxt.strip():
                    break
                if (_list_start(nlead) or nlead.startswith("#")
                        or nlead[:3] in ("```", "~~~")
                        or _diff_start(nlead)):
                    break
                if nxt[:1] in (" ", "\t"):
                    j += 1
                    continue
                break
            yield ("list", start, lines[j - 1][1], _section(stack))
            i = j
            continue
        if lead.startswith("|"):
            yield from flush()
            j = i
            while j < n and lines[j][2].lstrip().startswith("|"):
                j += 1
            yield ("table", start, lines[j - 1][1], _section(stack))
            i = j
            continue
        if para is None:
            para = (start, stop)
        else:
            para = (para[0], stop)
        i += 1
    yield from flush()


def _list_start(lead: str) -> bool:
    """Whether a lstripped line opens a list item, without a regex per line."""
    first = lead[:1]
    if first in ("-", "*", "+"):
        return lead[1:2] == " "
    if first.isdigit():
        return bool(re.match(r"\d{1,3}[.)]\s", lead))
    return False


def _diff_start(lead: str) -> bool:
    return lead.startswith("diff --git ") or lead.startswith("@@ -")


def _looks_like_diff(text: str) -> bool:
    return bool(re.search(r"(?m)^(?:diff --git |@@ -\d|--- a/|\+\+\+ b/)", text or ""))


def _segments_text(source: Source,
                   max_blocks: Optional[int] = None) -> List[Segment]:
    out: List[Segment] = []
    blocks = list(_blocks(source.text))
    if max_blocks and len(blocks) > max_blocks:
        blocks = _sample_blocks(blocks, max_blocks)
    for kind, start, stop, section in blocks:
        if kind == "heading":
            out.append(Segment(text=source.text[start:stop], start=start,
                               end=stop, kind="heading", section=section))
            continue
        if kind == "code":
            body = source.text[start:stop]
            if _looks_like_diff(body):
                out.extend(_segments_diff(source, start, stop, section))
            else:
                out.append(Segment(text=body, start=start, end=stop,
                                   kind="code", section=section))
            continue
        if kind == "diff":
            out.extend(_segments_diff(source, start, stop, section))
            continue
        if kind in ("list", "table"):
            for rel_s, rel_e, _raw in _line_spans(source.text[start:stop]):
                a, b = _trim(source.text, start + rel_s, start + rel_e)
                if b > a:
                    out.append(Segment(text=source.text[a:b], start=a, end=b,
                                       kind="list", section=section))
            continue
        for a, b in _sentence_spans(source.text, start, stop):
            out.append(Segment(text=source.text[a:b], start=a, end=b,
                               kind="sentence", section=section))
    return out


def _sample_blocks(blocks: Sequence[Tuple[str, int, int, str]],
                   cap: int) -> List[Tuple[str, int, int, str]]:
    """Evenly spaced blocks, keeping every heading and the opening lines.

    A 1 MB document is not summarized by reading all of it at sentence
    resolution inside a 50 ms budget; it is summarized by choosing a bounded,
    representative set of blocks first.  Headings are never dropped: they
    carry the structure the summary groups by.
    """
    keep = [i for i, b in enumerate(blocks) if b[0] == "heading"]
    keep_set = set(keep)
    for i in range(min(4, len(blocks))):
        keep_set.add(i)
    stride = len(blocks) / float(max(1, cap - len(keep_set)))
    j = 0.0
    while int(j) < len(blocks) and len(keep_set) < cap:
        keep_set.add(int(j))
        j += stride
    return [blocks[i] for i in sorted(keep_set)]

_SYMBOL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:def|class|struct|enum|impl|"
    r"trait|fn|func|function|interface|type|const|let|var|module)\s+"
    r"([A-Za-z_]\w*)")
_RUST_IMPL_RE = re.compile(r"^\s*impl(?:<[^>]*>)?\s+([A-Za-z_]\w*)")
_DOC_OPEN_RE = re.compile(r'^\s*(?:"""|\'\'\'|///|//!|//|#)')
_DOC_CLOSE_RE = re.compile(r'(?:"""|\'\'\')')


def _code_units(text: str) -> List[Tuple[int, int, str]]:
    """(start, end, symbol) units: a declaration plus its docstring/comments."""
    lines = list(_line_spans(text))
    marks: List[Tuple[int, str]] = []
    for idx, (start, stop, raw) in enumerate(lines):
        m = _SYMBOL_RE.match(raw) or _RUST_IMPL_RE.match(raw)
        if m:
            marks.append((idx, m.group(1)))
    out: List[Tuple[int, int, str]] = []
    for pos, (idx, sym) in enumerate(marks):
        stop_idx = marks[pos + 1][0] if pos + 1 < len(marks) else len(lines)
        stop_idx = min(stop_idx, idx + 8)
        end_line = idx
        j = idx + 1
        opened = False
        while j < stop_idx:
            raw = lines[j][2]
            if not raw.strip():
                if opened:
                    break
                j += 1
                continue
            if _DOC_OPEN_RE.match(raw):
                opened = True
                end_line = j
                if _DOC_CLOSE_RE.search(raw) and raw.strip().count('"""') >= 2:
                    break
                j += 1
                continue
            if opened:
                end_line = j
                if _DOC_CLOSE_RE.search(raw):
                    break
                j += 1
                continue
            break
        out.append((lines[idx][0], lines[end_line][1], sym))
    # the module docstring, before the first declaration
    first = marks[0][0] if marks else len(lines)
    head = "\n".join(lines[i][2] for i in range(min(first, len(lines))))
    m = re.search(r'(?:"""|\'\'\')(.*?)(?:"""|\'\'\')', head, re.S)
    if m:
        a = text.find(m.group(0))
        if a >= 0:
            out.insert(0, (a, a + len(m.group(0)), ""))
    return out


def _segments_code(source: Source) -> List[Segment]:
    out: List[Segment] = []
    units = _code_units(source.text)
    if not units:
        return _segments_text(source)
    for start, stop, sym in units:
        # the symbol already leads its own line; a section header repeating
        # it would only spend the summary's word budget
        out.append(Segment(text=source.text[start:stop], start=start,
                           end=stop, kind="code", symbol=sym))
    return out


def _segments_diff(source: Source, start: Optional[int] = None,
                   stop: Optional[int] = None,
                   section: str = "") -> List[Segment]:
    start = 0 if start is None else start
    stop = len(source.text) if stop is None else stop
    out: List[Segment] = []
    for hunk in _diff_hunks(source.text, start, stop):
        out.append(Segment(text=source.text[hunk["start"]:hunk["end"]],
                           start=hunk["start"], end=hunk["end"],
                           kind="diff", section=hunk["file"] or section,
                           symbol=hunk.get("context", "")))
    return out


# ---------------------------------------------------------------------------
# Unified diff parsing (deterministic, no model)
# ---------------------------------------------------------------------------

@dataclass
class DiffLine:
    kind: str        # '+' | '-' | ' '
    text: str        # the line without its marker
    start: int       # offset of the whole line (marker included)
    end: int
    line_no: int     # line number in the new file (+) or old file (-)


@dataclass
class DiffHunk:
    file: str
    header: str
    start: int
    end: int
    old_start: int
    new_start: int
    lines: List[DiffLine] = field(default_factory=list)


@dataclass
class DiffFile:
    path: str
    old_path: str = ""
    added: int = 0
    removed: int = 0
    hunks: List[DiffHunk] = field(default_factory=list)
    added_lines: List[DiffLine] = field(default_factory=list)
    removed_lines: List[DiffLine] = field(default_factory=list)


def _diff_hunks(text: str, start: int = 0, stop: Optional[int] = None
                ) -> List[DiffHunk]:
    stop = len(text) if stop is None else stop
    hunks: List[DiffHunk] = []
    cur_file = ""
    hunk: Optional[DiffHunk] = None
    old_no = new_no = 0
    for ls, le, raw in _line_spans(text):
        if le < start or ls >= stop:
            continue
        if raw.startswith("diff --git "):
            m = re.match(r"diff --git a/(\S+) b/(\S+)", raw)
            cur_file = m.group(2) if m else (raw.split()[-1] if raw.split() else "")
            hunk = None
            continue
        if raw.startswith("+++ "):
            p = raw[4:].strip()
            if p not in ("/dev/null",) and not p.startswith("+++"):
                cur_file = p[2:] if p.startswith("b/") else p
            continue
        if raw.startswith("--- "):
            continue
        m = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$", raw)
        if m:
            old_no, new_no = int(m.group(1)), int(m.group(2))
            hunk = DiffHunk(file=cur_file, header=raw.strip(), start=ls,
                            end=le, old_start=old_no, new_start=new_no)
            hunks.append(hunk)
            continue
        if hunk is None:
            continue
        hunk.end = le
        if raw.startswith("+"):
            hunk.lines.append(DiffLine("+", raw[1:], ls, le, new_no))
            new_no += 1
        elif raw.startswith("-"):
            hunk.lines.append(DiffLine("-", raw[1:], ls, le, old_no))
            old_no += 1
        elif raw.startswith(" "):
            hunk.lines.append(DiffLine(" ", raw[1:], ls, le, new_no))
            old_no += 1
            new_no += 1
    return hunks


def _diff_files(text: str) -> List[DiffFile]:
    files: Dict[str, DiffFile] = {}
    order: List[str] = []
    for hunk in _diff_hunks(text):
        name = hunk.file or "diff"
        if name not in files:
            files[name] = DiffFile(path=name)
            order.append(name)
        f = files[name]
        f.hunks.append(hunk)
        for line in hunk.lines:
            if line.kind == "+":
                f.added += 1
                f.added_lines.append(line)
            elif line.kind == "-":
                f.removed += 1
                f.removed_lines.append(line)
    return [files[n] for n in order]


_DEF_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:def|class|struct|enum|impl|"
    r"trait|fn|func|function|interface|type)\s+([A-Za-z_]\w*)")


def _symbols(lines: Sequence[DiffLine]) -> List[Tuple[str, DiffLine]]:
    out = []
    for line in lines:
        m = _DEF_RE.match(line.text)
        if m:
            out.append((m.group(1), line))
    return out


def _is_test_path(path: str) -> bool:
    parts = re.split(r"[\\/]", path.lower())
    return any(p in ("test", "tests", "spec", "specs", "__tests__")
               or p.startswith("test_") or p.endswith("_test.py")
               or p.endswith("_test.rs") for p in parts)


# ---------------------------------------------------------------------------
# Source builders
# ---------------------------------------------------------------------------

def from_text(text: str, slot: str = "TEXT_1", label: str = "pasted text") -> Source:
    return Source(text=text or "", label=label, kind="text", slot=slot)


def from_file(path: str, text: str, root: str = "") -> Source:
    label = _relpath(path, root)
    kind = "code" if _is_code_path(path) else "file"
    return Source(text=text or "", label=label, kind=kind, path=path, root=root)


def from_web(url: str, rows: Sequence[dict]) -> Source:
    rows = tuple(dict(r) for r in rows)
    return Source(text=_web_text(rows), label=_host(url), kind="web", url=url,
                  rows=rows)


def _web_text(rows: Sequence[dict]) -> str:
    """The exact text a web source is summarized from: title, URL, snippet."""
    blocks = []
    for row in rows:
        blocks.append("%s\n%s\n%s" % (str(row.get("title") or ""),
                                     str(row.get("url") or ""),
                                     str(row.get("content") or "")))
    return "\n\n".join(blocks)


def from_diff(text: str, path: str = "", root: str = "") -> Source:
    return Source(text=text or "", label=(_relpath(path, root) if path else "diff"),
                  kind="diff", path=path, root=root)


def from_bash(stdout: str) -> Source:
    return Source(text=stdout or "", label="bash stdout", kind="bash",
                  slot="BASH")


def from_folder(path: str, root: str = "") -> Source:
    """A folder read through organ-rs when it is up, else a local walk."""
    texts = _folder_texts(path)
    body = "\n\n".join("# %s\n%s" % (name, text) for name, text in texts)
    return Source(text=body, label=_relpath(path, root), kind="folder",
                  path=path, root=root)


def _folder_texts(path: str, limit: int = 40) -> List[Tuple[str, str]]:
    """(relative name, text) of readable files, organ-rs ordered when available."""
    names = _folder_order(path, limit)
    out: List[Tuple[str, str]] = []
    for rel in names:
        full = os.path.join(path, rel)
        try:
            text = _read_local(full)
        except (OSError, RuntimeError, ValueError):
            continue
        if text.strip():
            out.append((rel, text))
    return out


def _folder_order(path: str, limit: int) -> List[str]:
    walked: List[str] = []
    for base, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            if name.startswith("."):
                continue
            full = os.path.join(base, name)
            if os.path.splitext(name)[1].lower() in _CODE_EXT:
                walked.append(os.path.relpath(full, path))
    walked = walked[:limit]
    try:  # organ-rs retrieval orders the same files when it is configured
        from .consumer import ingest as _ingest  # noqa: F401
        from .consumer import rust_organ as _rust
        if not _rust.enabled():
            return walked
        _vdoc, _none, ctx = _ingest.ingest_files(
            [os.path.join(path, rel) for rel in walked])
        from .consumer.consumer_text import ranked_spans
        hits = ranked_spans("overview", None, ctx, k=limit)
        order = []
        for span in hits:
            name = _span_file(span)
            if name and name not in order:
                order.append(name)
        for rel in walked:  # anything the retrieval did not rank keeps its place
            if rel not in order:
                order.append(rel)
        return order[:limit]
    except Exception:
        _fell_back()
        return walked


def _span_file(span) -> str:
    """The file name of a ranked span (tuple or SpanHit), best effort."""
    if isinstance(span, (tuple, list)) and len(span) >= 2:
        return str(span[1])
    for attr in ("filename", "file", "source"):
        value = getattr(span, attr, None)
        if value:
            return str(value)
    return ""


def _read_local(path: str) -> str:
    """A file's text: the consumer's format decoders, then plain bytes."""
    try:
        from .consumer.ingest import read_file
    except ImportError:
        from consumer.ingest import read_file
    blob, _kind = read_file(path)
    if isinstance(blob, str):
        return blob
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError:
        return blob.decode("latin-1", "replace")


def _relpath(path: str, root: str = "") -> str:
    if not path:
        return ""
    try:
        if root:
            rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
            if not rel.startswith(".."):
                return rel
        return os.path.basename(path)
    except (OSError, ValueError):
        return os.path.basename(path)


def _is_code_path(path: str) -> bool:
    return os.path.splitext(path or "")[1].lower() in _CODE_EXT and \
        os.path.splitext(path)[1].lower() not in (".md", ".markdown", ".txt",
                                                 ".rst", ".pdf")


def _host(url: str) -> str:
    try:
        from urllib.parse import urlsplit
        return urlsplit(url or "").netloc or "web"
    except ValueError:
        return "web"


# ---------------------------------------------------------------------------
# Document assembly
# ---------------------------------------------------------------------------

def segments(source: Source, max_blocks: Optional[int] = None) -> List[Segment]:
    """Every candidate unit of a source, in document order."""
    if source.kind == "web":
        return _segments_web(source)
    if source.kind == "diff":
        return _segments_diff(source)
    if source.kind == "code":
        return _segments_code(source)
    return _segments_text(source, max_blocks=max_blocks)


def _segments_web(source: Source) -> List[Segment]:
    out: List[Segment] = []
    pos = 0
    for idx, row in enumerate(source.rows, 1):
        title = str(row.get("title") or "")
        content = str(row.get("content") or "")
        url = str(row.get("url") or "")
        block = "%s\n%s\n%s" % (title, url, content)
        off = pos + len(title) + 1 + len(url) + 1
        if content.strip():
            for a, b in _sentence_spans(source.text, off, off + len(content)):
                out.append(Segment(text=source.text[a:b], start=a, end=b,
                                   kind="sentence", section=title, rank=idx))
        elif title:
            out.append(Segment(text=title, start=pos,
                               end=pos + len(title), kind="sentence",
                               section=title, rank=idx))
        pos += len(block) + 2
    return out


