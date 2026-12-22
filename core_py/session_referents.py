"""Session referents: the explicit table a multi-turn conversation points at.

This is the table behind :mod:`core_py.referents` - the public entry point
stays there, and this module owns the storage, journal and deterministic
resolution so neither file passes the repository's file-size invariant.

The table is per session, bounded, and journaled to JSONL, one row per
change: a restart replays to the same table and an auditor can read why a
turn resolved the way it did. Nothing here guesses: a reference with no live
value behind it becomes a clarifying offer, and the text is left as written.
"""
import copy
import os
import re
import time
from dataclasses import dataclass, field

from core_py import jsonl

#: The session table is small on purpose. Five search results is the list a
#: person can still count on their fingers (#1..#5), one span per result is
#: what an extractive answer cites, and the rest are single values. Every cap
#: here is also a cap on the journal row that records a change.
MAX_SEARCH_RESULTS = 5
MAX_SPANS_PER_RESULT = 3
MAX_SPAN_CHARS = 600
MAX_URL_CHARS = 500
MAX_TITLE_CHARS = 200
MAX_FILE_CHARS = 500
MAX_SYMBOL_CHARS = 200
MAX_BASH_CHARS = 4000
MAX_ANSWER_SPANS = 5
MAX_CONTENT_CHARS = 4000
MAX_TRACE = 40

#: How many turns a referent stays live. A follow-up comes right after the
#: turn it follows; a reference eight turns later is more likely a new
#: subject than the old one, and the table says so instead of guessing.
DEFAULT_TTL_TURNS = 8
TTL_ENV = "REBAR_REFERENT_TTL"
JOURNAL_DIR_ENV = "REBAR_REFERENT_JOURNAL_DIR"
JOURNAL_OFF_ENV = "REBAR_REFERENT_JOURNAL"

#: What a bare anaphor's noun narrows the candidates to: "summarize that
#: source" is about a search result or URL, never about the last file. Slots
#: are grouped into the kind a person would name.
_ANAPHOR_NOUNS = {
    "source": {"search", "url"},
    "result": {"search"},
    "link": {"search", "url"},
    "file": {"file"},
    "answer": {"answer"},
    "content": {"content"},
    "text": {"content"},
    "output": {"output"},
    "error": {"output"},
}


def _candidate_kind(candidate):
    """The kind of a ``_followables`` entry: search, url, file, ..."""
    slot = candidate[1] if len(candidate) > 1 else ""
    if str(slot).startswith("last_search_results"):
        return "search"
    return {
        "last_url": "url",
        "last_file": "file",
        "last_symbol": "symbol",
        "last_bash_stdout": "output",
        "last_answer_spans": "answer",
        "last_content": "content",
    }.get(slot, "")


# ---------------------------------------------------------------------------
# Session referents: the explicit table a multi-turn conversation points at
# ---------------------------------------------------------------------------
#
# A follow-up is only as good as the thing it points at. "Summarize #2" is
# answerable exactly when the session remembers what #2 was, and it is
# answerable *honestly* only when that memory is inspectable: a table a person
# can read, not a vector in a model. This section keeps one small table per
# session and resolves explicit references against it before routing.
#
# The table is bounded and journaled to JSONL, one row per change, so a
# restart replays to the same table and an auditor can read why a turn resolved
# the way it did. Nothing here guesses: a reference with no live value behind
# it becomes a clarifying offer, and the text is left as written.


def _bounded(value, limit):
    """A string cut to `limit` characters, never a non-string."""
    text = "" if value is None else str(value)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _safe_name(name):
    """A session id that is safe as one file name."""
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "default"))
    return (clean or "default")[:80]


def journal_dir():
    """Where session journals live.

    ``REBAR_REFERENT_JOURNAL_DIR`` wins. Otherwise the journal sits beside
    the session-context store when one is configured (tests already redirect
    that), and in the checkout's ignored ``.rebar/`` directory by default.
    """
    env = (os.environ.get(JOURNAL_DIR_ENV) or "").strip()
    if env:
        return env
    store = (os.environ.get("REBAR_SESSION_STORE") or "").strip()
    if store:
        return os.path.join(os.path.dirname(os.path.abspath(store)),
                            "referents")
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ".rebar", "referents")


def journal_path(session_id):
    """The journal file for one session, or None when journaling is off.

    ``REBAR_REFERENT_JOURNAL=0`` turns it off for a deployment that does not
    want conversation referents on disk; the table still works in memory.
    """
    if (os.environ.get(JOURNAL_OFF_ENV) or "").strip() == "0":
        return None
    return os.path.join(journal_dir(), _safe_name(session_id) + ".jsonl")


def _ttl_turns():
    try:
        value = int(os.environ.get(TTL_ENV, DEFAULT_TTL_TURNS))
    except (TypeError, ValueError):
        return DEFAULT_TTL_TURNS
    return value if value >= 0 else DEFAULT_TTL_TURNS


def _span(obj, index=0):
    """One evidence span as a plain dict, from a dict or a span object.

    ``organ.non_generative_pipeline.EvidenceSpan`` is the interface this
    has to accept; reading the attributes by name keeps this module free of
    an import cycle and free of a second definition of the span.
    """
    if isinstance(obj, dict):
        get = obj.get
    else:
        def get(key, default=None, _obj=obj):
            return getattr(_obj, key, default)
    text = _bounded(get("text") or "", MAX_SPAN_CHARS)
    if not text:
        return None
    out = {"span_id": str(get("span_id") or "span:%d" % index),
           "source": _bounded(get("source") or "", MAX_URL_CHARS),
           "text": text}
    for key in ("char_start", "char_end", "line_start", "line_end"):
        value = get(key)
        if isinstance(value, int):
            out[key] = value
    return out


def _spans(value):
    """A bounded list of span dicts from a list, dict, string or None."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [{"text": value}]
    elif isinstance(value, dict):
        value = [value]
    out = []
    for item in list(value)[:MAX_SPANS_PER_RESULT]:
        span = _span(item, len(out))
        if span is not None:
            out.append(span)
    return out


def _search_row(item, index):
    """One search result as the table stores it, or None when it is empty."""
    if isinstance(item, str):
        item = {"url": item}
    if not isinstance(item, dict):
        return None
    url = _bounded(item.get("url") or item.get("href") or "", MAX_URL_CHARS)
    title = _bounded(item.get("title") or item.get("name") or "",
                     MAX_TITLE_CHARS)
    spans = _spans(item.get("spans") or item.get("fetched")
                   or item.get("snippet") or item.get("content"))
    if not (url or title or spans):
        return None
    return {"index": index, "url": url, "title": title, "spans": spans}


_SOURCE_LINE = re.compile(
    r"^\s*(?:[-*\u2022]|\d+[.)])?\s*\[([^\]]+)\]\((\S+?)\)\s*$")


def _from_sources(sources, summary=""):
    """Search rows from the web tool's numbered Markdown source list.

    The condenser writes ``1. [title](url)`` per source and cites the
    summary's sentences with the same numbers, so the summary's spans are
    attached to the result they cite instead of to the list as a whole.
    """
    rows = []
    for line in str(sources or "").splitlines():
        match = _SOURCE_LINE.match(line)
        if not match:
            continue
        rows.append({"title": match.group(1).strip(),
                     "url": match.group(2).strip(), "spans": []})
        if len(rows) >= MAX_SEARCH_RESULTS:
            break
    for match in re.finditer(r"([^\[\]]+?)\s*\[(\d+)\]", str(summary or "")):
        number = int(match.group(2))
        if not 1 <= number <= len(rows):
            continue
        span_text = match.group(1).strip(" .;,")
        spans = rows[number - 1]["spans"]
        if not span_text or len(spans) >= MAX_SPANS_PER_RESULT:
            continue
        spans.append({
            "span_id": "web:%d:%d" % (number, len(spans) + 1),
            "source": rows[number - 1]["url"],
            "text": _bounded(span_text, MAX_SPAN_CHARS),
            "char_start": match.start(1),
            "char_end": match.start(1) + len(span_text)})
    return rows


def _search_rows(result):
    """The search-result rows a finished turn carries, if any.

    Only a web-shaped result is read as a search: a record query also names
    its list ``results``, and those rows are records, not links a ``#2``
    could point at.
    """
    for key in ("results", "hits", "search_results"):
        value = result.get(key)
        if not isinstance(value, list) or not value:
            continue
        # A web turn's rows are all links, even a row that only carries a
        # title: dropping it would silently renumber the list the person
        # counts on their fingers (#2 is the second row shown, not the
        # second row that happened to have a snippet).
        web = result.get("tool") == "web" or result.get("action") == "query"
        shaped = any(isinstance(row, dict) and (
            row.get("url") or row.get("href") or row.get("snippet")
            or row.get("content")) for row in value)
        if web or shaped:
            return value
    sources = result.get("sources")
    if isinstance(sources, list) and sources:
        return sources
    if sources:
        return _from_sources(sources,
                             result.get("summary") or result.get("value"))
    return []


_ERROR_CUE = re.compile(
    r"\b(?:error|exception|traceback|failed|failure|fatal|denied|"
    r"not found|no such file|cannot|can't|unable)\b", re.I)


def _error_line(text):
    """The line of an output that reads as the error, or None.

    A traceback's first line is its header, not its error: the exception
    line at the end is the one a person means by "that error", so the last
    typed exception wins over an earlier cue.
    """
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    best = None
    for line in lines:
        if re.search(r"\b[A-Z]\w*(?:Error|Exception)\b\s*:", line):
            best = line
        elif best is None and _ERROR_CUE.search(line):
            best = line
    return _bounded(best, 300) if best else None


def _excerpt(text, limit=160):
    """The first non-empty line of a value, short enough to route on."""
    for line in str(text or "").splitlines():
        if line.strip():
            return _bounded(line.strip(), limit)
    return ""


@dataclass
class Resolution:
    """What one follow-up resolved to, with the trace that says why."""
    text: str
    trace: list = field(default_factory=list)
    offer: str = None
    payload: dict = field(default_factory=dict)

    @property
    def resolved(self):
        return any(row.get("status") == "resolved" for row in self.trace)

    @property
    def needs_clarification(self):
        return bool(self.offer)


class SessionReferents:
    """One session's explicit referent table.

    The named attributes are the whole memory: no resolution reads anything
    that is not in this object. A table is per session (``session_id``),
    bounded, and journaled when it is given a journal path.
    """

    SLOTS = ("last_search_results", "last_url", "last_file", "last_symbol",
             "last_bash_stdout", "last_answer_spans", "last_content")

    def __init__(self, session_id="default", journal_path=None,
                 ttl_turns=None, max_results=MAX_SEARCH_RESULTS):
        self.session_id = str(session_id or "default")
        self.ttl_turns = _ttl_turns() if ttl_turns is None else int(ttl_turns)
        self.max_results = max(1, min(int(max_results), MAX_SEARCH_RESULTS))
        self.turn = 0
        self.revision = 0
        self.last_search_results = []
        self.last_url = None
        self.last_file = None
        self.last_symbol = None
        self.last_bash_stdout = None
        self.last_answer_spans = []
        self.last_content = None
        self.meta = {}
        self._trace = []
        self._journal_path = journal_path
        if journal_path:
            self._replay()

    # -- journal ----------------------------------------------------------

    def _row(self, kind, value, provenance=None, extra=None):
        """Append one change to the journal and return the row."""
        self.revision += 1
        row = {"ts": round(time.time(), 3), "session": self.session_id,
               "rev": self.revision, "turn": self.turn, "kind": kind,
               "value": copy.deepcopy(value)}
        if provenance:
            row["provenance"] = str(provenance)
        if extra:
            row["extra"] = copy.deepcopy(extra)
        if self._journal_path:
            try:
                folder = os.path.dirname(os.path.abspath(self._journal_path))
                if folder and not os.path.isdir(folder):
                    os.makedirs(folder)
                jsonl.append(self._journal_path, row)
            except (OSError, ValueError):
                pass  # a journal failure must not take a turn down
        return row

    def _replay(self):
        """Rebuild this table from its journal, oldest row first."""
        try:
            rows = jsonl.read(self._journal_path)
        except (OSError, ValueError):
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            if row.get("session") not in (None, self.session_id):
                continue  # one file may hold several sessions' rows
            try:
                self.revision = max(self.revision, int(row.get("rev") or 0))
                self.turn = max(self.turn, int(row.get("turn") or 0))
            except (TypeError, ValueError):
                pass
            kind, value = row.get("kind"), row.get("value")
            slot = {"search": "last_search_results", "url": "last_url",
                    "file": "last_file", "symbol": "last_symbol",
                    "bash": "last_bash_stdout",
                    "answer": "last_answer_spans",
                    "content": "last_content"}.get(kind)
            if slot:
                if slot == "last_search_results":
                    self.last_search_results = [
                        item for item in (value or [])
                        if isinstance(item, dict)]
                elif slot == "last_answer_spans":
                    self.last_answer_spans = [
                        item for item in (value or [])
                        if isinstance(item, dict)]
                else:
                    setattr(self, slot, value)
                meta = {"turn": int(row.get("turn") or 0)}
                if row.get("provenance"):
                    meta["provenance"] = row["provenance"]
                meta.update(row.get("extra") or {})
                self.meta[slot] = meta
            elif kind == "turn":
                try:
                    self.turn = max(self.turn, int(value))
                except (TypeError, ValueError):
                    pass
            elif kind == "clear":
                self._clear_slot(value)
            elif kind == "trace" and isinstance(value, dict):
                self._trace.append(value)
        self._trace = self._trace[-MAX_TRACE:]

    def journal_rows(self):
        """Every row on disk for this table, oldest first (empty if off)."""
        if not self._journal_path:
            return []
        try:
            return jsonl.read(self._journal_path)
        except (OSError, ValueError):
            return []

    # -- table state ------------------------------------------------------

    def tick(self):
        """Count one finished turn, so old referents can expire.

        The count is journaled like any other state: a restart that lost it
        would either expire a fresh referent or keep a stale one alive.
        """
        self.turn += 1
        self._row("turn", self.turn)
        return self.turn

    def _mark(self, slot, provenance, extra=None):
        meta = {"turn": self.turn, "provenance": provenance}
        if extra:
            meta.update({k: v for k, v in extra.items() if v is not None})
        self.meta[slot] = meta

    def _fresh(self, slot):
        meta = self.meta.get(slot) or {}
        if "turn" not in meta:
            return False
        try:
            return self.turn - int(meta["turn"]) <= self.ttl_turns
        except (TypeError, ValueError):
            return False

    def _clear_slot(self, slot):
        if slot == "last_search_results":
            self.last_search_results = []
        elif slot == "last_answer_spans":
            self.last_answer_spans = []
        elif slot in self.SLOTS:
            setattr(self, slot, None)
        self.meta.pop(slot, None)

    def clear(self, slot=None):
        """Drop one slot (or the whole table), journaled."""
        for name in ([slot] if slot else list(self.SLOTS)):
            self._clear_slot(name)
            self._row("clear", name)

    def snapshot(self, trace=10):
        """A plain, printable copy - the whole table, nothing hidden."""
        return {
            "session_id": self.session_id, "turn": self.turn,
            "revision": self.revision, "ttl_turns": self.ttl_turns,
            "last_search_results": copy.deepcopy(self.last_search_results),
            "last_url": self.last_url, "last_file": self.last_file,
            "last_symbol": self.last_symbol,
            "last_bash_stdout": self.last_bash_stdout,
            "last_answer_spans": copy.deepcopy(self.last_answer_spans),
            "last_content": self.last_content,
            "meta": copy.deepcopy(self.meta),
            "trace": copy.deepcopy(self._trace[-trace:])}

    def render(self):
        """A short human-readable table for a trace panel or a test failure."""
        lines = ["session=%s turn=%d rev=%d ttl=%d" % (
            self.session_id, self.turn, self.revision, self.ttl_turns)]
        if self.last_search_results:
            for row in self.last_search_results:
                spans = row.get("spans") or []
                lines.append("#%d %s %s (%d span%s)" % (
                    row.get("index"), row.get("title") or "(untitled)",
                    row.get("url") or "(no url)", len(spans),
                    "" if len(spans) == 1 else "s"))
        else:
            lines.append("#1..#5: (none)")
        for slot in self.SLOTS[1:]:
            value = getattr(self, slot)
            if value:
                lines.append("%s=%s" % (slot, _excerpt(value, 120)))
        return "\n".join(lines)

    # -- recording --------------------------------------------------------

    def note_search(self, results, query=None):
        """Replace the search list with this turn's results (#1..#5)."""
        rows = []
        for item in list(results or [])[:self.max_results]:
            row = _search_row(item, len(rows) + 1)
            if row is not None:
                rows.append(row)
        if not rows:
            return None
        self.last_search_results = rows
        self._mark("last_search_results", "web_search",
                   {"query": _bounded(query, MAX_TITLE_CHARS)
                    if query else None})
        self._row("search", rows, provenance="web_search",
                  extra={"query": query} if query else None)
        if rows[0].get("url"):
            self.note_url(rows[0]["url"], title=rows[0].get("title"),
                          provenance="search_results[1].url")
        return rows

    def note_url(self, url, title=None, provenance="url"):
        url = _bounded(url, MAX_URL_CHARS)
        if not url:
            return None
        self.last_url = url
        self._mark("last_url", provenance,
                   {"title": _bounded(title, MAX_TITLE_CHARS)
                    if title else None})
        self._row("url", url, provenance=provenance,
                  extra={"title": title} if title else None)
        return url

    def note_file(self, path, line=None, provenance="file"):
        path = _bounded(path, MAX_FILE_CHARS)
        if not path:
            return None
        self.last_file = path
        self._mark("last_file", provenance, {"line": line})
        self._row("file", path, provenance=provenance,
                  extra={"line": line} if line is not None else None)
        return path

    def note_symbol(self, symbol, path=None, line=None, provenance="symbol"):
        symbol = _bounded(symbol, MAX_SYMBOL_CHARS)
        if not symbol:
            return None
        self.last_symbol = symbol
        extra = {k: v for k, v in (("path", path), ("line", line))
                 if v is not None}
        self._mark("last_symbol", provenance, extra)
        self._row("symbol", symbol, provenance=provenance,
                  extra=extra or None)
        return symbol

    def note_bash(self, stdout, command=None, stderr=None, exit_code=None,
                  provenance="bash"):
        """Keep the last command's output (stderr included in the text)."""
        text = str(stdout or "")
        if stderr and str(stderr) not in text:
            text = (text + "\n" + str(stderr)) if text else str(stderr)
        text = _bounded(text.strip("\n"), MAX_BASH_CHARS)
        if not text:
            return None
        self.last_bash_stdout = text
        extra = {k: v for k, v in (("command", command),
                                  ("exit_code", exit_code))
                 if v is not None}
        self._mark("last_bash_stdout", provenance, extra)
        self._row("bash", text, provenance=provenance,
                  extra=extra or None)
        return text

    def note_answer_spans(self, spans, answer=None, provenance="answer"):
        """Keep the answer spans a non-generative pipeline cited."""
        entries = []
        text = str(answer or "")
        for index, item in enumerate(list(spans or [])[:MAX_ANSWER_SPANS]):
            span = _span(item, index)
            if span is None:
                continue
            if text and text in span["text"]:
                start = span["text"].find(text)
                span["char_start"] = start
                span["char_end"] = start + len(text)
                span["answer"] = _bounded(text, MAX_SPAN_CHARS)
            entries.append(span)
        if not entries:
            return None
        self.last_answer_spans = entries
        self._mark("last_answer_spans", provenance,
                   {"answer": _bounded(answer, MAX_SPAN_CHARS)
                    if answer else None})
        self._row("answer", entries, provenance=provenance)
        return entries

    def note_content(self, text, provenance="content", extra=None):
        """Keep the last substantive content a turn produced.

        A follow-up ("summarize that", "quote the second paragraph") is about
        the material the previous turn answered with, not only about records
        and search links. The text is bounded like every other slot: this is
        context for the next sentence, not a second copy of the transcript.
        """
        text = _bounded(str(text or "").strip(), MAX_CONTENT_CHARS)
        if not text:
            return None
        self.last_content = text
        self._mark("last_content", provenance, extra)
        self._row("content", text, provenance=provenance, extra=extra)
        return text

    def observe(self, result):
        """Record what a finished turn left behind, if it is a referent.

        Only explicit fields are read. A turn that answered a question
        leaves the search/url/file/output slots alone rather than erasing
        what the person is still talking about.
        """
        if result is None:
            return
        if not isinstance(result, dict):
            # The non-generative pipeline's PipelineResult: answer + citations
            # of EvidenceSpan. It is the answer contract, not a tool result.
            spans = getattr(result, "citations", None)
            if spans is not None:
                self.note_answer_spans(
                    spans, answer=getattr(result, "answer", None),
                    provenance="pipeline.citations")
            return
        rows = _search_rows(result)
        if rows:
            self.note_search(rows, query=result.get("query"))
        url = result.get("url") or result.get("href")
        if not url and result.get("tool") in ("web", "docs"):
            url = result.get("source")
        if isinstance(url, str) and re.match(r"^https?://", url):
            self.note_url(url, title=result.get("title"))
        path = result.get("path") or result.get("file")
        if isinstance(path, str) and path:
            self.note_file(path, line=result.get("line"))
        symbol = result.get("symbol")
        if symbol is None and result.get("tool") in (
                "code", "code_index", "skeleton"):
            symbol = result.get("name")
        if symbol:
            self.note_symbol(str(symbol), path=path, line=result.get("line"))
        if "stdout" in result or "stderr" in result:
            self.note_bash(result.get("stdout"),
                           command=result.get("command"),
                           stderr=result.get("stderr"),
                           exit_code=result.get("exit_code",
                                                result.get("code")))
        spans = (result.get("answer_spans") or result.get("citations")
                 or result.get("spans"))
        if spans:
            self.note_answer_spans(spans, answer=result.get("answer"))
        if result.get("status") != "abstain":
            for key in ("answer", "summary", "reply", "markdown", "value",
                        "text", "content", "detail"):
                value = result.get(key)
                if isinstance(value, str) and value.strip():
                    self.note_content(value, provenance="turn.%s" % key)
                    break

    # -- trace ------------------------------------------------------------

    def _trace_entry(self, phrase, status, slot=None, value=None,
                     provenance=None, offer=None):
        entry = {"turn": self.turn, "phrase": _bounded(phrase, 120),
                 "status": status}
        if slot:
            entry["slot"] = slot
        if value is not None:
            entry["value"] = _bounded(value, 300)
        if provenance:
            entry["provenance"] = provenance
        if offer:
            entry["offer"] = offer
        self._trace.append(entry)
        self._trace = self._trace[-MAX_TRACE:]
        self._row("trace", entry)
        return entry

    def trace(self, limit=None):
        rows = list(self._trace)
        return rows[-limit:] if limit else rows

    # -- resolution -------------------------------------------------------

    _ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4,
                 "fifth": 5}
    _INDEX_PATTERNS = (
        ("hash", re.compile(r"(?<![\w#])#\s*(\d{1,2})\b")),
        ("noun", re.compile(
            r"\b(?:result|link|source|hit|search\s+result)\s*"
            r"(?:#|number\s*)?(\d{1,2})\b", re.I)),
        ("ordinal", re.compile(
            r"\b(?:the\s+)?(first|second|third|fourth|fifth)\s+"
            r"(?:result|link|source|hit|search\s+result|one)\b", re.I)),
    )
    _CATEGORY_REFS = (
        ("file", re.compile(
            r"\b(?:that|this|the|last)\s+(?:file|path)\b", re.I)),
        ("symbol", re.compile(
            r"\b(?:that|this|the|last)\s+"
            r"(?:symbol|function|method|class)\b", re.I)),
        ("error", re.compile(
            r"\b(?:that|this|the|last)\s+"
            r"(?:error|exception|traceback|failure)\b", re.I)),
        ("output", re.compile(
            r"\b(?:(?:the|my)\s+)?(?:last|previous|that|this)\s+(?:output|"
            r"stdout|command\s+output|bash\s+output|terminal\s+output)\b"
            r"|\b(?:the\s+)?(?:command|bash)\s+output\b", re.I)),
        ("url", re.compile(
            r"\b(?:that|this|the|last)\s+(?:url|link|page|site)\b", re.I)),
        ("answer", re.compile(
            r"\b(?:that|this|the|last)\s+(?:answer|spans?|citation)\b",
            re.I)),
        ("content", re.compile(
            r"\b(?:that|this|the|last)\s+(?:content|text|reply|message|"
            r"summary)\b", re.I)),
    )
    _BARE_ANAPHOR = re.compile(
        r"\b(?:summari[sz]e|explain|show|open|read|save|fetch|quote|"
        r"expand|inspect|describe|check)\s+(that|this)"
        r"(?:\s+(source|result|link|file|answer|content|text|output|"
        r"error))?\b", re.I)

    _PATH_TOKEN = re.compile(
        r"[\w.@+-]*/[\w.@+/-]+|\b[\w-]+\.(?:py|rs|js|jsx|ts|tsx|md|txt|"
        r"json|toml|ya?ml|sh|sql|go|java|c|h|cc|cpp)\b")
    _URL_TOKEN = re.compile(r"https?://\S+", re.I)

    @staticmethod
    def _in_url(text, pos):
        left = text.rfind(" ", 0, pos) + 1
        right = text.find(" ", pos)
        token = text[left:right if right >= 0 else len(text)]
        return "://" in token or token.startswith("www.")

    def _explicit_elsewhere(self, kind, text, match):
        """True when the sentence already names the thing the pronoun would.

        "read this file: /tmp/x.py" is a request with a value, not a
        follow-up to an older file; resolving "this file" there would
        replace the path the person just typed. The same holds for a
        pasted URL or a pasted traceback.
        """
        rest = text[:match.start()] + " " + text[match.end():]
        if kind == "file":
            return bool(self._PATH_TOKEN.search(rest))
        if kind == "url":
            return bool(self._URL_TOKEN.search(rest))
        if kind == "error":
            return (len(rest.strip()) > 200
                    or "Traceback (most recent call last)" in rest)
        return False

    def _next_index(self, text, start=0):
        """The next #n / result n / ordinal link at or after `start`."""
        best = None
        for order, (kind, pattern) in enumerate(self._INDEX_PATTERNS):
            for match in pattern.finditer(text, start):
                if self._in_url(text, match.start()):
                    continue
                raw = match.group(1).lower()
                number = self._ORDINALS.get(raw)
                if number is None:
                    try:
                        number = int(raw)
                    except ValueError:
                        continue
                key = (match.start(), order)
                if best is None or key < best[0]:
                    best = (key, match, number, kind)
                break
        return best[1:] if best else None

    def _search_offer(self, number):
        rows = self.last_search_results
        if not rows:
            return ("I don't have search results in this session yet, so #%d "
                    "doesn't name anything. Search first, or paste the link."
                    % number)
        if not self._fresh("last_search_results"):
            return ("The search results from earlier have expired, so #%d no "
                    "longer names one. Search again, or paste the link."
                    % number)
        listing = "; ".join(
            "#%d %s" % (row.get("index"),
                       row.get("title") or row.get("url") or "(untitled)")
            for row in rows[:self.max_results])
        return ("I only have #1..#%d from the last search (%s), so #%d names "
                "nothing. Which one did you mean?"
                % (len(rows), listing, number))

    def _resolve_category(self, kind):
        """(slot, value, provenance, payload) or (None, clarifying offer)."""
        if kind == "file":
            if self.last_file and self._fresh("last_file"):
                return ("last_file", self.last_file, "file.path",
                        {"file": self.last_file})
            return (None, "I don't have a file in context from this session "
                          "yet. Name a path (or ask me to read one) and I'll "
                          "use it.")
        if kind == "symbol":
            if self.last_symbol and self._fresh("last_symbol"):
                return ("last_symbol", self.last_symbol, "symbol.name",
                        {"symbol": self.last_symbol})
            return (None, "I don't have a symbol in context from this session "
                          "yet. Name the function or file and I'll look it up.")
        if kind == "url":
            if self.last_url and self._fresh("last_url"):
                return ("last_url", self.last_url, "url.value",
                        {"url": self.last_url})
            return (None, "I don't have a URL in context from this session "
                          "yet. Search first, or paste the link.")
        if kind == "answer":
            if self.last_answer_spans and self._fresh("last_answer_spans"):
                first = self.last_answer_spans[0]
                return ("last_answer_spans", _excerpt(first.get("text"), 300),
                        "answer_spans[1].text",
                        {"answer_spans": copy.deepcopy(
                            self.last_answer_spans)})
            return (None, "I don't have an answer in context from this session "
                          "yet. Ask something first, or name what you mean.")
        if kind == "content":
            if self.last_content and self._fresh("last_content"):
                return ("last_content", _excerpt(self.last_content, 300),
                        "content.text", {"content": self.last_content})
            return (None, "I don't have earlier content in context from this "
                          "session yet. Paste it, or name what you mean.")
        if kind == "output":
            if self.last_bash_stdout and self._fresh("last_bash_stdout"):
                return ("last_bash_stdout", _excerpt(self.last_bash_stdout),
                        "bash.stdout",
                        {"bash_stdout": self.last_bash_stdout})
            if self.last_answer_spans and self._fresh("last_answer_spans"):
                return (None, "I don't have command output, but I do have a "
                              "last answer: %s. Did you mean that answer?"
                        % _excerpt(self.last_answer_spans[0].get("text"),
                                   120))
            return (None, "I don't have command output in this session yet. "
                          "Run a command first, or ask for something else.")
        if kind == "error":
            return self._resolve_error()
        return (None, "I couldn't tell what that refers to.")

    def _resolve_error(self):
        candidates = []
        if self.last_bash_stdout and self._fresh("last_bash_stdout"):
            line = _error_line(self.last_bash_stdout)
            if line:
                candidates.append(("last_bash_stdout", line,
                                   "bash.stdout.error",
                                   {"bash_stdout": self.last_bash_stdout}))
        if self.last_answer_spans and self._fresh("last_answer_spans"):
            for span in self.last_answer_spans:
                line = _error_line(span.get("text"))
                if line:
                    candidates.append(("last_answer_spans", line,
                                       "answer_spans.error",
                                       {"answer_spans": copy.deepcopy(
                                           self.last_answer_spans)}))
                    break
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            first, second = candidates[0][1], candidates[1][1]
            if first.lower() == second.lower():
                return candidates[0]
            return (None, "That error is ambiguous: the last output says "
                          "'%s' and the last answer says '%s'. Which one?"
                    % (_bounded(first, 120), _bounded(second, 120)))
        if self.last_bash_stdout and self._fresh("last_bash_stdout"):
            return (None, "I don't see an error line in the last output "
                          "('%s'). What should I look at?"
                    % _excerpt(self.last_bash_stdout, 120))
        return (None, "I don't have an error in context from this session "
                      "yet. Paste it, or run the command that failed.")

    def _followables(self):
        """Everything a bare 'that' could mean right now, in table order."""
        out = []
        if self.last_search_results and self._fresh("last_search_results"):
            for row in self.last_search_results:
                out.append(("#%d" % row.get("index"),
                            "last_search_results[%d]" % row.get("index"),
                            row.get("title") or row.get("url") or "(untitled)",
                            {"search_result": copy.deepcopy(row)}))
        elif self.last_url and self._fresh("last_url"):
            out.append(("url", "last_url", self.last_url,
                        {"url": self.last_url}))
        if self.last_file and self._fresh("last_file"):
            out.append(("file", "last_file", self.last_file,
                        {"file": self.last_file}))
        if self.last_symbol and self._fresh("last_symbol"):
            out.append(("symbol", "last_symbol", self.last_symbol,
                        {"symbol": self.last_symbol}))
        if self.last_bash_stdout and self._fresh("last_bash_stdout"):
            out.append(("output", "last_bash_stdout",
                        _excerpt(self.last_bash_stdout),
                        {"bash_stdout": self.last_bash_stdout}))
        if self.last_answer_spans and self._fresh("last_answer_spans"):
            out.append(("answer", "last_answer_spans",
                        _excerpt(self.last_answer_spans[0].get("text")),
                        {"answer_spans": copy.deepcopy(
                            self.last_answer_spans)}))
        if self.last_content and self._fresh("last_content"):
            out.append(("content", "last_content",
                        _excerpt(self.last_content),
                        {"content": self.last_content}))
        return out

    def _bare_offer(self, candidates):
        if not candidates:
            return ("I don't have anything in context yet for 'that'. "
                    "Search, read a file, or run a command first - or name "
                    "what you mean.")
        listing = "; ".join("%s %s" % (label, _bounded(value, 80))
                            for label, _slot, value, _payload
                            in candidates[:5])
        more = ("" if len(candidates) <= 5
                else " (and %d more)" % (len(candidates) - 5))
        return ("'That' could mean more than one thing here: %s%s. Which "
                "one? Reply with #n or name it." % (listing, more))

    def resolve(self, text):
        """Resolve explicit references in `text` against this table.

        Deterministic and ordered: search indexes first (left to right),
        then the named slots, then a bare anaphor. A reference with no live
        value is never guessed: the returned offer says what is missing and
        the text stays as written from that point on.
        """
        resolution = Resolution(text=str(text or ""))
        out = resolution.text
        if not out:
            return resolution
        pos = 0
        for _ in range(5):
            hit = self._next_index(out, pos)
            if not hit:
                break
            match, number, _kind = hit
            row = (self.last_search_results[number - 1]
                   if 1 <= number <= len(self.last_search_results) else None)
            if row is not None and self._fresh("last_search_results"):
                value = row.get("url") or row.get("title") or "#%d" % number
                entry = self._trace_entry(
                    match.group(0), "resolved",
                    "last_search_results[%d]" % number, value,
                    "search_results[%d].url" % number if row.get("url")
                    else "search_results[%d].title" % number)
                resolution.trace.append(entry)
                resolution.payload["search_result_%d" % number] = \
                    copy.deepcopy(row)
                out = out[:match.start()] + str(value) + out[match.end():]
                pos = match.start() + len(str(value))
                # the row just pointed at is the live URL now: "summarize
                # that source" after "#2" means #2, not the first result.
                if row.get("url"):
                    self.note_url(row["url"], title=row.get("title"),
                                  provenance="search_results[%d].url" % number)
            else:
                offer = self._search_offer(number)
                entry = self._trace_entry(match.group(0), "clarify",
                                          "last_search_results",
                                          offer=offer)
                resolution.trace.append(entry)
                resolution.offer = offer
                break
        if not resolution.offer:
            for _ in range(4):
                found = None
                for kind, pattern in self._CATEGORY_REFS:
                    match = pattern.search(out, pos)
                    if match and (found is None
                                  or match.start() < found[0].start()):
                        found = (match, kind)
                if not found:
                    break
                match, kind = found
                if self._explicit_elsewhere(kind, out, match):
                    pos = match.end()
                    continue
                got = self._resolve_category(kind)
                if got[0] is None:
                    offer = got[1]
                    entry = self._trace_entry(match.group(0), "clarify",
                                              offer=offer)
                    resolution.trace.append(entry)
                    resolution.offer = offer
                    break
                slot, value, provenance, payload = got
                entry = self._trace_entry(match.group(0), "resolved", slot,
                                          value, provenance)
                resolution.trace.append(entry)
                resolution.payload.update(payload)
                out = out[:match.start()] + str(value) + out[match.end():]
                pos = match.start() + len(str(value))
        if not resolution.offer:
            match = self._BARE_ANAPHOR.search(out, pos)
            if match:
                candidates = self._followables()
                noun = (match.group(2) or "").lower()
                if noun:
                    # "that source" is not "that file": when the sentence
                    # names what the pronoun means, only that kind of
                    # referent is a candidate. A named kind with no live
                    # value falls through to the ordinary offer instead of
                    # binding to something unrelated.
                    if noun in ("source", "link", "page") and self.last_url \
                            and self._fresh("last_url"):
                        preferred = [c for c in candidates
                                     if c[1] == "last_url"]
                        if not preferred:
                            preferred = [("url", "last_url", self.last_url,
                                          {"url": self.last_url})]
                        candidates = preferred or candidates
                    else:
                        kinds = _ANAPHOR_NOUNS.get(noun)
                        if kinds:
                            filtered = [c for c in candidates
                                        if _candidate_kind(c) in kinds]
                            candidates = filtered or candidates
                if len(candidates) == 1:
                    label, slot, value, payload = candidates[0]
                    entry = self._trace_entry(match.group(0), "resolved",
                                              slot, value,
                                              "bare_anaphor:%s" % label)
                    resolution.trace.append(entry)
                    resolution.payload.update(payload)
                    # replace the pronoun only: the verb that asked for it
                    # ("summarize that") is the request, not the referent
                    out = (out[:match.start(1)] + str(value)
                           + out[match.end(1):])
                else:
                    offer = self._bare_offer(candidates)
                    entry = self._trace_entry(match.group(0), "clarify",
                                              offer=offer)
                    resolution.trace.append(entry)
                    resolution.offer = offer
        resolution.text = out
        return resolution


def format_trace(entry):
    """One note line: what was rewritten, and the provenance behind it."""
    phrase = entry.get("phrase") or "?"
    if entry.get("status") == "clarify":
        return "clarify %s: %s" % (phrase, entry.get("offer") or "")
    return "%s -> %s [%s]" % (
        phrase, entry.get("value"),
        entry.get("provenance") or entry.get("slot") or "")


def session_table(ctl, session_id=None):
    """The referent table for one session on `ctl`, created on first use.

    A controller serves one conversation, so the table hangs off it; the
    session id keys a small map anyway, which is what lets a process host
    more than one conversation without them seeing each other's referents.
    """
    store = getattr(ctl, "_referent_sessions", None)
    if not isinstance(store, dict):
        store = {}
        try:
            ctl._referent_sessions = store
        except AttributeError:
            return SessionReferents("default", journal_path=None)
    sid = str(session_id or getattr(ctl, "session_id", None) or "default")
    # A workspace is a boundary, not a detail: two controllers with different
    # data roots must not replay each other's journals (test suites each own
    # one root, which is what keeps them independent across processes).
    scope = getattr(ctl, "data", None) or getattr(ctl, "user", None)
    key = "%s@%s" % (sid, _safe_name(scope)) if scope else sid
    table = store.get(key)
    if table is None:
        table = SessionReferents(sid, journal_path=journal_path(key))
        store[key] = table
    return table


def take_offer(ctl):
    """The clarifying offer this turn's expansion produced, once.

    The routing entry point asks for it right after :func:`expand` and can
    turn it into a question instead of routing a reference it could not
    resolve. Reading it clears it, so a later turn never inherits a stale
    offer.
    """
    offer = getattr(ctl, "_referent_offer", None)
    try:
        ctl._referent_offer = None
    except AttributeError:
        pass
    return offer


def last_resolution(ctl):
    """The most recent :class:`Resolution` on `ctl`, for a trace panel."""
    return getattr(ctl, "_referent_resolution", None)
