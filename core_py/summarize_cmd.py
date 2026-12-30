"""Summarize routing: one turn, one source, one extractive answer.

This is the engine side of the universal summarizer in
:mod:`organ.summarize`.  It decides whether a request is a summarization,
what it is about, and how to say "I have nothing to summarize" without
falling through to an unrelated tool.

Sources, in the order they win when a turn names more than one:

    git diff        a .patch/.diff path, or pasted unified-diff text
    URL             a <URL_1> payload slot or an http(s) link
    file/folder     a <PATH_1> slot or an existing path in the sentence
    pasted text     <TEXT_1>/<CODE_1>/<TRACE_1> spans
    bash stdout     the last_bash_stdout session referent

Every source is read through a layer that already owns the risk: files
through organ.summarize's format decoders (pdftotext for a PDF), the web
through ``web_fetch._fetch`` (so a replayed benchmark fixture is used and
the request never leaves the machine in replay), and bash output through
the journaled referent table.  Nothing here invents content: the answer is
organ.summarize's selection of the source's own lines.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re

#: "summarize" and its family: the verb that makes a turn a summarization.
_CUE_RE = re.compile(
    r"\b(?:summari[sz](?:e|ed|es|ing)|summar(?:y|ies)|tl;?dr|"
    r"highlights?|key points?|action items?|takeaways?|gist)\b", re.I)
#: A question about a pasted thing that wants its point, not a lookup.
_ASK_RE = re.compile(
    r"\b(?:what is this|what's this|what is it|asking for|one (?:short )?"
    r"paragraph|in a few lines|what does this)\b", re.I)
_ACTION_RE = re.compile(r"\baction items?\b|\btodos?\b|\btakeaways?\b|"
                        r"\bkey facts?\b", re.I)
_TOTAL_RE = re.compile(r"\bwhat does .{0,80}?\bsay\b.{0,20}?\b(?:total|amount|"
                       r"number|sum)\b|\bhow much\b|\bhow many\b", re.I)
_WHAT_ON_RE = re.compile(r"\bwhat(?:'s| is)\s+(?:on|at)\b", re.I)
_CHANGED_RE = re.compile(r"\bwhat changed\b|\bwhat's changed\b|"
                        r"\bwhat is changed\b|\bchanges?\b", re.I)
_LAST_OUT_RE = re.compile(
    r"\b(?:last|previous|that|this|the)\s+(?:bash\s+)?(?:output|stdout|"
    r"command output|result)\b", re.I)
_DIFF_HINT_RE = re.compile(r"\bdiff\b|\bpatch\b|\bchange[sd]?\b", re.I)


# ---------------------------------------------------------------------------
# The public entry point
# ---------------------------------------------------------------------------

def asks_summary(text: str) -> bool:
    return bool(_CUE_RE.search(text) or _ASK_RE.search(text))


def file_turn(path: str, text: str) -> dict:
    """One file in short: its own sentences."""
    _sum = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", "summarize")
    return _answer(text, _sum.summarize_path(path, root=os.path.dirname(path), query=text))


def summarize_turn(ctl, text: str, low: str = "") -> "dict | None":
    """Answer a summarization turn, or None when the turn is not one.

    A None result means the rest of the pipeline keeps the turn; a dict is
    final (a summary, or a clean refusal when a named source is missing).
    """
    payload = _payload(ctl)
    cue = bool(_CUE_RE.search(text) or _ASK_RE.search(text))
    diff = _diff_input(text, payload)
    url = _url_input(text, payload)
    path = _path_input(text, payload)
    paste = _paste_input(payload)
    bash = _bash_input(ctl, text)
    forced = bool(
        (url and _WHAT_ON_RE.search(text))
        or (path and _TOTAL_RE.search(text))
        or (diff and (cue or _CHANGED_RE.search(text)))
        or (paste and _ASK_RE.search(text)))
    if not cue and not forced:
        return None

    if diff is not None:
        return _answer(text, _summarize_diff(diff), "diff_summary")
    if url is not None:
        rows, why = _web_rows(ctl, url)
        if rows is None:
            return _abstain("web_unreachable", why or "the web layer failed")
        _sum = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'summarize')
        return _answer(text, _sum.summarize(_sum.from_web(url, rows),
                                           mode="auto", query=text))
    if path is not None:
        denied = _path_denied(ctl, text)
        if denied:
            return _abstain("access_denied", denied)
        if not os.path.exists(path):
            name = os.path.basename(path.rstrip("/")) or path
            return _abstain(
                "missing_input",
                "I could not find %s. Check the path, or paste the text and "
                "I will summarize that." % name,
                offers=["paste the text", "name another file"])
        _sum = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'summarize')
        return _answer(text, _sum.summarize_path(path, root=os.getcwd(),
                                                 query=text))
    if not paste and not bash:
        # "just the action items" after a file was read: the session's
        # journaled referent is the object, resolved before this turn.
        ref = _referent_source(ctl, text)
        if ref is not None:
            kind, value = ref
            _sum = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'summarize')
            if kind == "url":
                rows, why = _web_rows(ctl, value)
                if rows is None:
                    return _abstain("web_unreachable", why or "web failed")
                return _answer(text, _sum.summarize(
                    _sum.from_web(value, rows), mode="auto", query=text))
            if os.path.exists(value):
                return _answer(text, _sum.summarize_path(
                    value, root=os.getcwd(), query=text))
    if paste:
        _sum = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'summarize')
        slot = paste[0][0]
        body = "\n\n".join(piece for _slot, piece in paste)
        source = _sum.from_text(body, slot=slot)
        if _looks_like_diff(body):
            source = _sum.from_diff(body)
            mode = "diff_summary"
        else:
            mode = "auto"
        return _answer(text, _sum.summarize(source, mode=mode, query=text))
    if bash is not None:
        _sum = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'summarize')
        return _answer(text, _sum.summarize(_sum.from_bash(bash),
                                            mode="auto", query=text))
    if cue:
        # "summarize the last output" with no output behind it, or a
        # summarize verb with nothing attached: say what is missing.
        return _abstain(
            "missing_input",
            "There is nothing in this turn to summarize yet. Paste the text, "
            "name a file or URL, or run a command first.",
            offers=["paste the text", "name a file", "fetch a URL"])
    return None


def claims_payload(text: str, payload) -> bool:
    """Whether a summarize turn already carries its own input.

    Used before the referent offer: "summarize this: <TEXT_1>" has a real
    object in hand, so asking what "this" means would be a question the
    payload already answered.
    """
    if not (_CUE_RE.search(text or "") or _ASK_RE.search(text or "")):
        return False
    return bool(_paste_input(payload) or _diff_input(text, payload)
                or _url_input(text, payload) or _path_input(text, payload))


# ---------------------------------------------------------------------------
# Input resolution
# ---------------------------------------------------------------------------

def _payload(ctl):
    getter = getattr(ctl, "turn_payload", None)
    try:
        return getter() if callable(getter) else None
    except Exception:
        _fell_back()
        return None


def _spans(payload, *kinds):
    out = []
    for span in getattr(payload, "spans", ()) or ():
        if not kinds or span.kind in kinds:
            out.append(span)
    return out


def _inside(offset: int, spans) -> bool:
    return any(s.start <= offset < s.end for s in spans)


def _diff_input(text: str, payload):
    """A unified diff named by the turn: (diff_text, path_or_empty) or None."""
    spans = _spans(payload, "code", "pasted_text", "error_trace")
    for span in spans:
        if _looks_like_diff(span.text):
            return span.text, ""
    for cand in _path_candidates(text, payload):
        if cand.lower().endswith((".patch", ".diff")) and os.path.isfile(cand):
            try:
                with open(cand, encoding="utf-8", errors="replace") as fh:
                    body = fh.read()
            except OSError:
                continue
            if _looks_like_diff(body):
                return body, cand
    if _looks_like_diff(text) and (_DIFF_HINT_RE.search(text) or _CUE_RE.search(text)):
        return text, ""
    return None


def _summarize_diff(diff):
    body, path = diff
    _sum = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'summarize')
    if path:
        return _sum.summarize_path(path, query="diff summary")
    return _sum.summarize(_sum.from_diff(body), mode="diff_summary",
                          query="diff summary")


def _url_input(text: str, payload):
    spans = _spans(payload, "url")
    if spans:
        return spans[0].text
    m = re.search(r"https?://[^\s<>\"'`]+", text or "")
    return m.group(0).rstrip(".,;:!?") if m else None


def _path_candidates(text: str, payload):
    """Existing paths the turn names, outside any detached paste."""
    spans = _spans(payload)
    out = []
    for span in _spans(payload, "path"):
        out.append(span.text)
    for m in re.finditer(
            r"(?<![\w.@%+-])(?:~|\.{1,2})?/[A-Za-z0-9_.@%+-]+"
            r"(?:/[A-Za-z0-9_.@%+-]+)*"
            r"|[A-Za-z0-9_.@%+-]+(?:/[A-Za-z0-9_.@%+-]+)+", text or ""):
        if _inside(m.start(), spans):
            continue
        cand = os.path.expanduser(m.group(0).rstrip(".,;:!?"))
        if cand not in out:
            out.append(cand)
    return out


def _path_input(text: str, payload):
    for cand in _path_candidates(text, payload):
        if os.path.exists(cand):
            return cand
    # a named path that does not exist still owns the refusal: it is what
    # the turn asked to read
    if _CUE_RE.search(text or "") or _TOTAL_RE.search(text or ""):
        for cand in _path_candidates(text, payload):
            if os.path.splitext(cand)[1].lower() in _READABLE_EXT:
                return cand
    return None


_READABLE_EXT = frozenset("""
.md .markdown .txt .rst .py .pyi .rs .js .ts .tsx .go .java .c .h .cpp .hpp
.rb .sh .json .jsonl .toml .yaml .yml .xml .csv .tsv .sql .html .pdf .docx
.xlsx .pptx .odt .epub .gz .patch .diff .log .ini .cfg .conf .tex
""".split())


_INLINE_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could)\s+you\s+)?"
    r"(?:summari[sz]e|tl;?dr|give\s+me\s+(?:a\s+)?(?:tl;?dr|summary|highlights?|key\s+points?|bullets?|takeaways?)\s+(?:of|for)?)"
    r"(?:\s+(?:this|the\s+following|below|text|paragraph|passage))?"
    r"\s*[:\-–—]\s*",
    re.I,
)


def _paste_input(payload):
    """[(slot, text)] for detached pasted spans, or []."""
    out = []
    for span in _spans(payload, "pasted_text", "code", "error_trace"):
        if span.text.strip():
            out.append((span.placeholder.strip("<>"), span.text))
    if len(out) > 1 and any(len(text) >= 200 for _slot, text in out):
        # The detacher splits the request into typed runs, so a leftover
        # instruction ("One short paragraph.", "release notes:") can arrive
        # as its own pasted_text span beside the real paste.  When a large
        # span exists it is the content; the short runs are the sentence
        # around it.
        out = [(slot, text) for slot, text in out if len(text) >= 200]
    elif len(out) > 1:
        # Fragmented single-line paste (e.g. "summarize this: <sentences>"):
        # reconstruct the unbroken text from payload.original so mid-word
        # slices are never summarized.
        orig = getattr(payload, "original", "") or ""
        if orig:
            m = _INLINE_PREFIX_RE.match(orig)
            body = orig[m.end():].strip() if m else orig.strip()
            if body:
                return [("TEXT_1", body)]
    cleaned = []
    for slot, text in out:
        body = text.lstrip(" \t\r\n:;,.-")
        if body.strip():
            cleaned.append((slot, body))
    return cleaned


def _bash_input(ctl, text: str):
    if not _LAST_OUT_RE.search(text or ""):
        return None
    try:
        from core_py.session_referents import session_table
        table = session_table(ctl)
        fresh = getattr(table, "_fresh", lambda _s: False)
        if fresh("last_bash_stdout") and table.last_bash_stdout:
            return table.last_bash_stdout
    except Exception:
        _fell_back()
        return None
    return None


def _referent_source(ctl, text: str):
    """(kind, value) of the last file/URL this session touched, or None."""
    try:
        from core_py.session_referents import session_table
        table = session_table(ctl)
        fresh = getattr(table, "_fresh", lambda _s: False)
    except Exception:
        _fell_back()
        return None
    wants_url = re.search(r"\b(?:source|link|url|page|result|site)\b",
                          text or "", re.I)
    wants_file = re.search(r"\b(?:file|document|doc|folder|path)\b",
                           text or "", re.I)
    if wants_url and not wants_file:
        order = (("url", table.last_url), ("file", table.last_file))
    else:
        order = (("file", table.last_file), ("url", table.last_url))
    for kind, value in order:
        if value and fresh("last_" + kind):
            return kind, value
    return None


def _path_denied(ctl, text: str):
    check = getattr(ctl, "_path_request_denied", None)
    if not callable(check):
        return None
    try:
        return check(text, tool="docs", action="read")
    except Exception:
        _fell_back()
        return None


def _looks_like_diff(text: str) -> bool:
    return bool(re.search(r"(?m)^(?:diff --git |@@ -\d|--- a/|\+\+\+ b/)",
                          text or ""))


# ---------------------------------------------------------------------------
# Web
# ---------------------------------------------------------------------------

def _web_rows(ctl, url: str):
    """(rows, why) from the existing web layer's single network call."""
    policy = getattr(ctl, "policy", None)
    if policy is not None:
        try:
            ok, note = policy.allowed(getattr(ctl, "user", ""), {
                "kind": "web", "tool": "web", "action": "query",
                "mutation": False})
        except Exception:
            _fell_back()
            ok, note = True, None
        if not ok:
            return None, note or "this workspace does not allow web access"
    try:
        import web_fetch as wf
    except ImportError:
        return None, "the web layer is not available here"
    try:
        data = wf._fetch(url)
        rows = wf._rows(data)
    except Exception as exc:
        _fell_back()
        return None, "web unreachable: %s" % (str(exc) or exc.__class__.__name__)
    out = []
    for row in rows:
        content = str(row.get("content") or row.get("snippet") or "")
        if not content.strip():
            continue
        out.append({"title": str(row.get("title") or ""),
                    "url": str(row.get("url") or url),
                    "content": content})
    if not out:
        return None, "no web results for %s" % url
    return out, None


# ---------------------------------------------------------------------------
# Answer shape
# ---------------------------------------------------------------------------

def _answer(text: str, summary, mode: str = "") -> dict:
    _sum = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'summarize')
    mode = mode or summary.mode
    grounding = _sum.verify(summary)
    out = {"status": "done", "tool": "summarize", "action": mode,
           "mode": mode, "value": _sum.render(summary),
           "grounding": grounding, "stats": summary.stats}
    if summary.notes:
        out["summary_notes"] = "; ".join(summary.notes)
    return out


def _abstain(reason: str, advice: str, offers=None) -> dict:
    out = {"status": "abstain", "tool": "summarize", "reason": reason,
           "advice": advice}
    if offers:
        out["offers"] = list(offers)
    return out
