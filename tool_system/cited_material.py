"""Cited-material memory: what each answer actually quoted, kept for follow-ups.

Problem: the engine answers a question from an archive passage or from web
hits, then forgets the material - only `_last_ask` survives, and the message
text never comes back - so a follow-up ("more in depth", "simpler", "an
example") has nothing to elaborate on and falls through to a fresh search of
the literal phrase.

This module keeps, per user and turn, a bounded snapshot of the material an
answer was built from: the passages actually quoted (archive: file + section
+ text; web: title + url + snippet), the citations shown, and the query that
produced them. It is memory only. It never rewrites an answer, never routes,
and never decides what a follow-up means: a follow-up handler reads the
material back with `cited_material(user, turns_back=1)` and makes that call
elsewhere.

The store is .rebar/cited_material.json, beside the session store, so a
snapshot survives a restart. Each user keeps the last MAX_TURNS turns, oldest
dropped first, and every entry is clipped to the caps below. Only what was
quoted or cited is stored - never a paraphrase, and never a record list
unless that list was the answer.
"""
from core_py.loud import fell_back as _fell_back
import copy
import json
import os
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# beside session_context.STORE (.rebar/session_context.json)
STORE = os.path.join(REPO, ".rebar", "cited_material.json")

MAX_TURNS = 5            # per user; at least 3 required, oldest dropped first
MAX_USERS = 200          # least recently used user dropped beyond this
MAX_PASSAGES = 5         # per entry
MAX_PASSAGE_CHARS = 800  # per passage text / web snippet
MAX_CITATIONS = 5        # per entry
MAX_CITATION_CHARS = 240  # per citation line
MAX_QUERY_CHARS = 240    # the query that produced the material
MAX_ENTRY_CHARS = 6000   # hard per-entry cap, trailing passages dropped

_LOCK = threading.Lock()
_LOCAL = threading.local()


def _key(user):
    return str(user or "default").strip()[:64] or "default"


def _clip(text, limit):
    """(clipped text, was it cut) - a cap, never a rewrite."""
    text = "" if text is None else str(text)
    if len(text) <= limit:
        return text, False
    return text[:limit], True


def _load():
    """The store as {user: [entry, ...]}; a broken file reads as empty."""
    try:
        with open(STORE) as f:
            data = json.load(f)
    except FileNotFoundError:      # nothing there yet
        return {}
    except Exception:
        _fell_back()
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for user, rows in data.items():
        if isinstance(rows, list):
            out[str(user)] = [r for r in rows if isinstance(r, dict)]
    return out


def _save(data):
    try:
        folder = os.path.dirname(STORE)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = STORE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, STORE)
    except Exception:
        _fell_back()
        pass


def _cap_entry(entry):
    """Clip one entry to the caps; the shape stays the same for every turn."""
    passages = []
    for p in (entry.get("passages") or [])[:MAX_PASSAGES]:
        if not isinstance(p, dict):
            continue
        p = dict(p)
        cut = False
        if p.get("kind") == "web":
            for field, limit in (("title", MAX_CITATION_CHARS),
                                 ("url", MAX_CITATION_CHARS),
                                 ("snippet", MAX_PASSAGE_CHARS)):
                p[field], was_cut = _clip(p.get(field), limit)
                cut = cut or was_cut
            for field in ("title", "url", "snippet"):
                p.setdefault(field, "")
        else:
            p["kind"] = "archive"
            for field, limit in (("file", MAX_CITATION_CHARS),
                                 ("section", MAX_CITATION_CHARS),
                                 ("text", MAX_PASSAGE_CHARS)):
                p[field], was_cut = _clip(p.get(field), limit)
                cut = cut or was_cut
        p["truncated"] = bool(p.get("truncated")) or cut
        passages.append(p)
    citations = []
    for c in (entry.get("citations") or [])[:MAX_CITATIONS]:
        c, _cut = _clip(c, MAX_CITATION_CHARS)
        if c:
            citations.append(c)
    query, _cut = _clip(entry.get("query"), MAX_QUERY_CHARS)
    out = {"query": query,
           "tool": str(entry.get("tool") or ""),
           "passages": passages,
           "citations": citations,
           "ts": float(entry.get("ts") or time.time())}
    evidence = [e for e in (entry.get("evidence") or []) if isinstance(e, dict)]
    if evidence:
        out["evidence"] = evidence[:MAX_PASSAGES]
    # hard entry cap: the per-field caps compose, and this keeps the total
    # bounded even if they change; the oldest-last passage is what goes
    while out["passages"] and len(json.dumps(out)) > MAX_ENTRY_CHARS:
        out["passages"].pop()
    return out


def record(user, query, tool, passages, citations, evidence=None):
    """Append one bounded snapshot for `user`; the oldest turn drops first.

    Callers pass only what the answer actually quoted or cited: a passage the
    engine did not use is not material, and a records list is not a passage
    unless that list was the answer. Returns the stored entry (capped) or
    None when there was nothing to store.
    """
    key = _key(user)
    entry = _cap_entry({"query": query, "tool": tool,
                        "passages": passages, "citations": citations,
                        "evidence": evidence or [],
                        "ts": time.time()})
    if not entry["passages"] and not entry["citations"]:
        return None
    with _LOCK:
        data = _load()
        rows = list(data.get(key) or [])
        rows.append(entry)
        data[key] = rows[-MAX_TURNS:]
        if len(data) > MAX_USERS:
            oldest = sorted(
                data, key=lambda u: (data[u][-1].get("ts", 0)
                                     if data[u] else 0))
            for u in oldest[:len(data) - MAX_USERS]:
                del data[u]
        _save(data)
    return copy.deepcopy(entry)


def cited_material(user, turns_back=1):
    """The material behind the answer `turns_back` turns ago, or None.

    turns_back=1 is the previous answer, 2 the one before it. A fresh user,
    a turn older than the bound, or a bad argument returns None. The shape is
    stable for every entry:
        {"query": str, "tool": "docs" | "web",
         "passages": [{"kind": "archive", "file", "section", "text",
                       "truncated"}
                      | {"kind": "web", "title", "url", "snippet",
                         "truncated"}],
         "citations": [str, ...], "ts": float}
    """
    if not isinstance(turns_back, int) or isinstance(turns_back, bool) \
            or turns_back < 1:
        return None
    rows = _load().get(_key(user)) or []
    if turns_back > len(rows):
        return None
    return copy.deepcopy(rows[-turns_back])


def _stash(note):
    _LOCAL.note = note


def take_stash():
    """Pop the turn-local material note; a later turn can never see it."""
    note = getattr(_LOCAL, "note", None)
    _LOCAL.note = None
    return note


def note_archive(query, spans, citations, answer_text=""):
    """Stash what one archive answer was built from.

    spans: (text, file, section) triples as the archive returned them, or
    4-tuples whose fourth item is a citation-metadata dict
    ({doc_id, version, start, end, section, text});
    citations: the citation strings the answer showed, in the same order
    (docs_layer._docs_source renders "file > section"). The section is read
    back out of the citation when the span did not carry one, so the stored
    passage says exactly where the shown citation says it came from.
    """
    cites = citations if isinstance(citations, list) else (
        [citations] if citations else [])
    passages = []
    evidence = []
    for i, span in enumerate(spans or []):
        if not isinstance(span, (list, tuple)) or len(span) < 3:
            continue
        text, file, section = span[0], span[1], span[2]
        meta = span[3] if len(span) > 3 and isinstance(span[3], dict) else {}
        cite = cites[i] if i < len(cites) else ""
        if not section and isinstance(cite, str) and ">" in cite:
            section = cite.split(">", 1)[1].strip()
        if not section:
            section = meta.get("section") or ""
        passage = {"kind": "archive", "file": file or "",
                   "section": section or "",
                   "text": text or answer_text}
        for field in ("doc_id", "version", "start", "end"):
            if meta.get(field) is not None:
                passage[field] = meta[field]
        passages.append(passage)
        ev = {k: meta.get(k) for k in
              ("doc_id", "version", "start", "end", "section", "text")}
        if ev.get("text") is None:
            ev["text"] = passage["text"]
        if ev.get("section") is None:
            ev["section"] = passage["section"]
        if ev.get("doc_id") is not None or ev.get("start") is not None:
            evidence.append(ev)
    _stash({"tool": "docs", "query": query, "passages": passages,
            "citations": cites, "evidence": evidence})


def note_web(query, hits, citations):
    """Stash what one web answer was built from.

    hits: the structured rows the lookup returned ({title, url, snippet});
    citations: the source lines the answer showed. A hit whose url is not in
    those lines was not shown, so it is not kept.
    """
    cites = citations if isinstance(citations, list) else (
        [citations] if citations else [])
    shown = "\n".join(str(c) for c in cites)
    passages = []
    for hit in hits or []:
        if not isinstance(hit, dict):
            continue
        url = str(hit.get("url") or "")
        if not url or (shown and url not in shown):
            continue
        passages.append({"kind": "web",
                         "title": str(hit.get("title") or ""),
                         "url": url,
                         "snippet": str(hit.get("snippet") or "")})
    _stash({"tool": "web", "query": query, "passages": passages,
            "citations": cites})


def record_from_stash(user, text, result):
    """Record the stashed material when `result` is the answer that used it.

    The stash is always consumed, so an abstained or overridden turn cannot
    leak its material into the next one. Returns the stored entry or None.
    """
    note = take_stash()
    if not note or not isinstance(result, dict):
        return None
    if result.get("status") not in ("done", "conflict"):
        return None
    if result.get("tool") != note.get("tool"):
        return None
    return record(user, note.get("query") or text, note["tool"],
                  note.get("passages") or [], note.get("citations") or [],
                  note.get("evidence") or [])
