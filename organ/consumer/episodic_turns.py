"""episodic submodule: episodic_turns (split of consumer_episodic.py)."""
from core_py.loud import fell_back as _fell_back
import math
import re

try:
    from . import consumer_calendar as CAL
    from .consumer_text import (DATE, _rs_stem_hits_many, content_words,
                                ranked_spans, token_stem)
    from .consumer_aggregate import (aggregate_answer, archive_spans,
                                     aggregate_intent, demand)
    from . import ledger as LED
except ImportError:  # loaded flat (script/test path inserts the package dir)
    import consumer_calendar as CAL
    from consumer_text import (DATE, _rs_stem_hits_many, content_words,
                               ranked_spans, token_stem)
    from consumer_aggregate import (aggregate_answer, archive_spans,
                                    aggregate_intent, demand)
    import ledger as LED

_SESSION_RE = re.compile(r"^#\s+Session\s+(\S+)\s*-\s*(.+?)\s*$", re.M)

_TURN_RE = re.compile(r"^##\s+(?:\d+\s+)?([A-Za-z]+)\s*\((.*)\)\s*$", re.M)

_FILE_HDR_RE = re.compile(r"^###\s+(\S+)\s+\(([^)]*)\)\s*$", re.M)

_DATE_IN_TEXT = re.compile(
    r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b"
    r"|\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")

def _date_key(text):
    """(y, m, d) from the first date in text, or None.

    The archive's session stamps are the only clock an episodic question
    can be ordered by, so a turn without one is honestly undated rather
    than assigned today.
    """
    return CAL.parse_ref(text)

_ASST_VOICE = re.compile(
    r"\b(?:i'?d be happy to|happy to help|here are|here'?s|let me know|"
    r"hope (?:this|that) helps|great question|you'?re welcome|feel free|"
    r"would you like|is there anything)\b", re.I)

_TOKEN_RE = re.compile(r"[a-z0-9']+")

_LIST_MARK_RE = re.compile(r"\s*(?:\d{1,3}[.)]|[-*+])\s")

_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|my|me|we|our)\b")

_SECOND_PERSON_RE = re.compile(r"\b(?:you|you're|you've|your|yours)\b")

_SPEAKER_ASST_RE = re.compile(
    r"\b(?:remind me|you (?:told|said|recommended|suggested|mentioned)|"
    r"your (?:previous|earlier|last)? ?(?:answer|response|list|table|"
    r"message|recommendation)s?|"
    r"what did you|our (?:previous|last) (?:chat|conversation))\b", re.I)

_SPEAKER_USER_RE = re.compile(r"\b(?:i|my|me|mine|we|our)\b", re.I)

def _lit_positions(hay, needle):
    """Non-overlapping literal match starts: what finditer returns for
    re.escape(needle), without compiling a pattern per word."""
    out = []
    if not needle:
        return out
    i = hay.find(needle)
    while i >= 0:
        out.append(i)
        i = hay.find(needle, i + len(needle))
    return out

def _guess_speaker(text):
    """Who likely wrote an excerpt that lost its heading.

    The turn heading carries the speaker, but the retrieved window can start
    inside a long turn and drop it. A conservative read of the voice
    recovers the common case: assistant boilerplate plus more second-person
    than first-person address is the assistant; a plainly first-person
    statement is the person. Anything mixed stays unknown rather than
    guessing a side.
    """
    low = text.lower()
    first = len(_FIRST_PERSON_RE.findall(low))
    second = len(_SECOND_PERSON_RE.findall(low))
    if second > first and _ASST_VOICE.search(text):
        return "assistant"
    if first > second and not _ASST_VOICE.search(text):
        return "user"
    return ""

_SECTION_TURN_RE = re.compile(r">\s*\d+\s+([A-Za-z]+)\s+\((.*)\)\s*$")

_SECTION_SESSION_RE = re.compile(r"^Session\s+(\S+)")

def _section_turn(sec, text):
    """Turn fields from a section's own heading chain, not from its excerpt."""
    name = str(sec.get("section") or "")
    m = _SECTION_TURN_RE.search(name)
    speaker = m.group(1).lower() if m else ""
    stamp = m.group(2).strip() if m else ""
    sm = _SECTION_SESSION_RE.match(name)
    session = sm.group(1) if sm else ""
    if not speaker:
        # the heading is inside the section text when the section starts at
        # the turn; read it there before giving up on the role
        head = _TURN_RE.search(text[:600])
        if head:
            speaker = head.group(1).lower()
            stamp = head.group(2).strip()
    return {"session": session, "speaker": speaker,
            "date": _date_key(stamp) or _date_key(name[:400]),
            "date_text": stamp}

def _sections_of(ctx):
    """The archive's section table as (file, start, end, section) tuples."""
    if isinstance(ctx, dict):
        cached = ctx.get("_sections_t")
        if cached is not None:
            return cached
    secs = (ctx or {}).get("sections") or []
    out = [(s.get("file"), int(s.get("start", 0)), int(s.get("end", 0)),
            str(s.get("section") or "")) for s in secs
           if isinstance(s, dict)]
    if isinstance(ctx, dict):
        ctx["_sections_t"] = out
    return out

def _expand_span(tx, fname, ctx):
    """The full section a retrieved excerpt came from, or None.

    Retrieval returns a byte window: the excerpt usually starts in the
    middle of a turn, so the role heading and the date are gone and the
    fragment reads as if nobody said it. The section table holds the exact
    range and heading of every section, so a fragment is matched back by
    its own text and the turn is returned whole.
    """
    doc = (ctx or {}).get("doc")
    secs = _sections_of(ctx)
    if doc is None or not secs:
        return None
    body = tx.split("\n", 1)[1] if tx.startswith("### ") else tx
    probe = " ".join(body.split())[:70]
    if len(probe) < 12:
        return None
    for sec_file, start, end, name in secs:
        if fname and sec_file and sec_file != fname:
            continue
        try:
            raw = doc[start:end]
        except Exception:
            _fell_back()
            continue
        text = (raw.decode("latin-1") if isinstance(raw, (bytes, bytearray))
                else str(raw))
        flat = " ".join(text.split())
        if probe in flat:
            return {"file": sec_file, "start": start, "end": end,
                    "section": name, "text": text}
    return None

