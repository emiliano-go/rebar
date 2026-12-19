"""The preference branch of the consumer: transcript -> profile -> answer.

The consumer already reads a transcript turn by turn for episodic questions,
but a preference question is not asking for one turn: it asks for advice
shaped by everything the person said. This branch recognises that question
shape, mines the person's whole profile from the archive, selects what the
question is about, plans the criteria an answer must meet, and composes the
reply. It returns None when it has nothing better than the existing paths,
so a non-preference question or a thin archive falls through unchanged.

Only user turns are read into the profile, the profile lives in memory for
this request, and it is keyed by user id (``ctx["user"]`` when the caller
carries one; the archive itself is per user in this deployment).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

try:
    from .preference_profile import (ProfileMiner, ProfileStore, Turn,
                                     select)
    from .preference_plan import build_plan, compose_with_repair, question_focus
except ImportError:                      # flat import path
    from preference_profile import (ProfileMiner, ProfileStore, Turn,
                                    select)
    from preference_plan import build_plan, compose_with_repair, question_focus

# ---- transcript parsing ------------------------------------------------

_SESSION_HDR = re.compile(r"(?m)^#\s+(.+?)\s*$")
_TURN_HDR = re.compile(r"(?m)^##\s+(?:\d+\s+)?([A-Za-z]+)\s*\((.*)\)\s*$")
_DATE = re.compile(
    r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b"
    r"|\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")
_ROLE = {"user": "user", "human": "user", "assistant": "assistant",
         "ai": "assistant", "system": "system"}

MAX_TURNS = 4000
MAX_CHARS = 2_000_000


def _date_key(text):
    """First date in text as YYYY-MM-DD, or '' (undated stays undated)."""
    m = _DATE.search(str(text or ""))
    if not m:
        return ""
    y, mo, d = (m.group(1), m.group(2), m.group(3))
    if y is None:
        y, mo, d = m.group(6), m.group(4), m.group(5)
        y = int(y)
        y = y + 2000 if y < 100 else y
    return "%04d-%02d-%02d" % (int(y), int(mo), int(d))


def _as_text(raw):
    if isinstance(raw, (bytes, bytearray)):
        return raw.decode("latin-1", "replace")
    return str(raw or "")


def _drop_archive_header(text):
    # ingest prepends "### filename (kind)" to every section chunk
    if text.startswith("### "):
        _, _, rest = text.partition("\n")
        return rest
    return text


@dataclass
class _Piece:
    text: str
    source: str
    session_hint: str = ""
    date_hint: str = ""


def _parse_piece(piece, out, counters, session_ids):
    text = _drop_archive_header(piece.text)
    if not text.strip():
        return
    session = piece.session_hint
    date = piece.date_hint
    m = _SESSION_HDR.search(text)
    if m:
        head = m.group(1)
        sm = re.match(r"(.+?)\s+-\s+(.+)$", head)
        if sm:
            session = session or sm.group(1).strip()
            date = date or _date_key(sm.group(2))
        else:
            session = session or head.strip()
    if session and session not in session_ids:
        session_ids[session] = len(session_ids)
    sidx = session_ids.get(session, 0)

    heads = list(_TURN_HDR.finditer(text))
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[h.end():end].strip()
        if not body:
            continue
        role = _ROLE.get(h.group(1).lower(), h.group(1).lower())
        turn_date = _date_key(h.group(2)) or date
        counters[sidx] = counters.get(sidx, -1) + 1
        out.append(Turn(role=role, content=body, session=sidx,
                        index=counters[sidx], date=turn_date,
                        source=piece.source))
        if len(out) >= MAX_TURNS:
            return


def turns_from_ctx(ctx):
    """Every turn in the archive, in order, with session/date/source.

    Sections are read one by one (the archive is a virtual document, so a
    slice costs only the sections it covers). When a section is a whole
    session it is split on its turn headings; when the archive declared no
    sections at all, the document is read as one transcript under a bounded
    slice. A non-dialogue archive simply yields no turns.
    """
    ctx = ctx or {}
    doc = ctx.get("doc")
    if doc is None:
        return []
    pieces = []
    for sec in ctx.get("sections") or []:
        try:
            start, end = int(sec.get("start", 0)), int(sec.get("end", 0))
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        name = str(sec.get("section") or "")
        sm = re.search(r"\bSession\s+(\S+)", name)
        pieces.append(_Piece(_as_text(doc[start:end]),
                             str(sec.get("file") or ""),
                             sm.group(1) if sm else "",
                             _date_key(name[-40:])))
    if not pieces:
        try:
            raw = doc[:MAX_CHARS]
        except Exception:
            return []
        pieces.append(_Piece(_as_text(raw), ""))
    out, counters, session_ids = [], {}, {}
    for piece in pieces:
        _parse_piece(piece, out, counters, session_ids)
        if len(out) >= MAX_TURNS:
            break
    return out


# ---- question shape ----------------------------------------------------

# Advice-seeking shapes: what to buy/do/use, any tips, help me decide.
# Ordinary English, not a benchmark's phrasing.
_ADVICE = re.compile(
    r"\b(?:recommend\w*|suggest\w*|advice|tips?|ideas?|thoughts|"
    r"what do you think|do you think|should i|what should|how should|"
    r"where (?:can|could|should) i|help me (?:choose|decide|pick)|"
    r"looking for|trying to decide|not sure (?:which|what|whether|how)|"
    r"which (?:one )?to choose|reason for|could there be|any good|"
    r"worth (?:it|buying)|is it worth|would it be (?:a )?good idea|"
    r"do you have any|got any|what would you|how do i|how can i|how to|"
    r"best way to|help with)\b", re.I)

# Shapes that are about the past record, not about advice. A transcript often
# contains both ("can you recommend what I did last year?"), and the memory
# paths own the past.
_RECALL = re.compile(
    r"\b(?:what did i|did i (?:say|mention|tell)|when did i|remind me|"
    r"what was|which .* did i|how many|how much|how long ago|how often|"
    r"last time|previously|you (?:recommended|suggested)|"
    r"do i (?:like|prefer|own)|have i|am i|was i|where did i|who did i|"
    r"what'?s my|what is my)\b", re.I)


def is_preference_question(q):
    """True when the question asks for advice rather than for a past fact."""
    q = str(q or "")
    return bool(_ADVICE.search(q)) and not _RECALL.search(q)


# ---- the branch --------------------------------------------------------

def _user_id(ctx):
    for key in ("user", "owner", "tenant", "user_id"):
        value = (ctx or {}).get(key)
        if value:
            return str(value)
    return "default"


def _flag(name, default=True):
    """A kill switch in the house style: empty/unset keeps the default;
    0/off/false/no disables; any other value enables."""
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() not in {"0", "off", "false", "no"}


def profile_for_ctx(ctx, user=None, miner=None):
    """Mine this archive into a per-user ProfileStore (in memory only)."""
    user = user or _user_id(ctx)
    store = ProfileStore(user)
    turns = turns_from_ctx(ctx)
    miner = miner or ProfileMiner()
    store.add(miner.mine(turns, user=user), user=user)
    return store


def _debug(record):
    """Append one JSON line of pipeline detail when REBAR_PREF_DEBUG names a file.

    Diagnostics only: unset (the default) does nothing, and a write failure
    must never break an answer.
    """
    path = os.environ.get("REBAR_PREF_DEBUG")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _evidence_span(items):
    if not items:
        return None
    first = items[0]
    return (" ".join(str(first.quote).split())[:200], first.source or "")


# Event kinds the Rust organ reports -> profile families. The mapping is
# about what a statement is (a stance, a thing owned, a thing done), not
# about any question's vocabulary.
_EVENT_FAMILY = {
    "preference": "preference", "dislike": "dislike",
    "attribute": "possession", "state": "possession",
    "update": "preference", "money": "possession",
    "duration": "possession", "count": "possession", "event": "activity",
    "recurrence": "activity", "date": "mention",
}


def rust_items(ctx, limit=60):
    """Profile items mined by the Rust event organ, or [].

    The Rust organ reads every turn once into dated claims (attribute, value,
    speaker, provenance) and returns the person's own claims newest first.
    Here they become the same ProfileItem shape the in-process miner emits,
    so selection and composition stay one code path. Fail-open: an organ that
    is absent or errors contributes nothing and the Python profile stands.
    """
    # Rollout gate: the Rust profile is opt-in until a deployment has
    # measured it on its own corpus. Off by default, so the Python profile
    # is exactly what it was on a binary without the event organ.
    if os.environ.get("REBAR_EVENT_PROFILE", "").lower() not in ("1", "true", "yes"):
        return []
    rust = (ctx or {}).get("rust")
    if rust is None or not hasattr(rust, "events"):
        return []
    try:
        rep = rust.events("claims", "", k=limit)
    except Exception:
        return []
    if not isinstance(rep, dict):
        return []
    out = []
    for n, e in enumerate(rep.get("events") or []):
        if not isinstance(e, dict):
            continue
        # Only stance claims: an attribute event ("one thing that's still
        # unclear to me is ...") is not a preference and would crowd the
        # profile with noise the answer composer then has to ignore.
        if str(e.get("kind") or "") not in ("preference", "update"):
            continue
        value = clean_value(str(e.get("value") or ""))
        if not value or not content_tokens(value) or is_meta(value):
            continue
        family = _EVENT_FAMILY.get(str(e.get("kind") or ""), "mention")
        quote = " ".join(str(e.get("text") or "").split())[:240]
        attr = str(e.get("attribute") or "")
        out.append(ProfileItem(
            item_id="r%03d" % n, kind=family, topic=topic_key(value),
            value=value,
            polarity=(-1 if family == "dislike" else
                     (int(e.get("polarity") or 1) if family != "mention" else 0)),
            strength=0.65 if family in ("preference", "dislike") else 0.45,
            context=context_of(quote), quote=quote,
            entities=tuple(entities(quote)),
            terms=tuple(dict.fromkeys(content_tokens(value)
                                      + content_tokens(attr)
                                      + content_tokens(quote))),
            session=int(e.get("turn") or 0), turn=int(e.get("turn") or 0),
            date=str(e.get("date") or ""),
            source=str(e.get("section") or "")))
    return out


def answer_preference(q, ctx, L=None):
    """Answer a preference question from the mined profile, or None.

    None is the contract that keeps this branch safe: the caller keeps its
    existing order whenever the archive is not a conversation, the question
    is not advice-seeking, or the profile is too thin to compose from.
    """
    if not _flag("REBAR_PREFERENCE", True):
        return None
    if not is_preference_question(q):
        return None
    turns = turns_from_ctx(ctx)
    user_turns = [t for t in turns if t.role == "user"]
    if len(user_turns) < 2:
        return None
    user = _user_id(ctx)
    store = ProfileStore(user)
    mined = ProfileMiner().mine(turns, user=user)
    # The Rust event organ reads the same archive as structured claims; its
    # items join the in-process profile (same shape, same selection) instead
    # of replacing it. Empty when the organ is absent, so nothing changes
    # on a deployment without it.
    extra = rust_items(ctx)
    mined = mined + extra
    # Additive: the in-process miner's items were never superseded before,
    # and superseding the merged list silently drops the profile a
    # deployment already had. The organ's items join it under their own ids.
    store.add(mined, user=user)
    items = store.items(user)
    if not items:
        return None
    focus = question_focus(q)
    selected = select(items, q, k=8, focus=focus)
    if not selected:
        return None
    plan = build_plan(selected, q)
    text = compose_with_repair(plan)
    _debug({"question": q, "user": user, "focus": plan.focus,
            "items": [it.as_dict() for it in selected],
            "profile": [it.as_dict() for it in items],
            "criteria": [c.text for c in plan.criteria],
            "answer": text})
    if not text or len(text.split()) < 8:
        return None
    return ("answer", text[:1400], _evidence_span(selected))
