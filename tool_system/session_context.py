"""Session context carry-over: preamble, referent resolution, durable store.

Problem: DSH re-sends full history each turn, but the deterministic engine
only ever saw the LAST user message, so "the second one" / "remove it"
had no referent. This module (a) builds a compact preamble of the last
turns, (b) rewrites ordinals/pronouns in the current message to the
entity they refer to (rule-based, conservative, no second model), and
(c) persists per-session turns to .rebar/session_context.json so the
organ (tools/learn_cmd.py::get_session_context) and future turns share
the same memory.
"""
import hashlib
import json
import os
import re
import time

STORE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), ".rebar", "session_context.json")
MAX_TURNS = 20

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10}
_ORDINAL_RE = re.compile(
    r"\bthe\s+(first|second|third|fourth|fifth|sixth|seventh|eighth|"
    r"ninth|tenth|\d+(?:st|nd|rd|th)?)\s+(?:one|item|entry|result|"
    r"record|thing)\b", re.I)
_PRONOUN_RE = re.compile(r"\b(?:it|that|this|them|those|that one|"
                         r"this one|the one)\b", re.I)
_ADD_RE = re.compile(r"\b(?:add|buy|order|get|put)\s+([A-Za-z][\w-]*)",
                     re.I)
_LIST_ITEM_RE = re.compile(
    r"(?:item:\s*|title:\s*|\*\*item:\*\*\s*|`)([A-Za-z][\w-]*)", re.I)
_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.+?)\s*$", re.M)


def _text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else
                        str(p) for p in content)
    return str(content or "")


def _clean(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:240]


def compact_preamble(messages, limit=5):
    """Last `limit` real turns as 'role: text' lines (harness noise out)."""
    turns = []
    for m in messages or []:
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ("user", "assistant"):
            continue
        text = _clean(_text_of(m.get("content")))
        if not text or "rebartools." in text or text.startswith("<"):
            continue
        turns.append((role, text))
    return turns[-limit:]


def candidates(turns):
    """Ordered candidate entities from prior turns, deduped, order kept."""
    out, seen = [], set()
    for role, text in turns:
        found = []
        if role == "user":
            found += _ADD_RE.findall(text)
        for m in _LIST_ITEM_RE.finditer(text):
            found.append(m.group(1))
        if role == "assistant":
            for b in _BULLET_RE.findall(text):
                w = re.split(r"\s+", b.strip(" `*"))[0]
                if w and re.fullmatch(r"[A-Za-z][\w-]*", w):
                    found.append(w)
        for w in found:
            k = w.lower()
            if k not in seen:
                seen.add(k)
                out.append(w)
    return out


def resolve_referent(text, turns):
    """Rewrite an ordinal/pronoun in `text` to its referent.

    Conservative: no candidates / no ordinal match -> text unchanged.
    "what is the second one" -> "what is bread" when candidates are
    [milk, bread]. Pronouns ("remove it") -> the most recent candidate.
    """
    cands = candidates(turns)
    if not cands or not text:
        return text

    def ordinal_n(word):
        w = word.lower()
        if w in ORDINALS:
            return ORDINALS[w]
        m = re.match(r"(\d+)", w)
        return int(m.group(1)) if m else None

    def sub_ordinal(m):
        n = ordinal_n(m.group(1))
        if n is None or not (1 <= n <= len(cands)):
            return m.group(0)
        return cands[n - 1]

    new, n = _ORDINAL_RE.subn(sub_ordinal, text)
    if n:
        return new
    # plain "second one" without "the"
    m = re.search(r"\b(first|second|third|fourth|fifth|\d+(?:st|nd|rd|th))"
                  r"\s+(?:one|item|entry|result)\b", text, re.I)
    if m:
        nn = ordinal_n(m.group(1))
        if nn and 1 <= nn <= len(cands):
            return text[:m.start()] + cands[nn - 1] + text[m.end():]
    if _PRONOUN_RE.search(text):
        return _PRONOUN_RE.sub(cands[-1], text, count=1)
    return text


def session_id_for(headers, messages):
    """Stable id: explicit header wins, else hash of first user turn."""
    if headers is not None:
        for name in ("X-Session-Id", "X-Dsh-Session", "X-Conversation-Id"):
            try:
                v = headers.get(name)
            except Exception:
                v = None
            if v:
                return str(v)[:64]
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "user":
            t = _clean(_text_of(m.get("content")))
            if t:
                return "h" + hashlib.sha1(t.encode()).hexdigest()[:12]
    return "default"


def _load():
    try:
        with open(STORE) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save(data):
    try:
        os.makedirs(os.path.dirname(STORE), exist_ok=True)
        tmp = STORE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, STORE)
    except Exception:
        pass


def record_turn(session_id, user_text, assistant_text):
    """Append one turn durably; keep the last MAX_TURNS per session."""
    if not session_id:
        return
    data = _load()
    rows = data.get(session_id) or []
    rows.append({"user": _clean(user_text),
                 "assistant": _clean(assistant_text), "ts": time.time()})
    data[session_id] = rows[-MAX_TURNS:]
    _save(data)


def stored_turns(session_id, limit=5):
    """Last `limit` (role, text) pairs for the organ / later turns."""
    rows = (_load().get(session_id) or [])[-limit:]
    out = []
    for r in rows:
        if r.get("user"):
            out.append(("user", r["user"]))
        if r.get("assistant"):
            out.append(("assistant", r["assistant"]))
    return out
