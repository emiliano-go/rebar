"""Session context carry-over: preamble, referent resolution, durable store.

Problem: DSH re-sends full history each turn, but the deterministic engine
only ever saw the LAST user message, so "the second one" / "remove it"
had no referent. This module (a) builds a compact preamble of the last
turns, (b) rewrites ordinals/pronouns in the current message to the
entity they refer to (rule-based, conservative, no second model), and
(c) persists per-session turns to .rebar/session_context.json so the
organ (tools/learn_cmd.py::get_session_context) and future turns share
the same memory. Each stored row keeps the turn text, the tool that
answered it, the subject/entity and a timestamp, bounded at MAX_TURNS.

This memory only resolves what the person referred to (ordinals,
pronouns). It never answers a question about the archive's contents:
the archive and the tool pipeline remain the only source of answers.
"""
import copy
import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.parse

# The turn log is per deployment, not per checkout: tests, a second instance
# and the served API on one machine must not read each other's conversations.
# REBAR_SESSION_STORE names the file so each run can own one; the checkout
# default keeps a normal install working with no configuration.
STORE = os.environ.get("REBAR_SESSION_STORE") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".rebar", "session_context.json")
MAX_TURNS = 20
# Turns a conversation keeps and sessions the store keeps are harness caps:
# read at call time so a settings change applies without a restart, with the
# constants above as the fallback when core_py is not importable.
_EVICTED = 0


_BASE_MAX_TURNS = MAX_TURNS


def max_turns():
    # a caller that changed the constant (a suite proving the cap) made a
    # more specific decision than the settings file
    if MAX_TURNS != _BASE_MAX_TURNS:
        return MAX_TURNS
    try:
        from core_py import harness_caps
        return harness_caps.get("session_max_turns")
    except Exception:
        return MAX_TURNS


def max_sessions():
    try:
        from core_py import harness_caps
        return harness_caps.get("session_max_sessions")
    except Exception:
        return 512


def stats(user=None):
    """Live usage of the store against its caps, for a panel or health check."""
    data = _load(user)
    sessions = {k: v for k, v in data.items() if isinstance(v, list)}
    return {"store": store_path(user),
            "sessions": len(sessions),
            "turns": sum(len(v) for v in sessions.values()),
            "max_turns": max_turns(), "max_sessions": max_sessions(),
            "evicted_sessions": _EVICTED}

# One store file holds every workspace's sessions, so a session id alone is not
# an identity: two people (or two harnesses) can send the same X-Session-Id and
# the second would read the first's turns. The key is the pair, joined by a
# separator that session ids cannot contain, and every read names its user.
_KEY_SEP = "\x1f"


def _key(session_id, user=None):
    """The store key for one session, scoped to its user when one is named."""
    sid = str(session_id)
    return "%s%s%s" % (str(user), _KEY_SEP, sid) if user else sid


def _user_of(key):
    """The user a store key belongs to (None for a pre-scoping key)."""
    parts = str(key).split(_KEY_SEP, 1)
    return parts[0] if len(parts) == 2 else None


def _safe_user(user):
    """A workspace id that is one file name and cannot climb out of the dir.

    Percent-encoding, not substitution: "a@b" and "a-b" are different
    workspaces and used to share the file "a-b", so one of them could prune
    the other's sessions. An ordinary name (letters, digits, dot, dash) is
    unchanged, so existing stores keep their names.
    """
    name = urllib.parse.quote(str(user), safe="")
    name = name.strip(".-") or "_"
    return "_" if name in (".", "..") else name


def store_path(user=None):
    """The file one workspace's turns live in.

    A named user gets a file of its own beside the legacy store, so the
    isolation is a directory entry and not only a key convention: a reader
    that forgets to filter still cannot open another workspace's file by
    asking for its own. No user keeps the old single file, which is what the
    command-line readers and the suites that set STORE directly use.
    """
    if not user:
        return STORE
    return os.path.join(os.path.dirname(STORE), "session_context",
                        "%s.json" % _safe_user(user))

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10}
_ORDINAL_RE = re.compile(
    r"\bthe\s+(first|second|third|fourth|fifth|sixth|seventh|eighth|"
    r"ninth|tenth|\d+(?:st|nd|rd|th)?)\s+(?:one|item|entry|result|"
    r"record|thing)\b", re.I)
_PRONOUN_RE = re.compile(r"\b(?:it|that|this|them|those|that one|"
                         r"this one|the one)\b", re.I)
# A pronoun is only a referent in a sentence that acts on something. Without
# this, "what day is it today" had "it" rewritten to the last shopping item.
_ACTION_RE = re.compile(
    r"\b(?:add|buy|order|get|put|remove|delete|update|change|move|set|mark|"
    r"create|edit|cancel|complete|rename|schedule|book|log|record|drop)\b",
    re.I)
# A noun phrase, not one word: "add hair spray to my list" names the item
# "hair spray", and stopping at the first token resolved later turns to
# "hair". The lookahead is the conservative boundary (preposition, owner,
# article, punctuation, end).
_ADD_RE = re.compile(
    r"\b(?:add|buy|order|get|put|remove|delete)\s+"
    r"([A-Za-z][\w-]*(?:\s+[A-Za-z][\w-]*){0,3}?)"
    r"(?=\s+(?:to|on|in|into|for|at|from|with|and|my|our|the|a|an|too|"
    r"please)\b|[,.!?]|$)", re.I)
_LIST_ITEM_RE = re.compile(
    r"(?:item:\s*|title:\s*|\*\*item:\*\*\s*|`)([A-Za-z][\w-]*)", re.I)
_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.+?)\s*$", re.M)
# An ambiguity answer is itself a list of referents: "Which one do you mean:
# meeting with Ana (2026-12-18); meeting with Bob (2026-12-18)?" The person
# answers it with an ordinal ("the second one"), so the labels have to be
# candidates in the order they were shown.
_WHICH_RE = re.compile(r"which one do you mean:\s*(.+?)\s*(?:\?|$)", re.I)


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


def compact_preamble(messages, limit=5, drop_current=False):
    """Last `limit` real turns as 'role: text' lines (harness noise out).

    `drop_current` removes the turn being answered: the harness appends the
    current user message to `messages`, and keeping it would make the
    message its own referent ("add that" -> candidate "that").
    """
    msgs = list(messages or [])
    if drop_current:
        for i in range(len(msgs) - 1, -1, -1):
            m = msgs[i]
            if isinstance(m, dict) and m.get("role") == "user":
                del msgs[i]
                break
    turns = []
    for m in msgs:
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ("user", "assistant"):
            continue
        text = _clean(_text_of(m.get("content")))
        if not text or "rebartools." in text or text.startswith("<"):
            continue
        turns.append((role, text))
    return turns[-limit:]


def _flat_turns(turns):
    """(turn_index, role, text, subject) for pairs and stored rows alike.

    A stored row is one turn: its user text and assistant text share the
    index, and `subject` is the entity the engine actually recorded for it.
    """
    idx = 0
    for t in turns or []:
        if isinstance(t, dict):
            subj = t.get("subject")
            if t.get("user"):
                yield idx, "user", t["user"], subj
            if t.get("assistant"):
                yield idx, "assistant", t["assistant"], None
            idx += 1
        elif isinstance(t, (list, tuple)) and len(t) >= 2:
            yield idx, t[0], t[1], None
            idx += 1


# "add that to my list" must not make "that" an entity: a reference word is
# not a thing, and counting it would make the newest turn look ambiguous.
_NOT_ENTITY = {"that", "this", "it", "them", "those", "one", "the", "a", "an",
               "something", "anything", "more", "same"}


def _entity_ok(word):
    return bool(word) and word.split()[0].lower() not in _NOT_ENTITY


def _candidate_marks(turns):
    """(entity, turn_index) in order, deduped by entity, first mark wins."""
    marks, seen = [], set()
    for idx, role, text, subject in _flat_turns(turns):
        found = []
        if subject:
            found.append(subject)
        if role == "user":
            found += _ADD_RE.findall(text)
        for m in _LIST_ITEM_RE.finditer(text):
            found.append(m.group(1))
        if role == "assistant":
            for asked in _WHICH_RE.findall(text):
                found += [p.strip() for p in asked.split(";") if p.strip()]
            for b in _BULLET_RE.findall(text):
                w = re.split(r"\s+", b.strip(" `*"))[0]
                if w and re.fullmatch(r"[A-Za-z][\w-]*", w):
                    found.append(w)
        for w in found:
            k = w.lower()
            if _entity_ok(w) and k not in seen:
                seen.add(k)
                marks.append((w, idx))
    return marks


def candidates(turns):
    """Ordered candidate entities from prior turns, deduped, order kept."""
    return [w for w, _idx in _candidate_marks(turns)]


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
        if n is None:
            return m.group(0)
        # An ordinal counts the list the person is looking at, and the newest
        # turn is that list when it offers several (an ambiguity answer). It
        # only falls back to the running candidate order when the newest turn
        # cannot hold that position, so older behaviour is unchanged.
        marks = _candidate_marks(turns)
        newest = [w for w, i in marks if marks and i == marks[-1][1]]
        if newest and 1 <= n <= len(newest):
            return newest[n - 1]
        if not (1 <= n <= len(cands)):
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
        if nn:
            marks = _candidate_marks(turns)
            newest = [w for w, i in marks if marks and i == marks[-1][1]]
            pick = (newest[nn - 1] if newest and nn <= len(newest)
                    else cands[nn - 1] if nn <= len(cands) else None)
            if pick:
                return text[:m.start()] + pick + text[m.end():]
    # A pronoun is rewritten only when the sentence acts on something and the
    # newest turn holds exactly one candidate. Two items in the same turn are
    # ambiguous: guessing the last one would silently edit the wrong record,
    # so the text is left as today's behaviour leaves it.
    if _PRONOUN_RE.search(text) and _ACTION_RE.search(text):
        marks = _candidate_marks(turns)
        if marks:
            last_idx = marks[-1][1]
            newest = {w.lower() for w, i in marks if i == last_idx}
            if len(newest) == 1:
                return _PRONOUN_RE.sub(marks[-1][0], text, count=1)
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


_STORE_LOCK = threading.Lock()
# One read-modify-write of the store at a time. _STORE_LOCK alone only makes
# each open/parse and each write atomic, so two turns could both load the same
# rows and the second save silently dropped the first turn (measured: 3 of 40
# concurrent record_turn calls lost). Re-entrant because record_turn may be
# called from a turn that is itself re-entering the engine.
_STORE_MUTATE = threading.RLock()
_STORE_CACHE = {"key": None, "data": None}


@contextlib.contextmanager
def _file_lock(path):
    """Cross-process exclusion for one store's read-modify-write.

    The API process and the tool server both record turns for the same user
    now that the store is per workspace: an in-process lock cannot serialise
    them, and two writers that both loaded the same rows would drop one turn.
    """
    path = str(path) + ".lock"
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fh = open(path, "a+")
    locked = False
    try:
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
        except Exception:
            pass
        yield
    finally:
        if locked:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fh.close()


def _load(user=None):
    path = store_path(user)
    with _STORE_LOCK:
        try:
            st = os.stat(path)
            key = (path, st.st_ino, st.st_mtime_ns, st.st_size)
            if _STORE_CACHE["key"] == key and _STORE_CACHE["data"] is not None:
                return copy.deepcopy(_STORE_CACHE["data"])
            with open(path) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
            _STORE_CACHE["key"] = key
            _STORE_CACHE["data"] = data
            return copy.deepcopy(data)
        except Exception:
            _STORE_CACHE["key"] = None
            _STORE_CACHE["data"] = None
            return {}


def _prune_sessions(data):
    """Drop the oldest conversations past the cap; return how many went.

    Retention is a cap, not a suggestion: a store that grows with every
    session id it has ever seen is the memory leak this setting exists to
    bound. "Oldest" is the newest turn in each conversation, so an active
    long conversation is not evicted ahead of an idle one.
    """
    global _EVICTED
    cap = max_sessions()
    extra = len(data) - cap
    if extra <= 0:
        return 0

    def newest(rows):
        stamps = [float(r.get("ts") or 0) for r in rows or []
                  if isinstance(r, dict)]
        return max(stamps) if stamps else 0.0

    victims = sorted(data, key=lambda key: newest(data.get(key)))[:extra]
    for key in victims:
        data.pop(key, None)
    _EVICTED += len(victims)
    return len(victims)


def _save(data, user=None):
    if isinstance(data, dict):
        _prune_sessions(data)
    path = store_path(user)
    with _STORE_LOCK:
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".session-", suffix=".tmp",
                                      dir=parent or ".")
            # One encode and one write: json.dump issues a write per token
            # through the text wrapper, which measured ~4x slower than
            # serialising to a string first for this store.
            payload = json.dumps(data)
            with os.fdopen(fd, "w") as f:
                f.write(payload)
            os.replace(tmp, path)
            try:
                st = os.stat(path)
                _STORE_CACHE["key"] = (path, st.st_ino, st.st_mtime_ns,
                                       st.st_size)
                # The caller is done with `data` once _save returns (it is a
                # private copy from _load), and _load hands out copies again,
                # so keeping the object itself avoids a second full copy here.
                _STORE_CACHE["data"] = (data if isinstance(data, dict) else {})
            except Exception:
                _STORE_CACHE["key"] = None
                _STORE_CACHE["data"] = None
        except Exception:
            pass


def subject_from_result(result, user_text=""):
    """The entity a turn was about, from the engine's result or the text.

    The engine already names it ("changes": {"item": "hair spray"}), so the
    store keeps that rather than re-guessing the phrase later.
    """
    if isinstance(result, dict):
        changes = result.get("changes")
        if isinstance(changes, dict):
            for key in ("item", "title", "label", "name", "subject",
                        "value", "date"):
                v = changes.get(key)
                if isinstance(v, str) and v.strip():
                    return v.strip()[:80]
        for key in ("subject", "item", "title", "label"):
            v = result.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()[:80]
    m = _ADD_RE.search(user_text or "")
    # A reference phrase is not an entity: "remove the meeting" names nothing,
    # and storing "the meeting" as the turn's subject put it ahead of the real
    # candidates in the ambiguity answer, so "the second one" counted it too.
    if m and _entity_ok(m.group(1)):
        return m.group(1)
    return None


def record_turn(session_id, user_text, assistant_text, tool=None,
                subject=None, user=None):
    """Append one turn durably; keep the last MAX_TURNS per session.

    Each row is (turn text, tool, subject/entity, timestamp, owner). `user`
    is both the store scope and the row owner: the same session id from
    another workspace is another conversation, and a reader can refuse a row
    that was written into a shared store by someone else. Memory here only
    resolves what the person referred to; it never answers a question about
    the archive's contents.
    """
    if not session_id:
        return
    key = _key(session_id, user)
    stamp = time.time()
    with _STORE_MUTATE, _file_lock(store_path(user)):
        data = _load(user)
        rows = data.get(key) or []
        row = {"user": _clean(user_text),
               "assistant": _clean(assistant_text), "ts": stamp}
        if tool:
            row["tool"] = str(tool)[:40]
        if subject:
            row["subject"] = _clean(subject)[:80]
        if user:
            row["owner"] = str(user)[:64]
        rows.append(row)
        data[key] = rows[-max_turns():]
        _save(data, user)
    _imprint_turn(session_id, user_text, user, stamp)


def _imprint_turn(session_id, user_text, user, ts):
    """Distill what the person said into durable memory (opt-in, best effort).

    The turn itself is stored above; an imprint is the claim inside it that
    outlives the twenty-turn window. Off unless the imprint lane is on, and a
    failure here is a lost convenience, never a failed turn.
    """
    try:
        from core_py import memory_imprint
        if not memory_imprint.enabled():
            return
        memory_imprint.imprint_turn(user_text, owner=user or "default",
                                    session_id=session_id, ts=ts)
    except Exception:
        pass


def recent_rows(session_id, limit=None, user=None):
    """The last `limit` stored rows (dicts) for one session."""
    limit = max_turns() if limit is None else limit
    return list((_load(user).get(_key(session_id, user)) or [])[-limit:])


def user_rows(user, limit=None):
    """Every row this user's sessions hold, newest last.

    The read behind "what did I just say" when no session id is given: it is
    the question of one person, so it answers from that person's keys only -
    a global store read would hand the newest turn to whoever asks first.
    """
    limit = max_turns() if limit is None else limit
    prefix = "%s%s" % (str(user), _KEY_SEP) if user else ""
    rows = []
    for key, sess in (_load(user) or {}).items():
        if prefix and not str(key).startswith(prefix):
            continue
        if not prefix and _user_of(key) is not None:
            continue
        if isinstance(sess, list):
            rows.extend(r for r in sess if isinstance(r, dict))
    rows.sort(key=lambda r: r.get("ts", 0))
    return rows[-limit:]


def indexed_rows(session_id, limit=None, user=None):
    """(absolute index, row) for the last `limit` rows of one session.

    Reads the store of `user` (the caller's own workspace) under the same
    user-scoped key the writer used, so a shared session id cannot name
    another workspace's conversation. The index is the row's position in
    the stored session, not in the returned window: a source id built from
    it still names the same row after more turns are appended.
    """
    limit = max_turns() if limit is None else limit
    rows = _load(user).get(_key(session_id, user)) or []
    start = max(0, len(rows) - limit)
    return [(index, row) for index, row in enumerate(rows[start:], start)
            if isinstance(row, dict)]


def rows_by_session(owner=None):
    """Every session's rows from `owner`'s store, keyed by session id.

    A caller that wants memories from earlier conversations must say whose
    they are, and the read goes to that user's own store file: a global read
    would hand another workspace's turns to whoever asks first. Rows with no
    owner are legacy and are returned only when no owner filter was asked
    for, never handed to a named user.
    """
    data = _load(owner)
    out = {}
    for key, rows in data.items():
        if not isinstance(rows, list):
            continue
        owner_of_key = _user_of(key)
        if owner is not None and owner_of_key not in (None, str(owner)):
            continue
        sid = key.split(_KEY_SEP, 1)[1] if owner_of_key is not None else key
        kept = [r for r in rows
                if isinstance(r, dict)
                and (owner is None or r.get("owner") == owner)]
        if kept:
            out[str(sid)] = kept
    return out


def merge_turns(rows, preamble, limit=None):
    """Stored rows first, then the harness preamble, bounded at MAX_TURNS.

    The store is what survives the harness dropping history, so it is never
    truncated away in favour of the preamble: a referent three unrelated
    turns back must still be visible.
    """
    limit = max_turns() if limit is None else limit
    merged = [r for r in (rows or []) if isinstance(r, dict)][-limit:]
    flat = set()
    for r in merged:
        if r.get("user"):
            flat.add(("user", r["user"]))
        if r.get("assistant"):
            flat.add(("assistant", r["assistant"]))
    extra = [p for p in (preamble or []) if p not in flat]
    return merged + extra[-5:]


def stored_turns(session_id, limit=5, user=None):
    """Last `limit` (role, text) pairs for the organ / later turns."""
    rows = (_load(user).get(_key(session_id, user)) or [])[-limit:]
    out = []
    for r in rows:
        if r.get("user"):
            out.append(("user", r["user"]))
        if r.get("assistant"):
            out.append(("assistant", r["assistant"]))
    return out
