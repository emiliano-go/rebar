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
from core_py.loud import fell_back as _fell_back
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
# A rolling claim summary keeps what the twenty-turn window evicts: the
# cue-bearing sentences of old turns, verbatim, with the turn they came from.
# It is a bounded append-only log beside the rows, never a replacement for
# them, and it is off-switchable for a deployment or a benchmark that wants
# today's window-only behaviour.
SUMMARY_KEY = "_summaries"
SUMMARY_ENV = "REBAR_CLAIM_SUMMARY"
MAX_CLAIM_CHARS = 160      # one claim line, a substring of the source turn
MAX_SUMMARY_ENTRIES = 80   # per session
MAX_SUMMARY_CHARS = 2400   # per session, sum of claim lengths
MAX_SUMMARY_CITES = 2      # one claim repeated later keeps both sources
# A fact said again in another wording is the same fact: merge near-duplicates
# on write so a restatement costs one line, not one line per wording. Token
# Jaccard is deterministic and model-free, and 0.5 is the threshold the sleep
# lab selected on validation (0.7 under-merges; 0.6 ties on capacity but is
# worse on the split). REBAR_CLAIM_MERGE tunes it at call time: unset is 0.5,
# "off"/"0" keeps exact-duplicate-only behaviour, a number in (0, 1] overrides.
CLAIM_MERGE_ENV = "REBAR_CLAIM_MERGE"
CLAIM_MERGE_DEFAULT = 0.5
# A merged entry remembers the last few wordings it stood for: a restatement of
# an older wording still joins it, while a claim about another fact cannot walk
# the chain in. Four is the measured bound (two loses coverage, three loses it
# at 0.6, eight is identical), and the history is normalized text only.
MAX_CLAIM_HISTORY = 4
# Jaccard floor for the parsed fact slot ("my flat is 14B" -> flat / 14B) when
# two claims share a template but state different values: same slot may update
# its value, a different slot is a different fact.
CLAIM_KEY_FLOOR = 0.5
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
        _fell_back()
        return MAX_TURNS


def max_sessions():
    try:
        from core_py import harness_caps
        return harness_caps.get("session_max_sessions")
    except Exception:
        _fell_back()
        return 512


def stats(user=None):
    """Live usage of the store against its caps, for a panel or health check."""
    data = _read(user)
    sessions = {k: v for k, v in data.items() if isinstance(v, list)}
    summaries = _summary_bucket(data)
    return {"store": store_path(user),
            "sessions": len(sessions),
            "turns": sum(len(v) for v in sessions.values()),
            "summaries": sum(len((s or {}).get("entries") or [])
                             for s in summaries.values()
                             if isinstance(s, dict)),
            "summary_chars": sum(int((s or {}).get("chars") or 0)
                                 for s in summaries.values()
                                 if isinstance(s, dict)),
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
                _fell_back()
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
            _fell_back()
            pass
        yield
    finally:
        if locked:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                _fell_back()
                pass
        fh.close()


_JSON_SCALARS = (str, int, float, bool, type(None))


def _json_copy(value):
    """Deep copy of JSON-shaped data, faster than copy.deepcopy.

    The store only holds what json.load produces (dict, list, str, number,
    bool, None), and a specialised copy of exactly those is several times
    cheaper than the generic one that walks the dispatch table per node.
    Anything else falls back to copy.deepcopy, so the result is always an
    independent copy, exactly as before.
    """
    if isinstance(value, dict):
        return {key: _json_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_copy(item) for item in value]
    if isinstance(value, _JSON_SCALARS):
        return value
    return copy.deepcopy(value)


def _load(user=None, copy_data=True):
    """The store of one user.

    `copy_data=False` returns the cached document itself: read-only callers
    use it to avoid copying a whole store per query, and must never mutate
    the result (or anything reached through it).
    """
    path = store_path(user)
    with _STORE_LOCK:
        try:
            st = os.stat(path)
            key = (path, st.st_ino, st.st_mtime_ns, st.st_size)
            if _STORE_CACHE["key"] == key and _STORE_CACHE["data"] is not None:
                data = _STORE_CACHE["data"]
                return _json_copy(data) if copy_data else data
            with open(path) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
            _STORE_CACHE["key"] = key
            _STORE_CACHE["data"] = data
            return _json_copy(data) if copy_data else data
        except FileNotFoundError:      # nothing there yet
            _STORE_CACHE["key"] = None
            _STORE_CACHE["data"] = None
            return {}
        except Exception:
            _fell_back()
            _STORE_CACHE["key"] = None
            _STORE_CACHE["data"] = None
            return {}


def _read(user=None):
    """The store for a query that only reads it: no copy is made."""
    return _load(user, copy_data=False)


def _prune_sessions(data):
    """Drop the oldest conversations past the cap; return how many went.

    Retention is a cap, not a suggestion: a store that grows with every
    session id it has ever seen is the memory leak this setting exists to
    bound. "Oldest" is the newest turn in each conversation, so an active
    long conversation is not evicted ahead of an idle one.
    """
    global _EVICTED
    cap = max_sessions()
    # Only session keys (lists of rows) compete for the session cap: the
    # rolling summaries live under one dict key and are pruned with their
    # session, never counted as one.
    session_keys = [key for key, value in data.items()
                    if isinstance(value, list)]
    extra = len(session_keys) - cap
    if extra <= 0:
        return 0

    def newest(rows):
        stamps = [float(r.get("ts") or 0) for r in rows or []
                  if isinstance(r, dict)]
        return max(stamps) if stamps else 0.0

    victims = sorted(session_keys,
                     key=lambda key: newest(data.get(key)))[:extra]
    for key in victims:
        data.pop(key, None)
    # The mapping is copied before it is pruned: _save can be handed a
    # shallow copy of the cached store, and the cached summary bucket must
    # stay untouched (a reader may still be holding it).
    summaries = _summary_bucket(data)
    if victims and summaries:
        summaries = dict(summaries)
        data[SUMMARY_KEY] = summaries
    for key in victims:
        summaries.pop(key, None)
    if not summaries:
        data.pop(SUMMARY_KEY, None)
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
            except FileNotFoundError:      # nothing there yet
                _STORE_CACHE["key"] = None
                _STORE_CACHE["data"] = None
            except Exception:
                _fell_back()
                _STORE_CACHE["key"] = None
                _STORE_CACHE["data"] = None
        except Exception:
            _fell_back()
            pass


def summary_enabled():
    """Whether eviction distills claims; a deployment or suite can turn it off."""
    return (os.environ.get(SUMMARY_ENV) or "1").strip().lower() \
        not in ("0", "off", "false", "no")


def claim_merge_threshold():
    """The near-duplicate merge threshold, or None when merging is off.

    Read at call time so a suite or deployment can change it without a
    restart. Unset means the sleep-lab recommendation; anything that is not a
    usable threshold falls back to exact-duplicate-only behaviour, which is
    always correct, just less compact.
    """
    raw = (os.environ.get(CLAIM_MERGE_ENV) or "").strip().lower()
    if not raw:
        return CLAIM_MERGE_DEFAULT
    if raw in ("0", "off", "false", "no", "1.01"):
        return None
    try:
        value = float(raw)
    except ValueError:
        return CLAIM_MERGE_DEFAULT if raw in ("on", "true", "yes") else None
    return value if 0 < value <= 1 else None


def _summary_bucket(data, create=False):
    """The reserved summaries mapping of one store, never a session key."""
    bucket = data.get(SUMMARY_KEY) if isinstance(data, dict) else None
    if not isinstance(bucket, dict):
        if not create:
            return {}
        bucket = {}
        data[SUMMARY_KEY] = bucket
    return bucket


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
# What makes a sentence a claim worth keeping after its turn is evicted: an
# explicit lesson (the imprint cues), a decision, a preference, a plan, or a
# stated fact/correction. Filler ("add item9 to my list") matches none, and a
# missed claim is a gap while an invented one is a lie, so each rule is a cue,
# not a parse.
_CLAIM_RULES = (
    ("decision", re.compile(
        r"\b(?:we|i)\s+(?:have\s+)?(?:decided|chose|agreed)\b"
        r"|\bdecision\s*:|\blet'?s\s+(?:use|go with|switch to)\b"
        r"|\bwe(?:'ll| will)\s+(?:use|go with)\b", re.I)),
    ("preference", re.compile(
        r"\bi\s+(?:prefer|like|love|hate|dislike|always use|never use|"
        r"usually use|don'?t like|do not like)\b|\bmy preference\b", re.I)),
    ("plan", re.compile(
        r"\b(?:plan is|next step|todo|to-do|deadline|due (?:on|by))\b"
        r"|\b(?:i|we)(?:'m| am|'re| are| will)\s+going to\b"
        r"|\b(?:i|we) will\b", re.I)),
    ("fact", re.compile(
        r"\b(?:remember|note that|keep in mind|don'?t forget|"
        r"do not forget)\b"
        r"|\b(?:my|our)\s+[A-Za-z][\w '\-]{0,40}?\s+(?:is|are|was|were)\s+\w"
        r"|\bi\s+(?:live|work)\s+(?:in|at)\b|\bi'?m\s+(?:based\s+)?(?:in|from)\b"
        r"|\bis now\b|\b(?:moved|changed|updated|switched|rescheduled)\s+to\b"
        r"|\bactually\b", re.I)),
)


# One alternation of every cue, checked before the ordered rules: most
# sentences are not claims, and one regex miss is cheaper than four.
_CLAIM_ANY = re.compile("|".join("(?:%s)" % rule.pattern
                                for _kind, rule in _CLAIM_RULES), re.I)


def _claim_kind(sentence):
    for kind, rule in _CLAIM_RULES:
        if rule.search(sentence):
            return kind
    return None


def _has_secret(text):
    """Reuse the imprint's secret filter so a summary is never a leak."""
    try:
        from core_py import memory_imprint
        return bool(memory_imprint.secret_in(text))
    except Exception:
        _fell_back()
        return bool(re.search(r"\b(?:password|passwd|secret|api[ _-]?key|"
                              r"token|ssn|social security)\b", text, re.I))


def _clip_substring(text, limit):
    """Clip to `limit` at a word boundary: the result is still a substring."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space >= 40:
        cut = cut[:space]
    return cut.rstrip(" ,;:-")


def claim_lines(text, limit=MAX_CLAIM_CHARS):
    """[(kind, claim)] for the durable claims in one turn text.

    Every claim is a verbatim substring of `text` (whitespace at the edges
    stripped, clipped at a word boundary), so a summary can always be traced
    back to the words that were actually said. Deterministic: cue rules only,
    no model, clock or randomness.
    """
    out, seen = [], set()
    for raw in _SENTENCE_SPLIT.split(str(text or "")):
        sentence = raw.strip(" \t\r*-•")
        if not sentence:
            continue
        if _CLAIM_ANY.search(sentence) is None:
            continue
        kind = _claim_kind(sentence)
        if kind is None:
            continue
        claim = _clip_substring(sentence, limit)
        if len(claim) < 3:
            continue
        norm = " ".join(claim.lower().split())
        if norm in seen or _has_secret(claim):
            continue
        seen.add(norm)
        out.append((kind, claim))
    return out


def _claim_norm(entry):
    return " ".join(str((entry or {}).get("claim") or "").lower().split())


def _claim_jaccard(a, b):
    """Token-set overlap of two claims: symmetric, deterministic, in [0, 1]."""
    ta, tb = set(str(a or "").lower().split()), set(str(b or "").lower().split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _claim_slot(claim):
    """(key tokens, value) when a claim names a typed fact slot, else (None, None).

    Reads the claim the same way the answer path does, so "the same fact" means
    the same thing when merging and when retrieving. core_py may be absent (a
    standalone import of this module): the guard is then skipped, which only
    makes merging more permissive, never wrong about identity.
    """
    try:
        from core_py import reason_context
        key, value = reason_context._summary_key(claim)
    except Exception:
        _fell_back()
        return None, None
    tokens = set(str(key or "").lower().split())
    return (tokens or None), value


def _claim_history(entry):
    """The wordings one entry has stood for, newest first, bounded.

    An entry written before the history existed has only its current claim.
    """
    history = entry.get("history") if isinstance(entry, dict) else None
    out = [str(h) for h in history if h] if isinstance(history, list) else []
    claim = _claim_norm(entry)
    if claim and (not out or out[0] != claim):
        out.insert(0, claim)
    return out[:MAX_CLAIM_HISTORY]


def _claim_match(claim, entry):
    """(best Jaccard, wording it matched) for one entry's bounded history."""
    best, best_text = 0.0, None
    for old in _claim_history(entry):
        score = _claim_jaccard(claim, old)
        if score > best:
            best, best_text = score, old
    return best, best_text


def _claim_slots_apart(claim, other):
    """True when both claims name different fact slots with different values.

    Template words ("keep in mind my ... is ...") can dominate the token
    overlap of two unrelated facts. The parsed slot decides instead: the same
    slot may restate or update its value, a different slot with a different
    value is another fact.
    """
    claim_key, claim_value = _claim_slot(claim)
    other_key, other_value = _claim_slot(other)
    if not claim_key or not other_key:
        return False
    if claim_value is None or other_value is None:
        return False
    if _claim_jaccard(" ".join(claim_key),
                      " ".join(other_key)) >= CLAIM_KEY_FLOOR:
        return False
    return claim_value != other_value


def _summary_cost(entries):
    """The context cost of a summary log: claim text plus its citations."""
    total = 0
    for entry in entries:
        total += len(entry.get("claim") or "")
        total += 24 * len(entry.get("cites") or [])
    return total


def _absorb_claims(data, key, evicted, user):
    """Fold evicted rows into the rolling summary of one session.

    Called from `record_turn` under the store lock, so the read-modify-write
    is the same one that moved the rows. A claim that was said again adds its
    turn as a second citation (bounded) instead of a duplicate line. The log
    is capped by count and by characters, oldest first, and the cap is checked
    after every append so one long turn cannot overshoot it.
    """
    # Extract first, touch the store second: most evicted turns carry no cue
    # sentence, and those must not create or rewrite a summary bucket at all.
    owner = str(user)[:64] if user else None
    fresh = []
    for row in evicted:
        if not isinstance(row, dict):
            continue
        turn = row.get("seq")
        for field in ("user", "assistant"):
            text = row.get(field) or ""
            for position, (kind, claim) in enumerate(claim_lines(text)):
                fresh.append((turn, field, position, kind, claim,
                              " ".join(claim.lower().split()), row.get("ts")))
    if not fresh:
        return
    # Copy-on-write: `data` may be a shallow copy of the cached store, so the
    # bucket mapping and every entry this function can append to are copied
    # first and the cached document is never mutated.
    bucket = dict(_summary_bucket(data, create=True))
    data[SUMMARY_KEY] = bucket
    state = bucket.get(key)
    entries = []
    if isinstance(state, dict):
        for entry in state.get("entries") or []:
            if not isinstance(entry, dict) or not entry.get("claim"):
                continue
            entry = dict(entry)
            entry["cites"] = list(entry.get("cites") or [])
            entries.append(entry)
    merge = claim_merge_threshold()
    index = {}
    if merge is None:
        for entry in entries:
            index.setdefault(_claim_norm(entry), entry)
    for turn, field, position, kind, claim, norm, ts in fresh:
        cite = {"turn": turn, "ts": ts, "field": field, "quote": claim}
        if merge is not None:
            # Merge-on-write: the closest entry at or above the threshold takes
            # the newest wording verbatim, keeps its identity, and moves to the
            # end so the cap evicts by recency. Matching walks the entry's
            # bounded history, so a restatement of an older wording still
            # joins it; the parsed fact slot keeps a template-similar claim
            # about another fact out. The newest cite goes first and the union
            # stays bounded, so the kept claim is always one of its own cites.
            # Owner mismatch is never a merge candidate.
            best, best_score = None, 0.0
            for cand in entries:
                if cand.get("owner") not in (None, owner):
                    continue
                score, matched = _claim_match(claim, cand)
                if score > best_score and not _claim_slots_apart(claim, matched):
                    best, best_score = cand, score
            if best is not None and best_score >= merge:
                history = [h for h in _claim_history(best) if h != norm]
                best["history"] = ([norm] + history)[:MAX_CLAIM_HISTORY]
                best["claim"] = claim
                best["kind"] = kind
                best["turn"] = turn
                best["ts"] = ts
                cites = best.setdefault("cites", [])
                cites[:] = [c for c in cites
                            if (c.get("turn"), c.get("quote")) != (turn, claim)]
                cites.insert(0, cite)
                del cites[MAX_SUMMARY_CITES:]
                entries[:] = [e for e in entries if e is not best]
                entries.append(best)
                continue
            entry = None
        else:
            entry = index.get(norm)
        if entry is not None:
            cites = entry.setdefault("cites", [])
            if not any(c.get("turn") == turn
                       and c.get("quote") == claim for c in cites) \
                    and len(cites) < MAX_SUMMARY_CITES:
                cites.append(cite)
            continue
        entry = {"id": "%s-%d-%d" % (turn if turn is not None else "?",
                                   0 if field == "user" else 1,
                                   position),
                 "claim": claim, "kind": kind, "turn": turn,
                 "ts": ts, "owner": owner,
                 "cites": [cite]}
        if merge is not None:
            entry["history"] = [norm]
        entries.append(entry)
        index[norm] = entry
    # Cost once, then maintained as entries leave: the old loop recomputed it
    # over the whole log after every pop.
    cost = _summary_cost(entries)
    while len(entries) > MAX_SUMMARY_ENTRIES or cost > MAX_SUMMARY_CHARS:
        gone = entries.pop(0)
        cost -= len(gone.get("claim") or "") + 24 * len(gone.get("cites") or [])
    if entries:
        bucket[key] = {"entries": entries,
                       "chars": sum(len(e.get("claim") or "")
                                    for e in entries)}
    else:
        bucket.pop(key, None)
        if not bucket:
            data.pop(SUMMARY_KEY, None)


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
                subject=None, user=None, ts=None):
    """Append one turn durably; keep the last MAX_TURNS per session.

    Each row is (turn text, tool, subject/entity, timestamp, owner). `user`
    is both the store scope and the row owner: the same session id from
    another workspace is another conversation, and a reader can refuse a row
    that was written into a shared store by someone else. Memory here only
    resolves what the person referred to; it never answers a question about
    the archive's contents.

    `ts` is injectable so a suite can make a store reproducible; a real turn
    stamps the clock. Rows carry a `seq` (the turn index citations use) and a
    row evicted by the window leaves its cue-bearing claims in the rolling
    summary of the session.
    """
    if not session_id:
        return
    key = _key(session_id, user)
    stamp = time.time() if ts is None else float(ts)
    with _STORE_MUTATE, _file_lock(store_path(user)):
        # Copy-on-write: only the top level and this turn's own row list are
        # new; every other session (and the summary bucket, copied where it is
        # touched) is shared with the cached document, which nothing here
        # mutates. A whole-store copy per turn was the largest cost on a big
        # store.
        data = dict(_load(user, copy_data=False))
        rows = list(data.get(key) or [])
        row = {"user": _clean(user_text),
               "assistant": _clean(assistant_text), "ts": stamp,
               "seq": _next_seq(rows)}
        if tool:
            row["tool"] = str(tool)[:40]
        if subject:
            row["subject"] = _clean(subject)[:80]
        if user:
            row["owner"] = str(user)[:64]
        rows.append(row)
        cap = max(1, int(max_turns()))
        if len(rows) > cap:
            evicted, rows = rows[:-cap], rows[-cap:]
            if summary_enabled():
                _absorb_claims(data, key, evicted, user)
        data[key] = rows
        _save(data, user)
    _imprint_turn(session_id, user_text, user, stamp)


def _next_seq(rows):
    """The turn index of the next row: monotonic while the session lives.

    Old stores have rows without `seq`; the row count is then the floor, so a
    citation is still an index into the conversation that produced it.
    """
    seqs = [r.get("seq") for r in rows or []
            if isinstance(r, dict) and isinstance(r.get("seq"), int)]
    return (max(seqs) if seqs else len(rows or [])) + 1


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
        _fell_back()
        pass


def recent_rows(session_id, limit=None, user=None):
    """The last `limit` stored rows (dicts) for one session."""
    limit = max_turns() if limit is None else limit
    return list((_read(user).get(_key(session_id, user)) or [])[-limit:])


def summary_entries(session_id, limit=None, user=None):
    """The rolling claim summary of one session, oldest first.

    A summary only exists beside live rows: a cleared or pruned session does
    not resurrect its claims. Entries are owner-filtered on read even though
    the store file is already per user, so a shared legacy file cannot leak
    another workspace's claims.
    """
    data = _read(user)
    key = _key(session_id, user)
    if key not in data:
        return []
    state = _summary_bucket(data).get(key)
    entries = [e for e in ((state or {}).get("entries") or [])
               if isinstance(e, dict) and e.get("claim")]
    if user is not None:
        entries = [e for e in entries
                   if e.get("owner") in (None, str(user))]
    return entries[-limit:] if limit else entries


def summaries_by_session(owner=None):
    """Every session's rolling summary from `owner`'s store, keyed by id."""
    data = _read(owner)
    out = {}
    for key, state in _summary_bucket(data).items():
        owner_of_key = _user_of(key)
        if owner is not None and owner_of_key not in (None, str(owner)):
            continue
        entries = [e for e in ((state or {}).get("entries") or [])
                   if isinstance(e, dict) and e.get("claim")
                   and (owner is None
                        or e.get("owner") in (None, str(owner)))]
        if not entries:
            continue
        sid = key.split(_KEY_SEP, 1)[1] if owner_of_key is not None else key
        out[str(sid)] = entries
    return out


def clear_session(session_id, user=None):
    """Forget one conversation: its rows and the claims distilled from them."""
    if not session_id:
        return False
    key = _key(session_id, user)
    with _STORE_MUTATE, _file_lock(store_path(user)):
        data = _load(user)
        had = key in data
        data.pop(key, None)
        bucket = _summary_bucket(data)
        if key in bucket:
            bucket.pop(key, None)
            had = True
        if not bucket:
            data.pop(SUMMARY_KEY, None)
        _save(data, user)
    return had


def user_rows(user, limit=None):
    """Every row this user's sessions hold, newest last.

    The read behind "what did I just say" when no session id is given: it is
    the question of one person, so it answers from that person's keys only -
    a global store read would hand the newest turn to whoever asks first.
    """
    limit = max_turns() if limit is None else limit
    prefix = "%s%s" % (str(user), _KEY_SEP) if user else ""
    rows = []
    for key, sess in (_read(user) or {}).items():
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
    rows = _read(user).get(_key(session_id, user)) or []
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
    data = _read(owner)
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
    rows = (_read(user).get(_key(session_id, user)) or [])[-limit:]
    out = []
    for r in rows:
        if r.get("user"):
            out.append(("user", r["user"]))
        if r.get("assistant"):
            out.append(("assistant", r["assistant"]))
    return out
