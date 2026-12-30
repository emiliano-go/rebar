"""Memory imprint: what a conversation or a document leaves behind.

A raw turn is a transcript, not a memory: it is everything that was said, kept
in order, gone after twenty turns. A taught fact is a memory, but only when
someone phrases it as a lesson ("remember that ..."). Between the two there is
the thing a person actually means by remembering: the preference dropped in
passing, the correction ("actually, the wifi is net9"), the event, the recipe -
said once, still there tomorrow, in another wording, without the conversation
attached.

This module is that distillation step. It reads text, extracts the durable
claims in it, and consolidates them into an owner-scoped store:

    extract(text)          fact / preference / episode / procedure candidates
    imprint(...)           consolidate them: dedupe, merge, supersede, conflict
    sleep(owner, apply)    maintain and propose without a new claim
    search(owner, query)   rank what is still believed against a question
    forget(owner, target)  the manual path: a person's memory is theirs to clear

Design notes (why this shape):

* Deterministic rules, no model. The engine's promise is that it can explain
  every answer; an extraction layer that needed a checkpoint would make memory
  unavailable exactly when the decoder is, and could not be replayed in a
  suite. The rules are conservative: a missed fact is a gap, an invented one
  is a lie.
* Distilled, not stored raw. Keeping the turn is what the session store
  already does. An imprint keeps the claim, its key, and where it came from.
* Provenance is part of the entry, never reconstructed later: each entry keeps
  the session turn or the document section (file, section, byte anchor) that
  asserted it, and merging two sources keeps both.
* A correction supersedes but is not an overwrite: the old entry keeps its
  value and the window it was valid for, so "what did I believe then" and
  "why did it change" stay answerable.
* A correction that extracts nothing is an event, not silence. If the wording
  is a correction but no candidate came out, the store records that (bounded,
  owner-scoped, credential-free) so a sleep pass can surface it for review.
* Undated disagreement is a conflict, not a coin flip. Two values for one key
  with no way to order them are both kept and flagged, and retrieval refuses
  to answer rather than choosing.
* Secrets are never imprinted. A sentence naming a password, key, token, card
  or social security number is dropped before extraction, and the value is
  not stored, hashed or echoed. Privacy wins over recall here on purpose.
* Decay, not deletion. Importance is a prior plus evidence; each read applies
  a half-life. Low-salience entries are marked forgotten (a tombstone, with
  the reason) and only pruned after a retention window.

Env knobs (read at call time, so a deployment and a suite can differ):

    REBAR_IMPRINT=0                 turn the pipeline off (default on)
    REBAR_IMPRINT_STORE=<path>       store file, or a directory for per-user
                                    files. Unset: the data root's per-user
                                    workspace, then the checkout's .rebar/
    REBAR_IMPRINT_RETENTION_DAYS=180 tombstones older than this are pruned

    python core_py/memory_imprint.py inspect --user U
    python core_py/memory_imprint.py forget  --user U wifi
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import argparse
import contextlib
import functools
import copy
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from dataclasses import dataclass

ENV = "REBAR_IMPRINT"
STORE_ENV = "REBAR_IMPRINT_STORE"
RETENTION_ENV = "REBAR_IMPRINT_RETENTION_DAYS"

STORE_VERSION = 1
MAX_TEXT = 600
MAX_VALUE = 200
MAX_ENTRIES = 2000
MAX_SEEN = 2000
MAX_PER_TURN = 8
MAX_PER_DOCUMENT = 40
MAX_SCAN_CHARS = 20000
MAX_SENTENCES = 400
MAX_PROVENANCE = 12
DOC_MAX_BYTES = 2_000_000
SUPERSEDED_RETENTION_DAYS = 365.0
FORGOTTEN_RETENTION_DAYS = 90.0
MAINTAIN_SECONDS = 3600.0
FORGET_FLOOR = 0.05
FORGET_AFTER_DAYS = 30.0

KINDS = ("fact", "preference", "episode", "procedure")
HALF_LIFE_DAYS = {"fact": 180.0, "preference": 180.0,
                  "procedure": 120.0, "episode": 30.0}
BASE_IMPORTANCE = {"fact": 0.60, "preference": 0.65,
                   "procedure": 0.55, "episode": 0.40}

_CHECKOUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_CAP_DEFAULTS = {
    "imprint_max_entries": MAX_ENTRIES,
    "imprint_max_seen": MAX_SEEN,
    "imprint_max_per_document": MAX_PER_DOCUMENT,
    "imprint_max_scan_chars": MAX_SCAN_CHARS,
    "imprint_retention_days": 180,
}


def _cap_value(name, fallback):
    """A harness cap, read at call time, with the constant as the floor.

    core_py must stay importable without the harness, so a missing settings
    module is the documented default rather than an error: the caps module is
    the policy, this file is the mechanism.

    A caller that assigned the module constant (a suite proving the cap, an
    embedder pinning a smaller store) has made a more specific decision than
    the settings file, so the changed constant wins. Only the untouched
    default defers to the harness.
    """
    if _CAP_DEFAULTS.get(name, fallback) != fallback:
        return fallback
    try:
        from core_py import harness_caps
        return harness_caps.get(name)
    except Exception:
        _fell_back()
        return fallback


# ---------------------------------------------------------------------------
# store: one JSON file per owner (or per workspace), atomically replaced
# ---------------------------------------------------------------------------

def enabled():
    """Whether the imprint pipeline is on for this process.

    On unless the deployment opts out: ``REBAR_IMPRINT=0`` (or
    ``off``/``false``/``no``) disables it, and an empty value counts as
    unset. An unrecognised value keeps the historical not-enabled reading.
    """
    raw = (os.environ.get("REBAR_IMPRINT", "1") or "1").strip().lower()
    return raw in ("1", "on", "true", "yes")


def _safe_user(user):
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(user or "default")).strip(".-")
    return name or "default"


_ORG_WS_RE = re.compile(r"^org-([a-z0-9][a-z0-9-]{0,31})$")


def _org_of(user):
    """The organisation an org workspace id names, or None for a person."""
    m = _ORG_WS_RE.match(str(user or ""))
    return m.group(1) if m else None


def _tenant_store_path(root, org, user):
    """One organisation's memory mirror inside its tenant directory.

    A tenant is the organisation's store (orgs/<org>/data), so a memory row
    written in an org turn lands beside the organisation's records instead of
    in a per-member lookalike workspace. The legacy file is the read path
    until the first access copies it over; it is never deleted, so rollback
    (which renames the tenant aside) finds it again.
    """
    name = "%s.json" % _safe_user(user)
    primary = os.path.join(os.path.abspath(root), "orgs", org, "data",
                           "memory", name)
    legacy = os.path.join(os.path.abspath(root), "users", _safe_user(user),
                          "imprint.json")
    if not os.path.exists(primary) and os.path.exists(legacy):
        try:
            os.makedirs(os.path.dirname(primary), exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".imprint-", suffix=".tmp",
                                      dir=os.path.dirname(primary))
            try:
                with open(legacy, "rb") as src, os.fdopen(fd, "wb") as dst:
                    dst.write(src.read())
                os.replace(tmp, primary)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
        except OSError:
            return legacy
    return primary


def store_path(user="default", workspace=None):
    """The file one owner's imprints live in.

    An explicit REBAR_IMPRINT_STORE wins: a file is shared (every entry carries
    its owner and every read filters), a directory gets one file per owner.
    Otherwise the owner's tool workspace holds it, and a checkout with no data
    root falls back beside the session store so a suite can run anywhere.
    """
    explicit = (os.environ.get("REBAR_IMPRINT_STORE") or "").strip()
    if explicit:
        explicit = os.path.abspath(os.path.expanduser(explicit))
        if explicit.endswith(os.sep) or os.path.isdir(explicit):
            return os.path.join(explicit, "%s.json" % _safe_user(user))
        return explicit
    if workspace:
        return os.path.join(str(workspace), "imprint.json")
    root = (os.environ.get("REBAR_DATA_ROOT")
            or os.environ.get("REBAR_TOOL_DATA") or "").strip()
    if root:
        org = _org_of(user)
        if org and os.path.isdir(os.path.join(os.path.abspath(root), "orgs",
                                             org)):
            return _tenant_store_path(root, org, user)
        return os.path.join(root, "users", _safe_user(user), "imprint.json")
    return os.path.join(_CHECKOUT, ".rebar", "imprint", "%s.json" % _safe_user(user))


def _empty(owner):
    return {"version": STORE_VERSION, "owner": str(owner), "entries": [],
            "seen": {}, "events": [], "maintained_at": 0.0}


_CACHE = {"key": None, "data": None}
_CACHE_LOCK = threading.RLock()


def _load(path):
    with _CACHE_LOCK:
        try:
            st = os.stat(path)
            key = (path, st.st_ino, st.st_mtime_ns, st.st_size)
            if _CACHE["key"] == key and _CACHE["data"] is not None:
                return copy.deepcopy(_CACHE["data"])
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                data = {}
            data.setdefault("version", STORE_VERSION)
            data.setdefault("entries", [])
            data.setdefault("seen", {})
            data.setdefault("events", [])
            data.setdefault("maintained_at", 0.0)
            _CACHE["key"] = key
            _CACHE["data"] = data
            return copy.deepcopy(data)
        except FileNotFoundError:      # nothing there yet
            _CACHE["key"] = None
            _CACHE["data"] = None
            return _empty("default")
        except Exception:
            _fell_back()
            _CACHE["key"] = None
            _CACHE["data"] = None
            return _empty("default")


def _save(path, data):
    with _CACHE_LOCK:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".imprint-", suffix=".tmp",
                                  dir=parent or ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, sort_keys=True)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        try:
            st = os.stat(path)
            _CACHE["key"] = (path, st.st_ino, st.st_mtime_ns, st.st_size)
            _CACHE["data"] = copy.deepcopy(data)
        except FileNotFoundError:      # nothing there yet
            _CACHE["key"] = None
            _CACHE["data"] = None
        except Exception:
            _fell_back()
            _CACHE["key"] = None
            _CACHE["data"] = None


def usage(owner="default", workspace=None):
    """This owner's imprint store against its caps, for a panel or health.

    Read-only and bounded: counts, not entries. Tombstones are counted apart
    from active claims because "what I remember" and "what I stopped
    believing but still keep for a retention window" are different numbers.
    """
    path = store_path(owner, workspace)
    data = _load(path)
    entries = [e for e in data.get("entries") or [] if isinstance(e, dict)]
    owner_rows = [e for e in entries if str(e.get("owner")) == str(owner)]
    active = sum(1 for e in owner_rows if e.get("status") == "active")
    tombstones = sum(1 for e in owner_rows
                     if e.get("status") in ("forgotten", "superseded"))
    return {"store": path, "entries": len(entries), "owner_entries": len(owner_rows),
            "active": active, "tombstones": tombstones,
            "seen": len(data.get("seen") or {}),
            "max_entries": _cap_value("imprint_max_entries", MAX_ENTRIES),
            "max_seen": _cap_value("imprint_max_seen", MAX_SEEN),
            "max_per_document": _cap_value("imprint_max_per_document",
                                           MAX_PER_DOCUMENT),
            "retention_days": _cap_value("imprint_retention_days", 180)}


@contextlib.contextmanager
def _file_lock(path):
    """Cross-process exclusion for one store's read-modify-write.
    The API process and the tool server can imprint the same owner at once, so
    an in-process lock is not enough: two writers that both loaded the same
    entries would drop one of them.
    """
    lock_path = str(path) + ".lock"
    parent = os.path.dirname(lock_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    handle = open(lock_path, "a+")
    locked = False
    try:
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            locked = True
        except Exception:
            _fell_back()
            pass
        yield
    finally:
        if locked:
            try:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except Exception:
                _fell_back()
                pass
        handle.close()


# ---------------------------------------------------------------------------
# words: what a question and a memory have in common
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_'-]*[A-Za-z0-9])?")
_STOP = frozenset("""
a an and are as at be been but by can could did do does for from had has have
how i if in into is it its just me my of on or our so that the their them then
there these they this to was we were what when where which who why will with
would you your
""".split())


@functools.lru_cache(maxsize=1 << 18)
def _stem(word):
    w = word.lower()
    if len(w) > 2 and w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _words(text):
    return {_stem(m.group(0)) for m in _TOKEN_RE.finditer(str(text or ""))}


def _content(text):
    return [_stem(m.group(0)) for m in _TOKEN_RE.finditer(str(text or ""))
            if _stem(m.group(0)) not in _STOP]


def _hit(token, vocabulary):
    """Exact stem, or a shared prefix long enough to be a word form."""
    if token in vocabulary:
        return True
    if len(token) < 4:
        return False
    return any(len(v) >= 4 and (v.startswith(token) or token.startswith(v))
               for v in vocabulary)


def _norm(text):
    return _norm_str(str(text or ""))


@functools.lru_cache(maxsize=1 << 18)
def _norm_str(text):
    return " ".join(text.lower().split())


def _key_norm(key):
    return _key_norm_str(str(key or ""))


@functools.lru_cache(maxsize=1 << 18)
def _key_norm_str(key):
    """One attribute, one key: case, plurality and a trailing qualifier folded.

    "Wi-Fi network" and "wifi" ask about the same thing, so they must meet in
    consolidation instead of living as two active entries. The fold is
    deliberately narrow: a qualifier is dropped only when a head remains and
    that head does not name an entity on its own ("home network" stays distinct
    from "home").
    """
    k = _norm(key)
    k = re.sub(r"^(?:my|our|the|a|an)\s+", "", k)
    k = k.strip(" .,:;!?\"'")
    k = re.sub(r"\bwi[\s-]?fi\b", "wifi", k)
    words = [_stem(word) for word in k.split()]
    while (len(words) > 1 and words[-1] in _KEY_QUALIFIERS
           and words[0] not in _KEY_STANDALONE):
        words.pop()
    return " ".join(words)


_KEY_QUALIFIERS = frozenset((
    "network", "connection", "ssid", "config", "configuration", "setting"))
# A head that already names something whole: "home network" is not "home".
_KEY_STANDALONE = frozenset((
    "home", "work", "office", "house", "car", "phone", "name", "address",
    "email", "time", "timezone", "date", "birthday", "age"))


MAX_EVENTS = 200


def _record_event(data, owner, kind, reason, now, provenance=None,
                  excerpt=None):
    """Append one bounded, owner-scoped event: what was heard and not kept.

    The store is shared by owners, so the event carries its owner and every
    read filters on it. An excerpt is kept only when the text carried no
    credential; the caller passes None in that case.
    """
    events = data.get("events")
    if not isinstance(events, list):
        events = data["events"] = []
    body = " ".join(str(excerpt or "").split())[:120]
    raw = "%s\x1f%s\x1f%s\x1f%s\x1f%s" % (owner, kind, reason, now, body)
    event = {
        "id": "evt_" + hashlib.sha256(
            raw.encode("utf-8", "replace")).hexdigest()[:12],
        "owner": str(owner), "type": kind, "reason": reason,
        "ts": float(now),
    }
    if provenance:
        event["provenance"] = dict(provenance)
    if body:
        event["excerpt"] = body
    events.append(event)
    if len(events) > MAX_EVENTS:
        del events[:len(events) - MAX_EVENTS]
    return event


def events(owner="default", limit=50, workspace=None):
    """Recent events recorded for one owner, oldest first, bounded."""
    data = _load(store_path(owner, workspace))
    rows = [dict(e) for e in data.get("events") or []
            if str(e.get("owner")) == str(owner)]
    return rows[-max(1, int(limit)):]


# ---------------------------------------------------------------------------
# secrets: the one thing memory must never keep
# ---------------------------------------------------------------------------

_SECRET_WORDS = re.compile(
    r"\b(?:passwords?|passwd|passcode|pins?|api[\s_-]?keys?|secrets?|tokens?|"
    r"credentials?|private[\s_-]?key|seed[\s_-]?phrase|credit[\s_-]?cards?|"
    r"card[\s_-]?numbers?|ssns?|social[\s_-]?security|routing[\s_-]?numbers?|"
    r"account[\s_-]?numbers?|cvv|cvc)\b", re.I)
# The shapes live once, in the rules layer the turn's secret gate also reads.
from core_py.shared import SECRET_SHAPES as _SECRET_SHAPES  # noqa: E402
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn(digits):
    total = 0
    for index, char in enumerate(reversed(digits)):
        number = int(char)
        if index % 2:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def secret_in(text):
    """Why this text is a secret (or None). Never returns the value itself."""
    body = str(text or "")
    if _SECRET_WORDS.search(body):
        return "credential_word"
    for name, pattern in _SECRET_SHAPES:
        if pattern.search(body):
            return name
    match = _CARD_RE.search(body)
    if match and _luhn(re.sub(r"\D", "", match.group(0))):
        return "card_number"
    return None


# ---------------------------------------------------------------------------
# extraction: conservative rules, one candidate per sentence
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """One durable claim, before it meets the store."""

    kind: str
    key: str
    value: str
    text: str
    explicit: bool = False


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
# A period after these is not the end of a sentence: "Dr. Ana Ruiz" is one name.
_ABBREV = frozenset("dr mr mrs ms prof st vs etc e.g i.e approx no fig inc "
                   "ltd jr sr".split())

_EXPLICIT = re.compile(
    r"^(?:please\s+)?(?:remember|note|keep in mind|don't forget|do not forget)"
    r"(?:\s+that)?\s*[:,]?\s+(.+)$", re.I)
_POSS = re.compile(
    r"\b(?:my|our)\s+([A-Za-z][\w '\-]{0,40}?)\s+(?:is|are|was|were)\s+(.{1,200})",
    re.I)
_POSS_EQ = re.compile(
    r"\b(?:my|our)\s+([A-Za-z][\w '\-]{0,40}?)\s*(?:=|:)\s*(.{1,200})")
_CHANGE = re.compile(
    r"\b(?:change|update|correct|set)\s+(?:my|our)\s+"
    r"([A-Za-z][\w '\-]{0,40}?)\s+to\s+(.{1,200})", re.I)
_NOW = re.compile(
    r"\b(?:my|our)\s+([A-Za-z][\w '\-]{0,40}?)\s+is\s+now\s+(.{1,200})", re.I)
_ACTUALLY = re.compile(
    r"^(?:actually|correction|no)[,:]\s+(?:my\s+)?"
    r"([A-Za-z][\w '\-]{0,40}?)\s+(?:is|was)\s+(.{1,200})", re.I)
_PREF = re.compile(
    r"\bI\s+(prefer|like|love|hate|dislike|always use|never use|usually use|"
    r"don't like|do not like)\s+(.{1,200})", re.I)
_PROC = re.compile(
    r"\b(?:to|when you want to)\s+([A-Za-z][\w '\-]{2,60}?)\s*[:,]\s*"
    r"(?:first|1[.)])\s*(.{2,300})", re.I)
_STEPS = re.compile(
    r"^(?:steps?|procedure|recipe|checklist)\s*"
    r"(?:for\s+([A-Za-z][\w '\-]{2,60}?))?\s*:\s*(.{2,300})", re.I)
_WHEN = re.compile(
    r"^when\s+(.{3,80}?),\s*(?:do|use|run|always)\s+(.{2,200})", re.I)
_EVENT = re.compile(
    r"\b(yesterday|today|last (?:night|week|month|year)|"
    r"on \d{4}-\d{2}-\d{2}|in \d{4}|\d{1,2}/\d{1,2}/\d{2,4})\b(.*)", re.I)
_PAST = re.compile(
    r"\b(?:I|we)\s+(?:[a-z]+ed|went|bought|met|saw|did|had|was|were|got|made|"
    r"sent|paid|booked|moved|started|finished|ate|drove|flew|took|gave|told|"
    r"wrote|ran)\b", re.I)
_KV = re.compile(
    r"^\s*(?:[-*]\s*)?([A-Za-z][\w .'\-/]{1,40}?)\s*(?::|=)\s+(.{1,300})$")
_KV_BAD = frozenset((
    "http", "https", "www", "note", "notes", "step", "steps", "todo",
    "example", "e.g", "i.e", "warning", "tip", "see", "figure", "table"))
_POSS_VERB = re.compile(
    r"\b(?:my|our)\s+([A-Za-z][\w '\-]{0,40}?)\s+"
    r"((?:works?|lives?|studies|goes|moved|started|ends?|opens?|closes?)\b.{1,160})",
    re.I)
_BARE = re.compile(
    r"^(?:the\s+)?([A-Za-z][\w '\-]{1,40}?)\s+(?:is|are|was|were)\s+(.{1,200})",
    re.I)
_BAD_VALUES = frozenset((
    "what", "who", "where", "when", "why", "how", "which", "it", "that",
    "this", "something", "anything", "nothing"))
_BAD_KEYS = frozenset((
    "it", "that", "this", "there", "here", "they", "we", "i", "you", "he",
    "she", "one", "what", "who", "which", "someone", "something"))


def _value(raw):
    value = " ".join(str(raw or "").split()).strip(" .,;:!?\"'`")
    # a second assertion in the same sentence is another memory, not this value
    value = re.split(r"\s+(?:and|but)\s+(?=(?:my|our)\s+)", value, maxsplit=1)[0]
    # trailing discourse markers are how a correction is phrased, not its value
    value = re.sub(r"\s+(?:actually|too|as well|though|by the way|anyway)$",
                   "", value, flags=re.I).strip(" .,;:!?")
    return value[:MAX_VALUE]


def _good_value(value):
    return bool(value) and value.lower() not in _BAD_VALUES \
        and not value.endswith("?")


def _candidate(kind, key, value, text, explicit=False):
    key = _key_norm(key)
    value = _value(value)
    if not key or not _good_value(value):
        return None
    if secret_in(key) or secret_in(value):
        return None
    return Candidate(kind=kind, key=key, value=value,
                     text=" ".join(str(text or "").split())[:MAX_TEXT],
                     explicit=bool(explicit))


def _corrections(sentence, explicit):
    match = (_CHANGE.search(sentence) or _NOW.search(sentence)
             or _ACTUALLY.search(sentence))
    if not match:
        return None
    return _candidate("fact", match.group(1), match.group(2), sentence, True)


def _possessive(sentence, explicit):
    match = _POSS.search(sentence) or _POSS_EQ.search(sentence)
    if not match:
        return None
    return _candidate("fact", match.group(1), match.group(2), sentence, explicit)


def _possessive_verb(sentence, explicit):
    match = _POSS_VERB.search(sentence)
    if not match:
        return None
    return _candidate("fact", match.group(1), match.group(2), sentence, explicit)


def _preference(sentence, explicit):
    match = _PREF.search(sentence)
    if not match:
        return None
    obj = _value(match.group(2))
    # the head of the preferred noun phrase is the key: "metric units" and
    # "imperial units" are two answers about units, so the newer supersedes
    lhs = re.split(r"\s+over\s+|\s+instead of\s+", obj, maxsplit=1)[0]
    head = (_content(lhs) or _content(match.group(1)) or ["preference"])[-1]
    return _candidate("preference", "preference:" + head, obj, sentence,
                      explicit)


def _procedure(sentence, explicit):
    match = _PROC.search(sentence) or _STEPS.search(sentence) \
        or _WHEN.search(sentence)
    if not match:
        return None
    trigger = _value(match.group(1))
    steps = _value(match.group(2))
    key = "procedure:" + " ".join((_content(trigger) or ["steps"])[:3])
    return _candidate("procedure", key, steps or trigger, sentence, explicit)


def _episode(sentence, explicit):
    match = _EVENT.search(sentence)
    past = _PAST.search(sentence)
    if not match or not past:
        return None
    when = _norm(match.group(1))
    value = _value(match.group(2).lstrip(" ,:;-")) or sentence
    subject = " ".join(_content(value)[:3]) or _norm(past.group(0))
    return _candidate("episode", "episode:%s:%s" % (when, subject), value,
                      sentence, explicit)


def _kv_line(sentence, explicit):
    match = _KV.match(sentence)
    if not match:
        return None
    key = _norm(match.group(1))
    if key in _KV_BAD or key.startswith(("http", "www")):
        return None
    return _candidate("fact", key, match.group(2), sentence, explicit)


def _bare(sentence, explicit):
    match = _BARE.match(sentence)
    if not match:
        return None
    key = _norm(match.group(1))
    if key in _BAD_KEYS or key.split()[0] in _BAD_KEYS:
        return None
    return _candidate("fact", match.group(1), match.group(2), sentence, explicit)


_RULES = (_corrections, _possessive, _possessive_verb, _preference, _procedure,
          _episode, _kv_line)


def _sentences(text):
    body = str(text or "")[:_cap_value("imprint_max_scan_chars", MAX_SCAN_CHARS)]
    out = []
    for raw in _SENTENCE_SPLIT.split(body):
        line = raw.strip(" \t\r\n*-•")
        if not line.strip():
            continue
        words = out[-1].split() if out else []
        if words and words[-1].rstrip(".").lower() in _ABBREV:
            out[-1] = out[-1] + " " + line
        else:
            out.append(line)
        if len(out) >= MAX_SENTENCES:
            break
    return out


def _extract_sentence(sentence, documentary=False):
    explicit = False
    body = sentence
    match = _EXPLICIT.match(sentence)
    if match:
        explicit = True
        body = match.group(1).strip()
    for rule in _RULES:
        candidate = rule(body, explicit)
        if candidate is not None:
            return [candidate]
    # A document is prose whose plain declarative sentences are its content,
    # so "the deposit is 1200 euros" is a claim worth keeping. A chat turn is
    # not: there, only an explicit lesson gets the bare-statement reading.
    if explicit or documentary:
        candidate = _bare(body, explicit)
        if candidate is not None:
            return [candidate]
    return []


def extract(text, documentary=False):
    """Durable claims in one text, deduped, with what was refused and why.

    Returns (candidates, stats). ``stats["secrets"]`` counts sentences dropped
    for carrying credentials; the value is never kept, here or later.
    """
    stats = {"sentences": 0, "secrets": 0}
    found = []
    seen = set()
    for sentence in _sentences(text):
        stats["sentences"] += 1
        if secret_in(sentence):
            stats["secrets"] += 1
            continue
        for candidate in _extract_sentence(sentence, documentary):
            marker = (candidate.kind, candidate.key, _norm(candidate.value))
            if marker in seen:
                continue
            seen.add(marker)
            found.append(candidate)
    return found, stats


_CORRECTION_MARK = re.compile(
    r"(?:^|\b)(?:actually|correction|instead)\b|"
    r"\b(?:change|update|correct|set)\s+(?:my|our)\b|"
    r"\bis\s+now\b|^(?:no|nope)[,:]", re.I)


def _correction_like(text):
    """Phrased as a correction, whatever the extractor made of it."""
    return bool(_CORRECTION_MARK.search(str(text or "")))


# ---------------------------------------------------------------------------
# consolidation: merge, supersede, conflict, cap, decay
# ---------------------------------------------------------------------------

def _importance(candidate, hits=1):
    base = BASE_IMPORTANCE.get(candidate.kind, 0.5)
    if candidate.explicit:
        base += 0.15
    base += 0.05 * min(3, max(0, hits - 1))
    return round(min(1.0, base), 4)


def _ts_of(entry):
    for name in ("valid_from", "asserted_at", "last_seen"):
        value = entry.get(name)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0


def _base_id(owner, candidate, ts):
    raw = "%s\x1f%s\x1f%s\x1f%s\x1f%d" % (
        owner, candidate.kind, candidate.key, _norm(candidate.value),
        int(ts or 0))
    return "imp_" + hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:12]


def _unique_id(entries, base):
    taken = {str(e.get("id")) for e in entries}
    if base not in taken:
        return base
    index = 2
    while "%s-%d" % (base, index) in taken:
        index += 1
    return "%s-%d" % (base, index)


def _new_entry(candidate, owner, provenance, ts, entries):
    entry = {
        "id": _unique_id(entries, _base_id(owner, candidate, ts)),
        "owner": str(owner),
        "kind": candidate.kind,
        "key": candidate.key,
        "value": candidate.value,
        "text": candidate.text,
        "provenance": [provenance] if provenance else [],
        "asserted_at": ts,
        "valid_from": ts,
        "valid_to": None,
        "last_seen": ts,
        "status": "active",
        "supersedes": None,
        "superseded_by": None,
        "conflict_with": [],
        "importance": _importance(candidate),
        "pinned": bool(candidate.explicit),
        "hits": 1,
        "confidence": 0.9 if candidate.explicit else 0.65,
    }
    return entry


def _provenance(old, new):
    rows = [dict(r) for r in (old or []) if isinstance(r, dict)]
    if new:
        marker = json.dumps(new, sort_keys=True, default=str)
        if all(json.dumps(r, sort_keys=True, default=str) != marker
               for r in rows):
            rows.append(dict(new))
    return rows[-MAX_PROVENANCE:]


def _merge(entry, candidate, provenance, ts):
    entry["provenance"] = _provenance(entry.get("provenance"), provenance)
    entry["hits"] = int(entry.get("hits") or 1) + 1
    if ts is not None:
        entry["last_seen"] = max(float(entry.get("last_seen") or 0),
                                 float(ts))
    entry["importance"] = round(min(1.0, max(
        float(entry.get("importance") or 0.0),
        _importance(candidate, hits=entry["hits"]))), 4)
    if candidate.explicit:
        entry["pinned"] = True
        entry["confidence"] = max(float(entry.get("confidence") or 0.0), 0.9)


def _supersede(old, new, ts):
    old["status"] = "superseded"
    old["valid_to"] = ts if ts is not None else time.time()
    old["superseded_by"] = new["id"]
    old["conflict_with"] = [x for x in (old.get("conflict_with") or [])
                            if x != new["id"]]
    if new.get("supersedes") is None:
        new["supersedes"] = old["id"]
    if new.get("valid_from") is None:
        new["valid_from"] = old["valid_to"]


def _conflict(a, b):
    a["conflict_with"] = sorted(set(a.get("conflict_with") or []) | {b["id"]})
    b["conflict_with"] = sorted(set(b.get("conflict_with") or []) | {a["id"]})


def _consolidate(data, candidate, owner, source, provenance, ts, now):
    entries = data.setdefault("entries", [])
    same = [e for e in entries
            if str(e.get("owner")) == str(owner)
            and e.get("kind") == candidate.kind
            and _key_norm(e.get("key")) == candidate.key
            and e.get("status") == "active"]
    for entry in same:
        # a stored key from before canonicalisation is migrated on first touch,
        # and the old spelling stays as an alias for provenance
        if entry.get("key") != candidate.key:
            aliases = entry.get("key_aliases")
            if not isinstance(aliases, list):
                aliases = entry["key_aliases"] = []
            if entry.get("key") not in aliases:
                aliases.append(entry.get("key"))
                del aliases[:-8]
            entry["key"] = candidate.key
    exact = [e for e in same if _norm(e.get("value")) == _norm(candidate.value)]
    if exact:
        _merge(exact[0], candidate, provenance, ts)
        return "merged"
    entry = _new_entry(candidate, owner, provenance, ts, entries)
    if same and candidate.kind != "episode":
        dated = [e for e in same
                 if e.get("valid_from") is not None or e.get("asserted_at") is not None]
        newest = max(same, key=lambda e: (_ts_of(e), e.get("id") or ""))
        if ts is not None and (not dated or float(ts) >= _ts_of(newest)):
            # newer evidence closes every open assertion of the key
            for old in same:
                _supersede(old, entry, ts)
            entries.append(entry)
            return "superseded"
        if ts is None and not dated:
            # two undated assertions disagree: keep both, refuse to choose
            for old in same:
                _conflict(old, entry)
            entries.append(entry)
            return "conflicted"
        # older, or undated against dated: history, never the current answer
        entry["status"] = "superseded"
        entry["valid_to"] = _ts_of(newest) or now
        entry["superseded_by"] = newest.get("id")
        entries.append(entry)
        return "superseded"
    entries.append(entry)
    return "written"


def _score(entry, now):
    """Salience: importance with evidence, decayed by age unless pinned."""
    if entry.get("status") != "active":
        return 0.0
    base = float(entry.get("importance") or 0.0)
    hits = int(entry.get("hits") or 1)
    base *= 1.0 + 0.1 * min(3, max(0, hits - 1))
    if entry.get("pinned"):
        return base
    last = (entry.get("last_seen") if entry.get("last_seen") is not None
            else entry.get("asserted_at") if entry.get("asserted_at") is not None
            else entry.get("valid_from"))
    age_days = (max(0.0, now - float(last)) / 86400.0) if last is not None else 0.0
    half = HALF_LIFE_DAYS.get(entry.get("kind"), 90.0)
    return base * math.exp(-math.log(2.0) * age_days / half)


def _cap(data, owner, now):
    entries = data.get("entries") or []
    mine = [e for e in entries
            if str(e.get("owner")) == str(owner)
            and e.get("status") == "active"]
    keep = _cap_value("imprint_max_entries", MAX_ENTRIES)
    if len(mine) <= keep:
        return 0
    mine.sort(key=lambda e: (_score(e, now), e.get("id") or ""))
    excess = len(mine) - keep
    for entry in mine[:excess]:
        entry["status"] = "forgotten"
        entry["valid_to"] = now
        entry["forgotten_reason"] = "capacity"
    return excess


def _maintain(data, owner, now):
    """Hourly, bounded housekeeping: decay to a tombstone, prune by age."""
    if now - float(data.get("maintained_at") or 0.0) < MAINTAIN_SECONDS:
        return {"forgotten": 0, "pruned": 0}
    data["maintained_at"] = now
    retention = float(os.environ.get(RETENTION_ENV)
                      or _cap_value("imprint_retention_days", 180)) * 86400.0
    forgotten = pruned = 0
    kept = []
    for entry in data.get("entries") or []:
        mine = str(entry.get("owner")) == str(owner)
        status = entry.get("status")
        if mine and status == "active" and not entry.get("pinned"):
            last = (entry.get("last_seen") if entry.get("last_seen") is not None
                    else entry.get("asserted_at"))
            if last is not None and _score(entry, now) < FORGET_FLOOR \
                    and now - float(last) > FORGET_AFTER_DAYS * 86400.0:
                entry["status"] = "forgotten"
                entry["valid_to"] = now
                entry["forgotten_reason"] = "decay"
                forgotten += 1
                status = "forgotten"
        if status in ("forgotten", "superseded"):
            ended = float(entry.get("valid_to") or 0.0)
            keep = (FORGOTTEN_RETENTION_DAYS if status == "forgotten"
                    else SUPERSEDED_RETENTION_DAYS) * 86400.0
            if ended and now - ended > max(retention, keep):
                pruned += 1
                continue
        kept.append(entry)
    data["entries"] = kept
    return {"forgotten": forgotten, "pruned": pruned}


def _counts(data, owner, now):
    mine = [e for e in data.get("entries") or []
            if str(e.get("owner")) == str(owner)]
    active = [e for e in mine if e.get("status") == "active"]
    by_status = {}
    for entry in mine:
        status = entry.get("status", "?")
        by_status[status] = by_status.get(status, 0) + 1
    saliences = [_score(entry, now) for entry in active]
    return {"entries": len(mine), "active": len(active),
            "by_status": by_status,
            "min_salience": round(min(saliences), 4) if saliences else None}


def _proposals(data, owner, now, limit=50):
    """Read-only review list: what a sleep pass would change, and what it can't.

    Nothing here is applied. A supersede or a correction review is a human
    decision; maintenance (decay, prune, cap) is the part ``sleep(apply=True)``
    may perform on its own.
    """
    limit = max(1, int(limit))
    mine = [e for e in data.get("entries") or []
            if str(e.get("owner")) == str(owner)]
    active = [e for e in mine if e.get("status") == "active"]
    by_key = {}
    for entry in active:
        by_key.setdefault((entry.get("kind"), _key_norm(entry.get("key"))),
                          []).append(entry)
    proposals = []
    for (kind, key), group in sorted(by_key.items(),
                                    key=lambda kv: str(kv[0])):
        if len(group) < 2:
            continue
        group.sort(key=lambda e: (-_ts_of(e), e.get("id") or ""))
        winner = group[0]
        for loser in group[1:]:
            proposals.append({
                "action": "supersede", "kind": kind, "key": key,
                "keep_id": winner.get("id"), "drop_id": loser.get("id"),
                "reason": "newer evidence for the same canonical key"})
    for entry in active:
        last = (entry.get("last_seen") if entry.get("last_seen") is not None
                else entry.get("asserted_at"))
        salience = _score(entry, now)
        if (not entry.get("pinned")) and salience < FORGET_FLOOR \
                and last is not None \
                and now - float(last) > FORGET_AFTER_DAYS * 86400.0:
            proposals.append({
                "action": "tombstone", "key": entry.get("key"),
                "drop_id": entry.get("id"),
                "reason": "salience %.4f below floor %.2f"
                          % (salience, FORGET_FLOOR)})
    for entry in mine:
        canonical = _key_norm(entry.get("key"))
        if entry.get("status") == "active" and canonical != entry.get("key"):
            proposals.append({
                "action": "canonicalize_key", "id": entry.get("id"),
                "from": entry.get("key"), "to": canonical,
                "reason": "key is not canonical"})
    for event in data.get("events") or []:
        if str(event.get("owner")) == str(owner) \
                and event.get("type") == "no_candidate":
            proposals.append({
                "action": "review_correction", "event_id": event.get("id"),
                "reason": event.get("reason"), "ts": event.get("ts")})
    total = len(proposals)
    return {"proposals": proposals[:limit], "proposal_count": total,
            "proposals_truncated": total > limit}


def sleep(owner="default", apply=False, now=None, workspace=None, limit=50):
    """One bounded sleep pass: maintain and propose without a new claim.

    The pilot finding this answers: ``_maintain`` only ran inside a write, so
    an idle agent never slept. ``apply=False`` is a dry run: it reads,
    simulates maintenance on a copy and reports, but never saves. ``apply=True``
    performs exactly the maintenance a write would (decay to tombstone, prune
    past retention, capacity cap) and records the pass as an event. Proposals
    are always reported and never auto-applied: a supersede is a review.
    """
    now = time.time() if now is None else float(now)
    path = store_path(owner, workspace)
    with _file_lock(path):
        data = _load(path)
        working = data if apply else copy.deepcopy(data)
        before = _counts(working, owner, now)
        due = (now - float(data.get("maintained_at") or 0.0)
               >= MAINTAIN_SECONDS)
        maintenance = _maintain(working, owner, now)
        capped = _cap(working, owner, now)
        planned = _proposals(working, owner, now, limit=limit)
        after = _counts(working, owner, now)
        if apply:
            _record_event(working, owner, "maintenance", "sleep_pass", now)
            _save(path, working)
        report = {
            "owner": str(owner), "store": path, "now": now,
            "mode": "apply" if apply else "dry-run",
            "maintenance_due": due,
            "forgotten": maintenance.get("forgotten", 0),
            "pruned": maintenance.get("pruned", 0),
            "capped": capped,
            "before": before, "after": after,
            "proposal_count": planned["proposal_count"],
            "proposals_truncated": planned["proposals_truncated"],
            "proposals": planned["proposals"],
            "events": [
                {"id": e.get("id"), "type": e.get("type"),
                 "reason": e.get("reason"), "ts": e.get("ts")}
                for e in (working.get("events") or [])
                if str(e.get("owner")) == str(owner)][-10:],
        }
    return report


# ---------------------------------------------------------------------------
# writing: one turn, one document, one explicit statement
# ---------------------------------------------------------------------------

def imprint(text, owner="default", source="conversation", provenance=None,
            ts=None, now=None, workspace=None, max_items=None):
    """Extract and consolidate one text. Returns what each candidate became."""
    stats = {"written": 0, "merged": 0, "superseded": 0, "conflicted": 0,
             "secrets": 0, "skipped": 0, "forgotten": 0, "pruned": 0,
             "no_candidate": 0}
    candidates, extraction = extract(text)
    stats["secrets"] = extraction.get("secrets", 0)
    if not candidates:
        if _correction_like(text):
            now = time.time() if now is None else float(now)
            path = store_path(owner, workspace)
            with _file_lock(path):
                data = _load(path)
                _record_event(
                    data, owner, "no_candidate", "correction_without_candidate",
                    now, provenance,
                    excerpt=None if extraction.get("secrets") else text)
                _save(path, data)
            stats["no_candidate"] = 1
        return stats
    now = time.time() if now is None else float(now)
    cap = MAX_PER_TURN if max_items is None else max(1, int(max_items))
    path = store_path(owner, workspace)
    with _file_lock(path):
        data = _load(path)
        for candidate in candidates[:cap]:
            outcome = _consolidate(data, candidate, owner, source,
                                   provenance, ts, now)
            stats[outcome] = stats.get(outcome, 0) + 1
        stats["skipped"] = max(0, len(candidates) - cap)
        stats["forgotten"] += _cap(data, owner, now)
        maintenance = _maintain(data, owner, now)
        stats["forgotten"] += maintenance["forgotten"]
        stats["pruned"] = maintenance["pruned"]
        if stats["forgotten"] or stats["pruned"] or any(
                stats[name] for name in ("written", "merged", "superseded",
                                         "conflicted")):
            _save(path, data)
    return stats


def imprint_turn(user_text, owner="default", session_id=None, index=None,
                 ts=None, workspace=None):
    """Automatic imprint of what a person said in one turn (opt-in)."""
    if not enabled() or not str(user_text or "").strip():
        return None
    provenance = {"source": "conversation", "session": session_id,
                  "turn": index, "ts": ts}
    return imprint(user_text, owner=owner, source="conversation",
                   provenance=provenance, ts=ts, workspace=workspace)


def _decode(chunk):
    if isinstance(chunk, (bytes, bytearray)):
        return bytes(chunk).decode("utf-8", "replace")
    return str(chunk or "")


def _digest(chunk):
    if isinstance(chunk, (bytes, bytearray)):
        return hashlib.sha256(bytes(chunk)).hexdigest()[:16]
    return hashlib.sha256(str(chunk).encode("utf-8", "replace")).hexdigest()[:16]


def _paragraphs(text):
    """(section, paragraph) pairs, tracking the last markdown heading."""
    section = ""
    for block in re.split(r"\n\s*\n", str(text or "")):
        block = block.strip()
        if not block:
            continue
        heading = re.match(r"^#{1,6}\s+(.+)$", block)
        if heading and "\n" not in block:
            section = heading.group(1).strip()[:80]
            continue
        yield section, block[:_cap_value("imprint_max_scan_chars", MAX_SCAN_CHARS)]


def _imprint_units(docs, owner, workspace):
    """Consolidate a batch of (digest, units, ts) documents under one lock.

    A unit is (path, section, anchor, text). One digest per document makes
    re-imprinting unchanged content a dictionary lookup rather than a rewrite.
    """
    stats = {"written": 0, "merged": 0, "superseded": 0, "conflicted": 0,
             "secrets": 0, "documents": 0, "skipped_documents": 0,
             "forgotten": 0, "pruned": 0}
    path = store_path(owner, workspace)
    now = time.time()
    with _file_lock(path):
        data = _load(path)
        seen = data.setdefault("seen", {})
        for digest, units, ts in docs:
            marker = "%s:%s" % (owner, digest)
            if marker in seen:
                stats["skipped_documents"] += 1
                continue
            budget = _cap_value("imprint_max_per_document", MAX_PER_DOCUMENT)
            for doc_path, section, anchor, text in units:
                if budget <= 0:
                    break
                provenance = {"source": "document", "path": doc_path,
                              "section": section,
                              "anchor": list(anchor or []),
                              "digest": digest}
                candidates, extraction = extract(text, documentary=True)
                stats["secrets"] += extraction.get("secrets", 0)
                for candidate in candidates[:budget]:
                    outcome = _consolidate(data, candidate, owner, "document",
                                           provenance, ts, now)
                    stats[outcome] = stats.get(outcome, 0) + 1
                    budget -= 1
            seen[marker] = now
            stats["documents"] += 1
        seen_cap = _cap_value("imprint_max_seen", MAX_SEEN)
        if len(seen) > seen_cap:
            for marker in sorted(seen, key=lambda k: (seen[k], k))[
                    :len(seen) - seen_cap]:
                del seen[marker]
        stats["forgotten"] += _cap(data, owner, now)
        maintenance = _maintain(data, owner, now)
        stats["forgotten"] += maintenance["forgotten"]
        stats["pruned"] = maintenance["pruned"]
        if stats["documents"] or stats["forgotten"] or stats["pruned"]:
            _save(path, data)
    return stats


def imprint_document(path, owner="default", body=None, sections=None, ts=None,
                     workspace=None):
    """Imprint one document, once per content digest.

    ``sections`` rows may carry text directly ({"section", "text", "anchor"})
    or a byte span into ``body`` ({"section", "start", "end"}).
    """
    path = os.path.abspath(str(path))
    if body is None:
        try:
            with open(path, "rb") as handle:
                body = handle.read(DOC_MAX_BYTES)
        except OSError:
            return {"written": 0, "documents": 0, "skipped_documents": 0,
                    "note": "unreadable"}
    if ts is None:
        try:
            ts = os.path.getmtime(path)
        except OSError:
            ts = None
    digest = _digest(body)
    units = []
    if sections:
        for row in sections:
            if not isinstance(row, dict):
                continue
            text = row.get("text")
            anchor = row.get("anchor")
            if text is None:
                try:
                    start = int((anchor or [row.get("start") or 0])[0])
                    end = int((anchor or [0, row.get("end") or 0])[-1])
                except (TypeError, ValueError):
                    continue
                text = _decode(body[start:end])
            units.append((path, str(row.get("section") or ""), anchor, text))
    else:
        for section, paragraph in _paragraphs(_decode(body)):
            units.append((path, section, None, paragraph))
    return _imprint_units([(digest, units, ts)], owner, workspace)


def imprint_sections(doc, sections, files=(), owner="default", ts=None,
                     workspace=None):
    """Imprint the sections an ingest produced: bytes plus section spans.

    ``sections`` is the ingest's own structure ({"file", "start", "end",
    "section"}), so an imprint cites the same file, section and byte range the
    documentary mirror does. One digest per file: an unchanged file is one
    lookup, not one write per section.
    """
    by_file = {}
    for row in sections or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("file") or "")
        try:
            start = int(row.get("start") or 0)
            end = int(row.get("end") or 0)
        except (TypeError, ValueError):
            continue
        if not name or end <= start:
            continue
        by_file.setdefault(name, []).append(
            (start, end, str(row.get("section") or "")))
    paths = {os.path.basename(str(p)): os.path.abspath(str(p))
             for p in files or ()}
    docs = []
    for name in sorted(by_file):
        spans = sorted(by_file[name])
        chunk = b"".join(doc[s:e] for s, e, _ in spans)
        digest = _digest(chunk)
        units = [(paths.get(name, name), section, [start, end],
                  _decode(doc[start:end]))
                 for start, end, section in spans]
        docs.append((digest, units, ts))
    if not docs:
        return {"written": 0, "documents": 0, "skipped_documents": 0}
    return _imprint_units(docs, owner, workspace)


# ---------------------------------------------------------------------------
# reading: retrieval, inspection, forgetting
# ---------------------------------------------------------------------------

def search(owner="default", query="", limit=8, now=None, kinds=None,
           workspace=None):
    """Active imprints of one owner, ranked for a question.

    Relevance gates (an entry sharing nothing with the question is dropped),
    salience breaks ties, and the result is deterministic: same store, query
    and clock, same order.
    """
    data = _load(store_path(owner, workspace))
    now = time.time() if now is None else float(now)
    entries = [e for e in data.get("entries") or []
               if str(e.get("owner")) == str(owner)
               and e.get("status") == "active"
               and (not kinds or e.get("kind") in kinds)]
    query_tokens = [t for t in (_stem(m.group(0)) for m in
                                _TOKEN_RE.finditer(str(query or "").lower()))
                    if t not in _STOP]
    qset = set(query_tokens)
    vocab = [_words("%s %s %s" % (e.get("key") or "", e.get("value") or "",
                                 e.get("text") or "")) for e in entries]
    df = {}
    for words in vocab:
        for word in words:
            df[word] = df.get(word, 0) + 1
    total = max(1, len(entries))
    idf = {t: math.log((total + 1.0) / (df.get(t, 0) + 1.0)) + 1.0
           for t in qset}
    qsum = sum(idf.values()) or 1.0
    scored = []
    for entry, words in zip(entries, vocab):
        overlap = sum(idf[t] for t in qset if _hit(t, words))
        coverage = overlap / qsum
        if qset and coverage <= 0.0:
            continue
        salience = _score(entry, now)
        rank = (coverage * (0.5 + 0.5 * min(1.0, salience))) if qset \
            else salience
        scored.append((rank, salience, entry))
    scored.sort(key=lambda row: (-row[0], -row[1], row[2].get("id") or ""))
    out = []
    for rank, salience, entry in scored[:max(1, int(limit))]:
        item = dict(entry)
        item["score"] = round(rank, 4)
        item["salience"] = round(salience, 4)
        out.append(item)
    return out


def inspect(owner="default", kind=None, status=None, query="", limit=50,
            now=None, workspace=None):
    """What one owner's store holds, newest/most salient first, read-only."""
    data = _load(store_path(owner, workspace))
    now = time.time() if now is None else float(now)
    wanted = _words(query)
    out = []
    for entry in data.get("entries") or []:
        if str(entry.get("owner")) != str(owner):
            continue
        if kind and entry.get("kind") != kind:
            continue
        if status and entry.get("status") != status:
            continue
        if wanted:
            have = _words("%s %s %s" % (entry.get("key") or "",
                                       entry.get("value") or "",
                                       entry.get("text") or ""))
            if not all(_hit(t, have) for t in wanted):
                continue
        item = dict(entry)
        item["salience"] = round(_score(entry, now), 4)
        out.append(item)
    out.sort(key=lambda e: (-e["salience"], -_ts_of(e), e.get("id") or ""))
    return out[:max(1, int(limit))]


def forget(owner="default", target=None, kind=None, reason="manual", now=None,
           workspace=None):
    """Mark matching entries forgotten. Never crosses the owner boundary.

    A target is an id or a phrase; ``*`` with a kind (or alone) clears
    everything this owner has, and is the only way to do that, so an empty
    call cannot wipe a store by accident. History is tombstoned, not erased:
    the entry keeps what it said and why it stopped.
    """
    target = str(target or "").strip()
    if not target and not kind:
        return {"forgotten": 0, "ids": [],
                "note": "name a target or a kind (target '*' clears all)"}
    path = store_path(owner, workspace)
    now = time.time() if now is None else float(now)
    wanted = _words(target) if target and target != "*" else set()
    ids = []
    with _file_lock(path):
        data = _load(path)
        for entry in data.get("entries") or []:
            if str(entry.get("owner")) != str(owner):
                continue
            exact_id = target and entry.get("id") == target
            if entry.get("status") != "active" and not exact_id:
                continue
            if kind and entry.get("kind") != kind:
                continue
            if target and target != "*" and not exact_id:
                have = _words("%s %s %s" % (entry.get("key") or "",
                                           entry.get("value") or "",
                                           entry.get("text") or ""))
                if not wanted or not all(_hit(t, have) for t in wanted):
                    continue
            entry["status"] = "forgotten"
            entry["valid_to"] = now
            entry["forgotten_reason"] = reason
            ids.append(entry.get("id"))
        if ids:
            _save(path, data)
    return {"forgotten": len(ids), "ids": ids}


def stats(owner="default", now=None, workspace=None):
    """Counts and size for one owner's store."""
    path = store_path(owner, workspace)
    data = _load(path)
    now = time.time() if now is None else float(now)
    mine = [e for e in data.get("entries") or []
            if str(e.get("owner")) == str(owner)]
    my_events = [e for e in data.get("events") or []
                 if str(e.get("owner")) == str(owner)]
    by_kind = {}
    by_status = {}
    for entry in mine:
        by_kind[entry.get("kind", "?")] = by_kind.get(entry.get("kind", "?"), 0) + 1
        by_status[entry.get("status", "?")] = by_status.get(
            entry.get("status", "?"), 0) + 1
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    stamps = [_ts_of(e) for e in mine if _ts_of(e)]
    return {"store": path, "owner": str(owner), "entries": len(mine),
            "active": by_status.get("active", 0), "by_kind": by_kind,
            "by_status": by_status, "bytes": size,
            "oldest": min(stamps) if stamps else None,
            "newest": max(stamps) if stamps else None,
            "maintained_at": data.get("maintained_at"),
            "document_digests": len(data.get("seen") or {}),
            "events": len(my_events),
            "pending_corrections": sum(
                1 for e in my_events if e.get("type") == "no_candidate")}


def export(owner="default", workspace=None):
    """One owner's memory as a portable document (inspection and backup)."""
    data = _load(store_path(owner, workspace))
    return {"format": "rebar.imprint/v1", "owner": str(owner),
            "exported_at": time.time(),
            "entries": [dict(e) for e in data.get("entries") or []
                        if str(e.get("owner")) == str(owner)]}


# ---------------------------------------------------------------------------
# command line: the manual path a person has over their own memory
# ---------------------------------------------------------------------------

def _json(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def main(argv):
    parser = argparse.ArgumentParser(
        description="Inspect, imprint and forget rebar's distilled memory.")
    parser.add_argument("command", choices=("inspect", "forget", "imprint",
                                            "document", "stats", "export",
                                            "sleep"))
    parser.add_argument("target", nargs="?", default=None,
                        help="forget: id or phrase ('*' for all); "
                             "document: path")
    parser.add_argument("--user", default="default")
    parser.add_argument("--kind", default=None)
    parser.add_argument("--status", default=None)
    parser.add_argument("--query", default="")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--text", default=None)
    parser.add_argument("--store", default=None)
    parser.add_argument("--apply", action="store_true",
                        help="sleep: perform maintenance instead of a dry run")
    args = parser.parse_args(argv[1:])
    if args.store:
        os.environ[STORE_ENV] = args.store
    if args.command == "inspect":
        _json(inspect(args.user, kind=args.kind, status=args.status,
                      query=args.query, limit=args.limit))
        return 0
    if args.command == "forget":
        _json(forget(args.user, target=args.target, kind=args.kind))
        return 0
    if args.command == "imprint":
        text = args.text if args.text is not None else (args.target or "")
        _json(imprint(text, owner=args.user))
        return 0
    if args.command == "document":
        if not args.target:
            parser.error("document needs a path")
        _json(imprint_document(args.target, owner=args.user))
        return 0
    if args.command == "stats":
        _json(stats(args.user))
        return 0
    if args.command == "export":
        _json(export(args.user))
        return 0
    if args.command == "sleep":
        _json(sleep(args.user, apply=args.apply, limit=args.limit))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
