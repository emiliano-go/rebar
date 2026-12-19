"""fused_core submodule: fused_core_bundle (split of fused_core.py)."""
from __future__ import annotations

import itertools
import json
import math
import os
import re
from dataclasses import dataclass, field

ENV = "REBAR_FUSED_CORE"

PROMPT_ENV = "REBAR_FUSED_PROMPT"

ADAPTER_ENV = "REBAR_FUSED_ADAPTER"

MARGIN_ENV = "REBAR_FUSED_MARGIN"

MODES = ("slots", "grammar", "select", "verify")

DEFAULT_MODES = ()          # opt-in: the deterministic path is the default

_OFF = frozenset()

def modes():
    """The fused-core modes this process enables (env is live)."""
    raw = os.environ.get(ENV)
    if raw is None or not raw.strip():
        return frozenset(DEFAULT_MODES)
    low = raw.strip().lower()
    if low in ("0", "off", "none", "false"):
        return _OFF
    out = set()
    for part in raw.replace(";", ",").split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p in ("1", "on", "all", "true", "yes"):
            out.update(MODES)
        elif p == "default":
            out.update(DEFAULT_MODES)
        elif p in MODES:
            out.add(p)
        elif p.startswith("-") and p[1:] in MODES:
            out.discard(p[1:])
    return frozenset(out)

def on(mode):
    return mode in modes()

def active():
    return bool(modes())

KINDS = ("value", "evidence", "memory", "verification")

_KIND_INDEX = {k: i for i, k in enumerate(KINDS)}

AUTHORITIES = ("user", "record", "document", "organ", "computed",
               "imprint", "memory", "summary")

CITABLE = frozenset(("user", "record", "document", "organ", "computed"))

GUIDANCE = frozenset(("imprint", "memory", "summary"))

_AUTH_RANK = {a: len(AUTHORITIES) - i for i, a in enumerate(AUTHORITIES)}

_FAMILIES = {
    "amount": ("amount", "money", "number", "num", "total", "price", "cost"),
    "date": ("date", "day", "due"),
    "time": ("time", "hour", "at"),
    "person": ("person", "who", "name", "contact"),
    "text": ("text", "item", "title", "key", "value", "query", "subject",
             "term", "place", "topic", "book", "med", "food"),
}

_FAMILY_OF = {}

for _family, _names in _FAMILIES.items():
    for _name in _names:
        _FAMILY_OF[_name] = _family

_TEMPLATE_SLOT = {
    "a": "text", "b": "text", "bk": "text", "c": "text", "m": "text",
    "v": "text", "q": "text", "n": "amount", "p": "person", "d": "date",
    "t": "time",
}

_LETTER_FIELD = {"a": "item", "b": "item", "bk": "title", "c": "key",
                 "m": "title", "n": "amount", "p": "person", "d": "date",
                 "t": "time", "v": "value"}

def family(name):
    """The field family a slot name belongs to (``text`` when unknown)."""
    low = str(name or "").strip().lower()
    if low in _FAMILY_OF:
        return _FAMILY_OF[low]
    for word in re.split(r"[^a-z0-9]+", low):
        if word in _FAMILY_OF:
            return _FAMILY_OF[word]
    return "text"

def infer_type(value):
    """A field family from the shape of a value (used when no name says it)."""
    text = str(value or "").strip()
    if re.fullmatch(r"[$€£]?\s*-?\d+(?:[.,]\d+)?(?:\s*(?:dollars?|bucks?|usd))?",
                    text, re.I):
        return "amount"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) or \
            re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", text):
        return "date"
    if re.fullmatch(r"\d{1,2}:\d{2}", text) or \
            re.fullmatch(r"(?:[01]?\d|2[0-3])\s*(?:am|pm)", text, re.I) or \
            text.lower() in ("midnight", "noon"):
        return "time"
    return "text"

@dataclass(frozen=True)
class Slot:
    """One typed entry: a value, a passage, a memory, or a check.

    ``authority`` says who asserted it and is what policy reads. ``source``
    is the id the entry came from, kept verbatim so an answer can cite it.
    ``owner`` is the user the entry belongs to (None for public state).
    """

    kind: str
    name: str
    value: str
    source: str
    authority: str
    owner: str | None = None
    ftype: str = "text"
    score: float = 0.0
    ts: float | None = None
    stale: bool = False
    flags: tuple = ()

    def __post_init__(self):
        if self.kind not in _KIND_INDEX:
            raise ValueError("unknown slot kind: %r" % (self.kind,))
        if self.authority not in _AUTH_RANK:
            raise ValueError("unknown authority: %r" % (self.authority,))
        if not self.source:
            raise ValueError("a slot needs a source id")

    @property
    def citable(self):
        """May this slot ground an answer? Guidance and stale entries may not."""
        return self.authority in CITABLE and not self.stale

    @property
    def guidance(self):
        return self.authority in GUIDANCE

    def sort_key(self):
        return (_KIND_INDEX[self.kind], self.name.lower(), self.value.lower(),
                self.source)

def value_slot(name, value, source, authority="user", **kw):
    if not kw.get("ftype"):
        fam = family(name)
        kw["ftype"] = fam if fam != "text" else infer_type(value)
    return Slot(kind="value", name=str(name), value=str(value),
                source=str(source), authority=authority, **kw)

def evidence_slot(text, source, authority="document", **kw):
    return Slot(kind="evidence", name=str(kw.pop("name", "passage")),
                value=str(text), source=str(source), authority=authority, **kw)

def memory_slot(name, value, source, authority="memory", **kw):
    if not kw.get("ftype"):
        fam = family(name)
        kw["ftype"] = fam if fam != "text" else infer_type(value)
    return Slot(kind="memory", name=str(name), value=str(value),
                source=str(source), authority=authority, **kw)

def check_slot(name, verdict, source, **kw):
    return Slot(kind="verification", name=str(name), value=str(verdict),
                source=str(source), authority="computed", **kw)

@dataclass
class Bundle:
    """The turn's typed slots, owner-filtered, with what was dropped and why."""

    query: str = ""
    user: str | None = None
    slots: list = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    ms: float = 0.0

    def __bool__(self):
        return bool(self.slots)

    def __len__(self):
        return len(self.slots)

    def _drop(self, why, n=1):
        self.dropped[why] = self.dropped.get(why, 0) + n

    def add(self, *slots):
        for slot in slots:
            if isinstance(slot, Slot):
                self.slots.append(slot)
            elif isinstance(slot, (list, tuple)):
                self.add(*slot)
        return self

    def of(self, kind):
        return [s for s in self.slots if s.kind == kind]

    def values(self):
        return self.of("value")

    def evidence(self):
        return self.of("evidence")

    def memories(self):
        return self.of("memory")

    def verifications(self):
        return self.of("verification")

    def citable_values(self):
        return [s for s in self.values() if s.citable]

    def citable_entries(self):
        """Values and passages an answer may be built from (never guidance)."""
        return [s for s in self.slots
                if s.kind in ("value", "evidence") and s.citable]

    def by_name(self, name, citable_only=True):
        low = str(name or "").strip().lower()
        pool = self.citable_values() if citable_only else self.values()
        return [s for s in pool if s.name.lower() == low]

    def conflicts(self):
        """Names with more than one citable value, newest timestamp kept apart.

        Two values for the same name are only a conflict when neither is
        newer than the other: a correction is a resolution, not a conflict.
        """
        groups = {}
        for slot in self.citable_values():
            groups.setdefault(slot.name.lower(), []).append(slot)
        out = {}
        for name, group in groups.items():
            distinct = {s.value.strip().lower() for s in group}
            if len(distinct) < 2:
                continue
            dated = [s for s in group if s.ts is not None]
            if len(dated) == len(group) and len({s.ts for s in dated}) == len(dated):
                continue
            out[name] = sorted(distinct)
        return out

    def summary(self):
        return {"slots": len(self.slots),
                "kinds": {k: len(self.of(k)) for k in KINDS},
                "dropped": dict(self.dropped),
                "notes": list(self.notes),
                "chars": len(encode(self)) if self.slots else 0,
                "ms": round(self.ms, 3)}

    def render(self, max_chars=None):
        return encode(self, max_chars=max_chars)

def merge(*bundles):
    """Union of bundles; the first bundle's query/user win when set."""
    out = Bundle()
    for bundle in bundles:
        if not isinstance(bundle, Bundle):
            continue
        if not out.query and bundle.query:
            out.query = bundle.query
        if out.user is None and bundle.user is not None:
            out.user = bundle.user
        out.slots.extend(bundle.slots)
        for key, n in bundle.dropped.items():
            out.dropped[key] = out.dropped.get(key, 0) + n
        out.notes.extend(bundle.notes)
        out.ms += bundle.ms
    # one entry per (kind, name, value, source): a value repeated by two
    # collectors is one claim, and the stronger authority wins.
    best = {}
    for slot in out.slots:
        key = (slot.kind, slot.name.lower(), slot.value.strip().lower(),
               slot.source)
        prior = best.get(key)
        if prior is None or _AUTH_RANK[slot.authority] > _AUTH_RANK[prior.authority]:
            best[key] = slot
    out.slots = sorted(best.values(), key=Slot.sort_key)
    return out

_TEXT_LIMIT = 160

def from_text(text, source="request", owner=None):
    """Typed values the user wrote: amounts, dates, times.

    Items and names are deliberately not tokenised into slots here. The
    decoder can copy those bytes itself, and guessing which word of a
    sentence is the item is exactly the wrong-value failure the grammar's
    generous value class avoids. What the decoder cannot reliably do is bind
    a number to the *right* typed slot among several - so those are the
    values this collector declares.
    """
    bundle = Bundle(query=str(text or ""), user=owner)
    body = str(text or "")
    seen = set()

    def add(name, value, ftype):
        key = (name, value.lower())
        if key in seen:
            return
        seen.add(key)
        bundle.add(value_slot(name, value, source, authority="user",
                              owner=owner, ftype=ftype))

    for match in re.finditer(r"[$€£]\s?\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\b",
                             body):
        raw = match.group(0)
        window = body[max(0, match.start() - 1):match.end() + 12].lower()
        if re.search(r"(dollars?|bucks?|usd|spent|paid|cost|price)", window):
            add("amount", raw.replace("$", "").replace("€", "")
                .replace("£", "").strip(), "amount")
    for match in re.finditer(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
                             body):
        add("date", match.group(0), "date")
    for match in re.finditer(
            r"\b\d{1,2}:\d{2}\b|\b(?:[01]?\d|2[0-3])\s?(?:am|pm)\b|\b(?:midnight|noon)\b",
            body, re.I):
        add("time", match.group(0), "time")
    return bundle

def _item_authority(kind):
    return {"record": "record", "document": "document", "organ": "organ",
            "imprint": "imprint", "memory": "memory"}.get(kind, "summary")


def _owner_visible(owner, user):
    """Whether an owned item may be encoded for ``user``.

    Ownerless items are public. An owned one is kept only for its owner; a
    caller that names no user gets none, because not knowing who the turn is
    for is not permission to show it to anyone.
    """
    if owner is None:
        return True
    return user is not None and str(owner) == str(user)


def from_envelope(envelope, user=None, owner_tag=True):
    """Typed slots from a ``reason_context.ContextEnvelope``.

    Owner isolation is repeated here even though ``select`` already filtered:
    the bundle is what the decoder sees, and a privacy filter that exists in
    one caller is one refactor away from not existing in the next. An owned
    item from another user is dropped and counted, never encoded.
    """
    bundle = Bundle(query=str(getattr(envelope, "query", "") or ""), user=user)
    items = getattr(envelope, "items", None) or []
    for item in items:
        owner = getattr(item, "owner", None)
        if owner_tag and not _owner_visible(owner, user):
            bundle._drop("private")
            continue
        text = str(getattr(item, "text", "") or "").strip()
        if not text:
            bundle._drop("empty")
            continue
        kind = str(getattr(item, "kind", "memory") or "memory")
        source = str(getattr(item, "source_id", "") or "context")
        key = getattr(item, "key", None)
        value = getattr(item, "value", None)
        score = float((getattr(item, "meta", {}) or {}).get("score", 0.0) or 0.0)
        ts = getattr(item, "ts", None)
        stale = bool(getattr(item, "stale", False))
        authority = _item_authority(kind)
        if kind == "document":
            bundle.add(evidence_slot(text[:_TEXT_LIMIT], source,
                                     authority=authority, owner=owner,
                                     score=score, ts=ts, stale=stale,
                                     flags=("passage",)))
        elif kind in ("imprint", "memory"):
            bundle.add(memory_slot(key or kind, value if value is not None
                                   else text[:_TEXT_LIMIT], source,
                                   authority=authority, owner=owner,
                                   score=score, ts=ts, stale=stale,
                                   ftype=infer_type(value or text)))
        elif kind == "organ":
            bundle.add(value_slot(key or "fact",
                                  value if value is not None else text,
                                  source, authority="organ", owner=owner,
                                  score=score, ts=ts, stale=stale,
                                  ftype=infer_type(value or text)))
        else:   # record
            name = key or "record"
            val = value if value is not None else text
            bundle.add(value_slot(name, val, source, authority="record",
                                  owner=owner, score=score, ts=ts,
                                  stale=stale, ftype=infer_type(val)))
        if stale:
            bundle.add(check_slot("stale:%s" % source, "stale", source,
                                  owner=owner))
    superseded = getattr(envelope, "superseded", None) or {}
    for old, new in superseded.items():
        bundle.add(check_slot("superseded", "%s>%s" % (old, new), str(old)))
    return bundle

_KIND_TAG = {"value": "v", "evidence": "e", "memory": "m", "verification": "x"}

_VALUE_CHARS = 28

_SAFE = re.compile(r"[;=@|\r\n\t]")

def _clean(text, limit=_VALUE_CHARS):
    body = _SAFE.sub("_", str(text or "").strip())
    body = " ".join(body.split())
    return body if len(body) <= limit else body[:max(1, limit - 1)] + "~"

def _short_source(source):
    parts = [p for p in str(source or "").split(":") if p]
    if not parts:
        return "-"
    tail = ":".join(parts[-2:])
    return tail if len(tail) <= 14 else tail[-13:]

def _importance(slot):
    """Render order weight: what the decoder most needs ends up last."""
    rank = _AUTH_RANK.get(slot.authority, 0)
    kind = {"value": 3, "verification": 2, "evidence": 1, "memory": 0}[slot.kind]
    fresh = 0 if slot.stale else 1
    return (slot.kind == "value", kind, rank, fresh, slot.score)

def _render_slot(slot):
    tag = _KIND_TAG[slot.kind]
    body = "%s:%s=%s" % (tag, _clean(slot.name, 18), _clean(slot.value))
    if slot.kind in ("evidence", "memory") or slot.authority != "user":
        body += "@" + _short_source(slot.source)
    return body

def encode(bundle, max_chars=None, max_slots=None):
    """The bundle as one compact typed line, most important last.

    The tail is what a small-window decoder can attend to, so the encoder
    fills the budget from the most important slot down and then reverses the
    pieces for rendering. Slots that do not fit are counted in the bundle's
    ``dropped`` map by the caller's budget accounting, not silently cut: a
    slot is either whole or absent.
    """
    if not isinstance(bundle, Bundle) or not bundle.slots:
        return ""
    if max_chars is None:
        # A malformed budget is the default, not an empty facts line: the
        # caller reads this inside a try that would otherwise swallow the
        # error and silently drop every slot.
        try:
            cap = int(os.environ.get(PROMPT_ENV) or 240)
        except (TypeError, ValueError):
            cap = 240
    else:
        try:
            cap = int(max_chars)
        except (TypeError, ValueError):
            cap = 240
    cap = max(1, cap)
    slot_cap = max_slots if max_slots is not None else 8
    ranked = sorted(bundle.slots, key=lambda s: (_importance(s), s.sort_key()),
                    reverse=True)
    accepted, used = [], len("fused:")
    for slot in ranked:
        if len(accepted) >= slot_cap:
            break
        piece = _render_slot(slot)
        if used + len(piece) + 1 > cap:
            continue
        accepted.append(piece)
        used += len(piece) + 1
    if not accepted:
        return ""
    return "fused:" + ";".join(reversed(accepted))
