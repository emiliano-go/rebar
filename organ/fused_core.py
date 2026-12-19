"""Fused core: one typed bundle for values, evidence, memory and verification.

The organ and the decoder already cross in ``organ/fusion.py`` - a span
selector, a routed template shortlist, a joint word budget. This module is
the next crossing: instead of handing the decoder a paragraph of context and
hoping it copies, the turn's organ-derived values, retrieval evidence,
structured memory entries and computed verification results become *typed
slots* that are encoded into the decoder's own input, into its grammar, and
into the selection and verification of what it proposes. All of that happens
inside one generation turn; nothing here is a tool result injected between
turns.

Why typed slots rather than more prose: the served decoder's attention
window is 128 bytes. A prose context line is hundreds of bytes, so most of
it is outside the window and cannot be attended to at all; a typed encoding
of the same facts is tens of bytes and fits in the tail nearest the query.
The bundle is therefore ordered least-important first, so the slots that
matter end up closest to the generation point.

The four inputs, all owner-tagged and each keeping its provenance:

    value         a typed value the organ derived: a number, date or time in
                  the user's words, a field of a routed record, an organ
                  fact. Authority is ``user``, ``record``, ``document`` or
                  ``organ``.
    evidence      a retrieval passage. It can support an answer, and it is
                  never a competing assertion.
    memory        a structured memory entry (imprint, session summary, prior
                  turn). Guidance only: it may rank and explain, it can
                  never ground an answer or a command value.
    verification  a computed check: copy-gate claims, numeric survival,
                  duplicate budget, staleness, supersession, conflict. A
                  failed check is a constraint the decoder sees, not a note
                  written after it finished.

Modes (``REBAR_FUSED_CORE``, comma list; unset or empty is the shipped
deterministic path, so every mode is opt-in until it wins on held-out data):

    slots     encode the bundle into the decoder prompt (``facts`` tail)
    grammar   specialise the contract's template shortlist with typed slot
              values: a hard constraint (the value union replaces the open
              slot) plus a soft cap on how many variants stay in the union
    select    after the decode, re-pick each slot value from the typed
              candidates with the adapter scorer
    verify    after the decode, check the proposal against the bundle and the
              contract; a failed fused proposal falls back to the unfused
              decode
    all       every mode above

The learned adapter is an interface, not a hidden heuristic: ``Adapter`` is
the protocol, ``LinearAdapter`` the shipped implementation, features are named
and exported (``FEATURES``), weights come from ``REBAR_FUSED_ADAPTER`` (JSON)
and ``training/train_fused_adapter.py`` fits them. The deterministic default
weights are the hand-set prior used when no adapter file is configured.

Nothing here raises into the caller's path: a malformed bundle, adapter or
template list returns the unfused input. The policy rules the rest of the
system relies on are kept: another owner's slots are dropped before encoding,
guidance-only entries can never ground a value, and the command surface still
admits only values the user wrote (the copy gate is the validator; this module
only proposes beside it).

Measured 18/12/2026 (tool_system/fused_core_eval.py; AMD Ryzen host, the
shipped intent arm through the Rust stepper, no torch in the process).

Command suite, 36 held-out registry items with a memory envelope (fresh
records, a stale rival, agreeing passages, a foreign owner's record):

    arm      slot EM   accuracy   invented values   median ms
    tool       .500      .361          22              106
    prefix     .439      .250          27              218
    soft       .788      .639          12               94
    hard      1.000     1.000           0               78
    joint     1.000     1.000           0               83

`prefix` - the evidence moved into the prompt - is not better than the tool
round trip and costs the most time: at a 128-byte attention window the prose
line mostly falls outside the window. `hard` is the value-identity result:
when the grammar's value slots only admit bundle values, the decoder cannot
substitute a memorized one, so it loses no accuracy and invents nothing.
`joint` adds selection and verification on top; on this suite the grammar
already leaves nothing for them to fix, which is why they tie (their work is
on the memory surface and in the failure path). The bundle in this suite is
correct by construction, so the numbers isolate the encoding, not bundle
quality. One run; host load moves the latency medians by tens of percent
between runs, the accuracy columns do not move.

Memory surface, 9 general cases (records, a correction, a stale row, an
undated conflict, a foreign owner, a supporting passage, a number, a
currency, a no-memory refusal): both arms answer 9/9, the typed bundle at
0.05 ms median versus 0.04 ms for the prose path.

LME held-out (LongMemEval-format rows, 50 questions, sessions as document
evidence; the official judge is an LLM and is not available, so this is a
gold-containment proxy, not the official metric): both arms 11/50. The fused
answer moves knowledge-update 3/8 -> 4/8 and single-session-user 4/7 ->
3/7. Multi-session is 0/13 for both: one-shot retrieval cannot bridge a
chain, and the typed bundle does not add a second hop by itself. Fused median
0.17 ms versus 0.39 ms.

Learned adapter (48 train items from seed 111, read on the 36 held-out items,
88 labeled candidate rows): the prior and the fitted adapter both pick 66/66
slots, so there is no headroom to show a learned win; the fitted weights are
dominated by agreement (0.77), fresh/in-source/query-hit (0.62) and authority
(0.54). The interface is exercised (fit, serialize, reload), the mechanism
result is null.

Regression (existing suites run with fusion off and on): 5 suites, 5 with the
same verdict in both modes. `test_reason_context.py` fails R21 identically in
both modes because its session store is shared under TMPDIR - an environment
effect, not a fusion change - so 4/5 pass and none of the 5 changes verdict.
Peak RSS is 59 MB for the decoder-backed command arm (the Rust stepper, no
torch) and 64 MB for the process that runs the regression children.
"""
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


# ---------------------------------------------------------------------------
# typed slots
# ---------------------------------------------------------------------------
KINDS = ("value", "evidence", "memory", "verification")
_KIND_INDEX = {k: i for i, k in enumerate(KINDS)}

# Who asserted a slot, strongest first. ``user`` is the request itself;
# ``record`` is Layer 1; ``document`` is a retrieved passage; ``organ`` is a
# public organ fact; ``computed`` is a value derived by a check. The last
# three are guidance: they may rank, never ground.
AUTHORITIES = ("user", "record", "document", "organ", "computed",
               "imprint", "memory", "summary")
CITABLE = frozenset(("user", "record", "document", "organ", "computed"))
GUIDANCE = frozenset(("imprint", "memory", "summary"))
_AUTH_RANK = {a: len(AUTHORITIES) - i for i, a in enumerate(AUTHORITIES)}

# Field families: a template slot and a bundle slot match when their families
# agree. Text is deliberately one family (item/title/key/value/query are the
# same bytes question) while person, amount, date and time stay apart: forcing
# a date into an item slot is the failure this separation exists to stop.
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

# Battery slot letters, read as the field they stand for. This is a
# declaration about the template's own words, the same way organ.pointer
# reads a slot's role off its prefix; it never looks at an answer.
_TEMPLATE_SLOT = {
    "a": "text", "b": "text", "bk": "text", "c": "text", "m": "text",
    "v": "text", "q": "text", "n": "amount", "p": "person", "d": "date",
    "t": "time",
}

# What a template slot letter stands for as a field name, when it has one.
# A record's `value` field fills `{v}` and its `key` fills `{c}`; without this
# the two are the same text family and either can fill either.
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


# ---------------------------------------------------------------------------
# the bundle
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# collectors
# ---------------------------------------------------------------------------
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
        if owner_tag and user is not None and owner is not None \
                and str(owner) != str(user):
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


def from_organ(result, owner=None, source="turn"):
    """Typed values a routed organ result carries (record fields, evidence)."""
    bundle = Bundle(user=owner)
    if not isinstance(result, dict):
        return bundle
    records = []
    if isinstance(result.get("record"), dict):
        records.append(result["record"])
    for row in result.get("records") or []:
        if isinstance(row, dict):
            records.append(row)
    for index, record in enumerate(records):
        for key, value in record.items():
            if key in ("id", "source", "verified") or value is None:
                continue
            if isinstance(value, (str, int, float, bool)) and str(value).strip():
                bundle.add(value_slot(key, value, "%s:%d" % (source, index),
                                      authority="record", owner=owner,
                                      ftype=infer_type(value)))
    for row in result.get("evidence") or []:
        if not isinstance(row, dict):
            continue
        text = str(row.get("text") or row.get("value") or "").strip()
        if text:
            bundle.add(evidence_slot(
                text, str(row.get("id") or row.get("source") or "evidence"),
                authority="document",
                flags=(str(row.get("verified") or "selected"),)))
    for row in result.get("sources") or []:
        if isinstance(row, str) and row.strip():
            bundle.add(check_slot("source", "seen", row.strip(), owner=owner))
    return bundle


def from_contract(source, proposal, template, owner=None):
    """Computed verification results for one proposal, as typed slots."""
    bundle = Bundle(user=owner)
    try:
        from . import contract
        report = contract.slot_report(str(source or ""), str(proposal or ""),
                                      str(template or ""))
    except Exception as why:          # a check that cannot run is not a pass
        bundle.add(check_slot("contract", "error:%s" % why, "contract"))
        return bundle
    for row in report.get("slots") or []:
        verdict = "ok" if row.get("ok") else (row.get("reason") or "bad")
        bundle.add(check_slot(str(row.get("slot") or "slot"), verdict,
                              "contract", flags=(str(row.get("value") or ""),)))
    if report.get("reason"):
        bundle.add(check_slot("contract", str(report["reason"]), "contract"))
    return bundle


def bundle_for(ctl, text, result=None, envelope=None):
    """The turn's fused bundle: text values + organ values + context + checks.

    Deterministic in its inputs and ordered by ``merge``; never raises. A
    caller with no context still gets the typed values of the request, which
    is what makes the grammar and selection modes useful on their own.
    """
    import time as _time
    started = _time.perf_counter()
    user = getattr(ctl, "user", None)
    if user is None and isinstance(ctl, dict):
        user = ctl.get("user")
    try:
        bundle = merge(from_text(text, owner=user),
                       from_organ(result or {}, owner=user),
                       from_envelope(envelope, user=user))
    except Exception as why:
        out = Bundle(query=str(text or ""), user=user)
        out.notes.append("bundle error: %s" % why)
        return out
    if user is not None:
        kept = [s for s in bundle.slots
                if s.owner is None or str(s.owner) == str(user)]
        if len(kept) != len(bundle.slots):
            bundle._drop("private", len(bundle.slots) - len(kept))
            bundle.slots = kept
    for name, values in bundle.conflicts().items():
        bundle.add(check_slot("conflict:%s" % name, "|".join(values),
                              "bundle"))
    bundle.query = str(text or "")
    bundle.ms = (_time.perf_counter() - started) * 1000.0
    return bundle


# ---------------------------------------------------------------------------
# prompt encoding
# ---------------------------------------------------------------------------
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
    cap = int(os.environ.get(PROMPT_ENV) or 240) if max_chars is None \
        else max(1, int(max_chars))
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


def facts_line(bundle):
    """The prompt suffix for the decoder's facts block (empty when off/empty)."""
    if not on("slots"):
        return ""
    return encode(bundle)


# ---------------------------------------------------------------------------
# learned adapter interface
# ---------------------------------------------------------------------------
FEATURES = ("exact_cur", "close_cur", "authority", "fresh", "query_hit",
            "in_source", "verified", "agreement", "length_ratio", "score",
            "model_conf")

#: The deterministic prior used when no adapter file is configured. Hand-set,
#: not learned: it says agreement and source presence matter most, then
#: authority and freshness. A trained adapter replaces it wholesale.
DEFAULT_WEIGHTS = {
    "exact_cur": 1.5, "close_cur": 1.0, "authority": 0.9, "fresh": 0.8,
    "query_hit": 0.7, "in_source": 1.2, "verified": 0.6, "agreement": 1.1,
    "length_ratio": 0.2, "score": 0.3,
    # The intent arm's confidence is saturated and flat across candidate
    # values (forced candidates scored .990/.990/.992 in the fusion probe),
    # so it cannot separate them. The feature stays in the interface for an
    # adapter that has a confidence worth reading, at weight zero by default.
    "model_conf": 0.0,
}


class Adapter:
    """Protocol: a named feature vector in, one comparable score out."""

    name = "adapter"

    def score(self, features):
        raise NotImplementedError

    def explain(self, features):
        return {"adapter": self.name, "score": self.score(features),
                "features": dict(features)}


@dataclass(frozen=True)
class LinearAdapter(Adapter):
    """A weighted sum of named features - the shipped learned interface."""

    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    bias: float = 0.0
    name: str = "linear"

    def score(self, features):
        total = self.bias
        for key, weight in self.weights.items():
            try:
                total += float(weight) * float(features.get(key, 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
        return total

    def to_dict(self):
        return {"name": self.name, "bias": self.bias,
                "weights": dict(self.weights)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("adapter must be an object")
        weights = {str(k): float(v)
                   for k, v in (data.get("weights") or {}).items()
                   if isinstance(v, (int, float))}
        return cls(weights=weights or dict(DEFAULT_WEIGHTS),
                   bias=float(data.get("bias") or 0.0),
                   name=str(data.get("name") or "linear"))

    @classmethod
    def from_json(cls, path):
        with open(path) as handle:
            return cls.from_dict(json.load(handle))


_ADAPTER_CACHE = {}


def adapter():
    """The configured adapter, or the deterministic prior.

    A path from ``REBAR_FUSED_ADAPTER`` is cached by (mtime, size), so a
    retrained file is picked up without a restart and a missing or malformed
    one falls back to the prior instead of failing the turn.
    """
    path = (os.environ.get(ADAPTER_ENV) or "").strip()
    if not path:
        return LinearAdapter()
    try:
        stat = os.stat(path)
    except OSError:
        return LinearAdapter()
    key = (path, stat.st_mtime_ns, stat.st_size)
    hit = _ADAPTER_CACHE.get(key)
    if hit is None:
        try:
            hit = LinearAdapter.from_json(path)
        except (OSError, ValueError, TypeError):
            hit = LinearAdapter()
        if len(_ADAPTER_CACHE) > 4:
            _ADAPTER_CACHE.clear()
        _ADAPTER_CACHE[key] = hit
    return hit


def fit_adapter(rows, epochs=400, lr=0.15, l2=0.01):
    """Fit a LinearAdapter from labeled feature rows, deterministically.

    ``rows`` is an iterable of ``(features, label)`` with label 1 for the
    candidate that should win. Full-batch logistic regression with L2 and
    class balancing: no shuffling, no randomness, the same rows give the same
    weights. This is the training side of the adapter interface; a caller
    that has labels (a dev split) can replace the hand-set prior without
    touching selection.
    """
    data = [(dict(f), float(y)) for f, y in rows]
    if not data:
        return LinearAdapter()
    names = FEATURES
    weights = {name: 0.0 for name in names}
    bias = 0.0
    positives = sum(1 for _f, y in data if y > 0.5)
    negatives = len(data) - positives
    w_pos = len(data) / (2.0 * positives) if positives else 0.0
    w_neg = len(data) / (2.0 * negatives) if negatives else 0.0
    for _ in range(int(epochs)):
        grad = {name: 0.0 for name in names}
        grad_bias = 0.0
        for f, y in data:
            z = bias + sum(weights[n] * float(f.get(n, 0.0) or 0.0)
                           for n in names)
            p = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
            cost = (p - y) * (w_pos if y > 0.5 else w_neg)
            grad_bias += cost
            for n in names:
                grad[n] += cost * float(f.get(n, 0.0) or 0.0)
        scale = 1.0 / len(data)
        bias -= lr * grad_bias * scale
        for n in names:
            weights[n] -= lr * (grad[n] * scale + l2 * weights[n])
    return LinearAdapter(weights=weights, bias=bias, name="learned")


def features(value, current="", slot=None, bundle=None, context="",
             model_conf=None):
    """Named features for one candidate value.

    Every feature is a plain number so a linear adapter (or any other) can
    consume the same vector; none of them looks at a gold label.
    """
    value = str(value or "")
    current = str(current or "")
    slot = slot if isinstance(slot, Slot) else None
    bundle = bundle if isinstance(bundle, Bundle) else Bundle()
    low_value, low_cur = value.lower(), current.lower()
    query_tokens = set(re.findall(r"[a-z0-9]+", bundle.query.lower()))
    value_tokens = set(re.findall(r"[a-z0-9]+", low_value))
    same = [s for s in bundle.citable_values()
            if s.value.strip().lower() == low_value]
    ctx = str(context or "")
    out = {
        "exact_cur": 1.0 if current and low_value == low_cur else 0.0,
        "close_cur": 1.0 if current and _close(low_value, low_cur) else 0.0,
        "authority": ((_AUTH_RANK.get(slot.authority, 0) / len(AUTHORITIES))
                      if slot else 0.0),
        "fresh": 1.0 if (slot is None or not slot.stale) else 0.0,
        "query_hit": (len(query_tokens & value_tokens) / len(value_tokens)
                      if value_tokens else 0.0),
        "in_source": (1.0 if ctx and low_value in ctx.lower() else 0.0),
        "verified": 1.0 if (slot is not None
                            and "verified" in (slot.flags or ())) else 0.0,
        "agreement": float(len({s.source for s in same})),
        "length_ratio": (min(len(low_value), len(low_cur))
                         / max(len(low_value), len(low_cur))
                         if low_value and low_cur else 0.0),
        "score": float(slot.score) if slot else 0.0,
        "model_conf": float(model_conf) if model_conf is not None else 0.0,
    }
    return out


def _close(a, b):
    try:
        from . import grounding
        return bool(grounding.close_within(a, b))
    except Exception:
        return a == b


_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%y", "%d/%m/%Y", "%m/%d/%y",
                 "%Y/%m/%d")


def canonical(ftype, value):
    """The comparable form of a typed value (lowercase text when unknown).

    One definition used by matching, answer grouping and verification: the
    decoder writes ``15:00`` where the source said ``3pm`` and ``2027-02-11``
    where it said ``11/02/27``; those are the same value and must not be
    counted as a mismatch or a fabrication.
    """
    import time as _time
    text = str(value or "").strip().lower()
    family_ = ftype if ftype in ("amount", "date", "time") else "text"
    if family_ == "amount":
        num = re.sub(r"[^0-9.]", "", text)
        try:
            return "%.4f" % float(num)
        except ValueError:
            return text
    if family_ == "date":
        for fmt in _DATE_FORMATS:
            try:
                return _time.strftime("%Y-%m-%d", _time.strptime(text, fmt))
            except ValueError:
                continue
        return text
    if family_ == "time":
        if text == "midnight":
            return "00:00"
        if text == "noon":
            return "12:00"
        match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text)
        if match:
            hour, minute = int(match.group(1)), int(match.group(2) or 0)
            if match.group(3) == "pm" and hour != 12:
                hour += 12
            if match.group(3) == "am" and hour == 12:
                hour = 0
            return "%02d:%02d" % (hour, minute)
        return text
    return re.sub(r"\s+", " ", text.strip(" .'\""))


# ---------------------------------------------------------------------------
# slot matching and grammar specialisation
# ---------------------------------------------------------------------------
def _template_slots(template):
    from .grammar import _segments
    return _segments(template)


def _slot_family(name, segs, index):
    """The family a template slot declares, from its own name and neighbours."""
    low = str(name or "").lower()
    if low in _TEMPLATE_SLOT:
        return _TEMPLATE_SLOT[low]
    fam = family(low)
    if fam != "text":
        return fam
    prefix = ""
    for i in range(index - 1, -1, -1):
        if segs[i][0] == "lit":
            prefix = segs[i][1]
            break
    low_prefix = prefix.lower()
    # Only the prefix declares what a value denotes ("a meeting with X").
    # A suffix is a weaker signal and one it is easy to be wrong about: "at"
    # introduces a time in one template and a place in the next, and reading
    # `{title}` in "i took my {title} at {time}" as a time made the grammar
    # substitute a clock value for a medicine name.
    if re.search(r"(with|to|for)\s*$", low_prefix) and "meeting" in low_prefix:
        return "person"
    return "text"


def candidates_for(template, bundle, index, segs=None, command=False,
                   limit=None):
    """Typed slots that may fill one template slot, best match first.

    Matching is conservative on purpose: an exact name or a family agree-
    ment, never a guess from position alone. ``command`` keeps only slots the
    copy gate can accept in a command (the user's own words, or a computed
    value that came with an ``ok`` check); the answer surface passes False and
    may use Layer 1/2 evidence.
    """
    if not isinstance(bundle, Bundle):
        return []
    segs = segs if segs is not None else _template_slots(template)
    slot_name = segs[index][1]
    fam = _slot_family(slot_name, segs, index)
    expected = _LETTER_FIELD.get(str(slot_name).lower())
    pool = bundle.values()
    out = []
    for slot in pool:
        if slot.stale:
            continue
        if command and slot.authority != "user":
            continue
        sfam = slot.ftype if slot.ftype in _FAMILY_OF.values() else \
            family(slot.name)
        strength = 0.0
        if slot.name.lower() == str(slot_name).lower():
            strength = 4.0
        elif expected and slot.name.lower() == expected:
            strength = 4.0
        elif expected and family(slot.name) == family(expected):
            strength = 3.0
        elif sfam == fam:
            strength = 2.0
        elif fam == "text" and sfam == "text":
            strength = 1.5
        if strength <= 0:
            continue
        out.append((strength, slot.score, slot))
    if not out:
        return []
    out.sort(key=lambda row: (-row[0], -row[1], row[2].sort_key()))
    # Only the strongest tier: when the template slot is named `v`, the
    # record's `value` field is the candidate and its `key` field is not,
    # even though both are text. Keeping the second tier is how "my gym is
    # thinkpad" became "my gym is gym".
    top = out[0][0]
    out = [row for row in out if row[0] == top]
    picked, seen = [], set()
    for _strength, _score, slot in out:
        key = canonical(slot.ftype, slot.value)
        if not key or key in seen:
            continue
        seen.add(key)
        picked.append(slot)
        if limit is not None and len(picked) >= limit:
            break
    return picked


def _safe_literal(value):
    text = str(value or "")
    return bool(text) and "{" not in text and "}" not in text \
        and "\n" not in text and "\r" not in text


def specialize(templates, bundle, cap=32, per_slot=4, keep=None):
    """Contract shortlist -> value-specialised template union.

    For each template, a *prefix* of its slots with typed candidates is
    replaced by the union of those candidate literals, so the grammar admits
    only values the bundle already carries instead of any byte string. That
    is the hard constraint. ``keep`` is the soft one: when more than ``keep``
    variants survive, the highest-support ones stay and the rest of the union
    is dropped.

    Why a prefix and not every slot with a candidate: the value class is
    generous by design, so an open slot can swallow the literal that follows
    it. Specialising the time in ``log my {m} dose at {t}`` while ``m`` stays
    open produced ``log my ibuprofen dose at 14:30 and add beowulf ...`` -
    ``{m}`` ate " dose at 19:45" and the model kept going. A slot is therefore
    only closed when every slot before it is closed too; the first slot with
    no candidate stops specialisation for the rest of that template.

    A slot with no typed candidate stays open (``{name}``): this narrows what
    it can prove, never invents a value. When no template can be specialised
    the input list is returned unchanged, so the deterministic grammar is the
    fallback rather than an empty one.
    """
    if not isinstance(bundle, Bundle) or not bundle.values():
        return list(templates or [])
    templates = list(templates or [])
    if not templates:
        return templates
    variants, seen, support = [], set(), {}

    def push(template, score=0.0):
        if template not in seen:
            seen.add(template)
            variants.append(template)
            support[template] = score

    for template in templates:
        try:
            segs = _template_slots(template)
        except Exception:
            push(template)
            continue
        slot_specs = []
        closed = True
        for index, (kind, name) in enumerate(segs):
            if kind != "slot":
                continue
            if not closed:
                break
            cands = [s for s in candidates_for(template, bundle, index, segs,
                                              command=False, limit=per_slot)
                     if _safe_literal(s.value)]
            if not cands:
                closed = False
                break
            slot_specs.append((index, [c.value for c in cands]))
        if not slot_specs:
            push(template)
            continue
        combos = list(itertools.islice(
            itertools.product(*[values for _i, values in slot_specs]), cap))
        base = _template_support(template, bundle)
        for combo in combos:
            chosen = {slot_specs[j][0]: combo[j] for j in range(len(combo))}
            parts = []
            for index, (kind, text) in enumerate(segs):
                parts.append(text if kind == "lit" else
                             (chosen.get(index) or "{%s}" % text))
            push("".join(parts), base)
    if not variants:
        return templates
    if keep is not None and len(variants) > int(keep):
        ranked = sorted(variants, key=lambda t: (-support.get(t, 0.0),
                                                len(t), t))
        variants = ranked[:int(keep)]
    return variants or templates


def _template_support(template, bundle):
    """How much typed evidence one template binds (used for the soft cap)."""
    try:
        segs = _template_slots(template)
    except Exception:
        return 0.0
    total = 0.0
    for index, (kind, _name) in enumerate(segs):
        if kind != "slot":
            continue
        cands = candidates_for(template, bundle, index, segs, command=False,
                               limit=1)
        if cands:
            total += 1.0 + cands[0].score
    return total


# ---------------------------------------------------------------------------
# value-conditioned selection
# ---------------------------------------------------------------------------
def _rebuild(segs, values):
    parts, at = [], 0
    for kind, text in segs:
        if kind == "lit":
            parts.append(text)
        else:
            parts.append(values[at] if at < len(values) else "")
            at += 1
    return "".join(parts)


def _margin():
    try:
        return float(os.environ.get(MARGIN_ENV) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def select(bundle, proposal, templates, scorer=None, context=""):
    """Re-pick each slot value from the typed candidates; return decisions.

    A replacement happens only when the candidate outscores the value the
    model wrote by the configured margin *and* the candidate is admissible
    for a command (the user's own words). A typo repair is the one exception:
    a candidate within the copy gate's edit tolerance of the model's value is
    still the model's intent, and the gate re-checks it downstream.

    ``scorer`` is the adapter (anything with ``score(features)``). It never
    sees the proposal's template words, only the candidate and its slot.
    """
    adapter_obj = scorer if scorer is not None else adapter()
    if not isinstance(bundle, Bundle) or not proposal or not templates:
        return proposal, []
    try:
        from .hybrid import align
        pair = align(proposal, list(templates))
    except Exception:
        pair = None
    if pair is None:
        return proposal, []
    segs, values = pair
    values = list(values)
    decisions = []
    slot_at = 0
    margin = _margin()
    for index, (kind, name) in enumerate(segs):
        if kind != "slot":
            continue
        if slot_at >= len(values):
            break
        current = values[slot_at]
        slot_at += 1
        cands = candidates_for("", bundle, index, segs, command=True,
                               limit=8)
        if not cands:
            continue
        best, best_score = None, None
        for cand in cands:
            f = features(cand.value, current, cand, bundle, context=context)
            score = adapter_obj.score(f)
            if best_score is None or score > best_score:
                best, best_score = cand, score
        if best is None:
            continue
        cur_slot = Slot(kind="value", name=best.name, value=current,
                        source="proposal", authority="user")
        cur_score = adapter_obj.score(
            features(current, current, cur_slot, bundle, context=context))
        if canonical(best.ftype, best.value) == \
                canonical(best.ftype, current):
            continue
        if best_score <= cur_score + margin:
            continue
        if not (_close(best.value, current)
                or best.value.strip().lower() in str(context).lower()
                or best.authority == "user"):
            continue
        decisions.append({
            "slot": name, "was": current, "now": best.value,
            "source": best.source, "authority": best.authority,
            "features": features(best.value, current, best, bundle,
                                 context=context),
            "score": round(best_score, 4), "was_score": round(cur_score, 4)})
        values[slot_at - 1] = best.value
    if not decisions:
        return proposal, []
    return _rebuild(segs, values), decisions


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------
def verify(bundle, proposal, allowed, source="", allow_evidence=False):
    """Check a proposal against the contract and against the bundle.

    The contract stays the authority on the text: a value it cannot ground in
    what the user wrote is refused unless the caller explicitly allows
    evidence-backed values (the answer surface), in which case a slot must be
    backed by a *citable* bundle slot - guidance-only memory never counts.

    Returns a JSON-able verdict with one row per slot, so the trace can say
    which value was refused and by which check.
    """
    out = {"ok": False, "reason": None, "template": None, "source": None,
           "slots": [], "checks": []}
    try:
        from . import contract
        query = source or (bundle.query if isinstance(bundle, Bundle) else "")
        base = contract.verify_proposal(str(query), str(proposal or ""),
                                        list(allowed or []))
    except Exception as why:
        out["reason"] = "contract error: %s" % why
        return out
    out.update({"ok": bool(base.get("ok")), "reason": base.get("reason"),
                "template": base.get("template"), "source": "text"})
    if not bundle or not isinstance(bundle, Bundle):
        return out
    try:
        from .hybrid import align
        pair = align(str(proposal or ""), list(allowed or []))
    except Exception:
        pair = None
    if pair is not None:
        segs, values = pair
        slot_at = 0
        for kind, name in segs:
            if kind != "slot":
                continue
            value = values[slot_at] if slot_at < len(values) else ""
            slot_at += 1
            backing = [s for s in bundle.slots
                       if s.citable and canonical(s.ftype, s.value)
                       == canonical(s.ftype, value)]
            in_text = bool(value) and \
                str(value).lower() in str(source or bundle.query).lower()
            ok = bool(in_text or (allow_evidence and backing))
            row = {"slot": name, "value": value, "ok": ok,
                   "grounded_by": ("text" if in_text else
                                   ("fused" if backing else "none")),
                   "authority": backing[0].authority if backing else None,
                   "source": backing[0].source if backing else None}
            out["slots"].append(row)
            if not ok:
                out["ok"] = False
                out["reason"] = out["reason"] or \
                    "ungrounded slot %s" % name
        if allow_evidence and out["slots"] and \
                all(row["ok"] for row in out["slots"]):
            # The contract grounds against the text alone. On the answer
            # surface a value the bundle can cite is grounded too, so the
            # text verdict may be overridden - but only by rows that each
            # found a citable backing.
            out["source"] = "fused"
            out["ok"] = True
            out["reason"] = None
    out["checks"] = [s.value for s in bundle.verifications()]
    if any(v.startswith(("conflict:", "stale:")) for v in out["checks"]):
        out["notes"] = [v for v in out["checks"]
                        if v.startswith(("conflict:", "stale:"))]
    return out


# ---------------------------------------------------------------------------
# answer selection over the bundle (memory surface)
# ---------------------------------------------------------------------------
def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def answer_candidates(query, bundle):
    """Distinct candidate values, with the slots that assert each one."""
    groups = {}
    for slot in bundle.citable_entries() if isinstance(bundle, Bundle) else []:
        key = _norm(slot.value)
        if not key:
            continue
        groups.setdefault(key, []).append(slot)
    scored = []
    for key, slots in groups.items():
        best = max(slots, key=lambda s: (
            _AUTH_RANK[s.authority], 0 if s.stale else 1, s.score))
        f = features(best.value, "", best, bundle, context=query)
        f["agreement"] = float(len({s.source for s in slots}))
        scored.append((adapter().score(f), best, slots))
    scored.sort(key=lambda row: (-row[0], row[1].sort_key()))
    return scored


def answer(query, bundle, scorer=None):
    """The value the typed bundle answers with, or an honest refusal.

    Same contract as ``reason_context.answer``: conflicting undated sources
    are refused, a dated conflict resolves to the newest with a correction,
    and a question with no relevant candidate refuses. The difference is
    that the candidates come from typed slots and are ranked by the adapter,
    so a learned re-ranker changes the choice without changing the gates.
    """
    if not isinstance(bundle, Bundle) or not bundle.slots:
        return {"answer": None, "reason": "no_relevant_memory", "sources": []}
    adapter_obj = scorer if scorer is not None else adapter()
    entries = bundle.citable_entries()
    # A record asserts; a passage is evidence for an assertion. When the
    # bundle has any assertion, passages support it instead of competing with
    # it - otherwise one document that agrees with a record would read as a
    # disagreement and the question would be refused.
    asserted = [s for s in entries if s.kind == "value"]
    if asserted:
        entries = asserted
    groups = {}
    for slot in entries:
        key = canonical(slot.ftype, slot.value)
        if key:
            groups.setdefault(key, []).append(slot)
    if not groups:
        return {"answer": None, "reason": "no_relevant_memory", "sources": []}
    ranked = []
    for key, slots in groups.items():
        best = max(slots, key=lambda s: (
            _AUTH_RANK[s.authority], 0 if s.stale else 1, s.score))
        f = features(best.value, "", best, bundle, context=query)
        f["agreement"] = float(len({s.source for s in slots}))
        ranked.append((adapter_obj.score(f), best, slots))
    ranked.sort(key=lambda row: (-row[0], row[1].sort_key()))
    top = ranked[0]
    rivals = [row for row in ranked[1:]
              if canonical(row[1].ftype, row[1].value)
              != canonical(top[1].ftype, top[1].value)]
    # A passage is evidence, not an assertion: two documents that disagree
    # about the world are not two claims about one key, they are two
    # readings of one question. Pick the best-scoring one instead of
    # refusing the question. A record beside a passage is different: the
    # record asserts, so it takes part in the conflict rule below.
    if rivals and top[1].kind == "evidence" \
            and all(row[1].kind == "evidence" for row in rivals):
        return {"answer": top[1].value, "source_id": top[1].source,
                "sources": [row[1].source for row in [top] + rivals],
                "supporting": [row[1].source for row in rivals]}
    if rivals:
        dated = [row for row in [top] + rivals if row[1].ts is not None]
        if len(dated) == len([top] + rivals):
            dated.sort(key=lambda row: (row[1].ts, row[1].source))
            winner, loser = dated[-1], dated[0]
            return {"answer": winner[1].value,
                    "source_id": winner[1].source,
                    "sources": [row[1].source for row in [top] + rivals],
                    "correction": {"was": loser[1].value,
                                   "now": winner[1].value,
                                   "from": loser[1].source,
                                   "to": winner[1].source}}
        return {"answer": None, "reason": "conflicting_sources",
                "sources": [row[1].source for row in [top] + rivals]}
    return {"answer": top[1].value, "source_id": top[1].source,
            "sources": [s.source for s in top[2]]}
