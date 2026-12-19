"""Organ-computed values, evidence and state as typed fields for the decoder.

The organ already computes the turn's answer material: the Rust context
package keeps computed values separate from evidence and carries explicit
verification (`organ-rs/src/context.rs`), the reasoning lane selects a
bounded, owner-tagged envelope (`core_py/reason_context.py`), and the tool
pipeline has a result with its records. Until now the only crossing into the
decoder was text: the envelope was rendered into the facts line and the model
read it as prompt bytes (``reason_context.facts_line``).

This module is the typed form of that crossing. A :class:`FusedContext` is a
bounded tuple of :class:`FusedField` values with provenance, plus the state
labels and verification flags, that the deep-fusion path can:

* embed as structured memory fields in the decoder prefill
  (``organ/fused_decode.py``),
* turn into adapter rows injected into the input residual
  (``organ/fusion_adapter.py``),
* condition the decode grammar on, and
* check the proposal against afterwards.

Rules this module keeps, because they are the ones a production crossing can
break quietly:

* **Owner isolation.** A field whose ``owner`` is another user is dropped
  here, again, even though the caller's selection already filtered. The
  fused context never reads a store, archive or file, so it cannot widen
  access: it only carries what the turn already holds.
* **Secrets never ride along.** A field whose name or value names a
  password, token, key, card or social security number is dropped before it
  can reach a prompt, a trace or an adapter.
* **Bounded.** The prefix is capped in characters (``REBAR_FUSION_BUDGET``,
  default 240) and in fields, so a large package cannot spend the attention
  window or the prompt ceiling on context.
* **Deterministic.** The same fields, budget and clock produce the same
  prefix bytes and the same fingerprint; nothing here iterates a set or
  reads unordered state.
* **Provenance survives.** Every field keeps the source id it came from, so
  a proposal can be checked back against exactly the item that justified it.

Env knobs (read at call time):

    REBAR_FUSION         extra fusion modes (see fused_decode.modes); the
                         mandatory core (grammar, trace) is always on and
                         this variable cannot disable it
    REBAR_FUSION_BUDGET  fused prefix characters (default 240)
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import datetime
from dataclasses import dataclass, field, replace

ENV = "REBAR_FUSION"
BUDGET_ENV = "REBAR_FUSION_BUDGET"
DEFAULT_BUDGET = 240
MAX_FIELDS = 12
MAX_NAME = 24
MAX_VALUE = 48

KINDS = ("record", "imprint", "memory", "document", "organ", "computed",
         "evidence", "state", "tool")

#: A value that names a credential is never fused. The match is on the whole
#: field (name and value), so a record about "my passport number" is dropped
#: too: erring toward dropping is the safe direction for a prompt.
_SECRET_RE = re.compile(
    r"(?i)\b(password|passcode|passwd|secret|token|api[_-]?key|"
    r"private[_-]?key|access[_-]?key|credit[ _-]?card|card[ _-]?number|"
    r"ssn|social[ _-]security|cvv|pin[ _-]?code)\b")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def enabled():
    """Whether fusion is on: always true, the core is mandatory.

    Kept as a function (rather than a constant) because callers read it at
    call time and because the optional modes are still parsed live; the
    mandatory core in ``fused_decode.modes`` can never be emptied.
    """
    from . import fused_decode
    return bool(fused_decode.modes())


def budget():
    """The fused prefix character budget, capped by the document window."""
    raw = os.environ.get(BUDGET_ENV)
    try:
        value = int(raw) if raw not in (None, "") else DEFAULT_BUDGET
    except (TypeError, ValueError):
        value = DEFAULT_BUDGET
    value = max(0, value)
    try:
        from core_py import harness_caps
        ceiling = max(0, int(harness_caps.document_window()))
        return min(value, ceiling) if ceiling else value
    except Exception:
        return value


def _clean(text, cap):
    """One line of printable, bounded text: no control bytes, no runaways."""
    out = _CTRL_RE.sub(" ", str(text or "")).strip()
    out = " ".join(out.split())
    return out[:cap]


def _secret(*texts):
    return any(_SECRET_RE.search(str(t or "")) for t in texts)


def is_secret(*texts):
    """Whether any text names a credential (the one secret rule, public).

    Callers in other fusion lanes (``fused_answer``) must use this name, not
    the private one: a rename of ``_secret`` would otherwise turn their check
    into a silent ``False`` and let a credential through.
    """
    return _secret(*texts)


def owner_visible(owner, user):
    """Whether a field owned by ``owner`` may be shown to ``user``.

    An ownerless row is public state. An owned row is kept only for its
    owner, and a caller that names no user gets none of them: not knowing
    who the turn is for is not permission to show it to anyone.
    """
    if owner is None:
        return True
    return user is not None and str(owner) == str(user)


def call_retrieve(retrieve, query, spent=()):
    """Call a ``retrieve(query[, spent])`` without guessing by exception.

    The two-argument form is the contract; a one-argument callable is the
    older shape. The arity is decided from the signature, so a ``TypeError``
    raised *inside* the retrieval is not read as "wrong arity" and retried:
    the retry would run the same query twice and hide the real failure.
    Without a signature (a C function) the legacy probe is the only option,
    and it is kept exactly as it was.
    """
    try:
        params = list(inspect.signature(retrieve).parameters.values())
    except (TypeError, ValueError):
        try:
            return retrieve(query, spent)
        except TypeError:
            return retrieve(query)
    positional = [p for p in params
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if any(p.kind == p.VAR_POSITIONAL for p in params) or len(positional) >= 2:
        return retrieve(query, spent)
    return retrieve(query)


# ---------------------------------------------------------------- verification
#: Dimensions of the measurement units a fused value may name. Small on
#: purpose: a check that claims to know every unit is how a wrong conversion
#: gets through, and this one only ever rejects a value that names a unit it
#: knows while the question asks for another dimension.
_UNIT_DIM = {
    "s": "time", "sec": "time", "secs": "time", "second": "time",
    "seconds": "time", "min": "time", "mins": "time", "minute": "time",
    "minutes": "time", "h": "time", "hr": "time", "hrs": "time",
    "hour": "time", "hours": "time", "day": "time", "days": "time",
    "week": "time", "weeks": "time",
    "m": "length", "meter": "length", "meters": "length", "km": "length",
    "kilometer": "length", "kilometers": "length", "mile": "length",
    "miles": "length", "ft": "length", "feet": "length",
    "kg": "mass", "g": "mass", "gram": "mass", "grams": "mass",
    "lb": "mass", "lbs": "mass", "pound": "mass", "pounds": "mass",
    "usd": "money", "dollar": "money", "dollars": "money", "$": "money",
    "eur": "money", "euro": "money", "euros": "money", "\u20ac": "money",
    "\u00b0c": "temp", "celsius": "temp", "\u00b0f": "temp",
    "fahrenheit": "temp",
}
#: A number with the unit word that follows it (``42 dollars``, ``3 km``).
_MEASURE_RE = re.compile(
    r"(?<![\w.])(-?\d+(?:[.,]\d+)?)\s*([A-Za-z$\u20ac\u00b0]+)")
#: A unit word in the question, with no number required (``how many dollars``).
_UNIT_WORD_RE = re.compile(
    r"(?i)\b(seconds?|minutes?|hours?|days?|weeks?|meters?|kilometers?|"
    r"miles?|feet|kg|grams?|pounds?|dollars?|euros?|celsius|fahrenheit)\b")
_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def _date_verdict(text):
    """(ok, reason) for every ISO date ``text`` claims.

    A date that does not exist is never admitted: ``2026-02-30`` is a typo or
    an invented value, and a bridge built on it retrieves the wrong document.
    The range check keeps a plausible year: a fused value is turn material,
    not a historical record or a far-future claim.
    """
    for match in _DATE_RE.finditer(str(text or "")):
        try:
            day = datetime.date(int(match.group(1)), int(match.group(2)),
                                int(match.group(3)))
        except ValueError:
            return False, "impossible date %s" % match.group(0)
        if not 1900 <= day.year <= 2100:
            return False, "date out of range %s" % match.group(0)
    return True, ""


def _unit_verdict(value, query):
    """(ok, reason) for a value's unit against the question's unit.

    Only a disagreement between two known dimensions rejects: an unknown unit
    word is not evidence of a wrong one, and a bare number can answer a unit
    question (``42`` for ``how many dollars``).
    """
    asked = {_UNIT_DIM[m.group(1).lower()]
             for m in _UNIT_WORD_RE.finditer(str(query or ""))
             if m.group(1).lower() in _UNIT_DIM}
    for match in _MEASURE_RE.finditer(str(value or "")):
        dim = _UNIT_DIM.get(match.group(2).lower())
        if dim is None:
            continue
        if asked and dim not in asked:
            return False, "unit %s does not answer %s" % (
                match.group(2), "/".join(sorted(asked)))
    return True, ""


def verify_field(f, query=""):
    """The per-hop verdict for one field: grounding, date and unit.

    Returns ``{"field", "source", "value", "ok", "reasons"}``. A state label is
    turn metadata, not a claim, so it always passes. The checks are the C3
    rule: a hop may only bridge on a value that is grounded in its evidence,
    is not stale, and whose date and unit do not contradict the question.
    """
    reasons = []
    if f.kind != "state":
        if f.stale:
            reasons.append("stale")
        if not f.grounded():
            reasons.append("ungrounded")
        ok, why = _date_verdict(f.value)
        if not ok:
            reasons.append(why)
        ok, why = _unit_verdict(f.value, query)
        if not ok:
            reasons.append(why)
    return {"field": f.name, "source": f.source_id, "value": f.value,
            "ok": not reasons, "reasons": tuple(reasons)}


def best_bridge(ctx, exclude=()):
    """The grounded field a next hop should start from, or None.

    Newest hop first (its value is the one just grounded), then score, then
    the shorter value: a short value is an entity and makes a clean query,
    while a long window is a sentence that matches everything loosely. The
    order is total, so two processes pick the same field.

    ``exclude`` names values already used as bridges: a value that was asked
    once cannot move the query a second time, so it is skipped rather than
    re-asked. A value already inside the question is skipped too.
    """
    blocked = {str(v).strip().lower() for v in exclude or ()}
    asked = str(getattr(ctx, "query", "") or "").lower()
    vals = [f for f in ctx.fields
            if f.kind != "state" and f.grounded() and f.value.strip()
            and f.value.strip().lower() not in blocked
            and f.value.strip().lower() not in asked]
    if not vals:
        return None
    return sorted(vals, key=lambda f: (-int(f.hop), -float(f.score or 0.0),
                                      len(f.value), f.source_id))[0]


#: Capitalized spans are how a decoded value names an entity. The stop list
#: keeps a sentence's first word ("The", "It") from becoming a bridge.
_NAME_RE = re.compile(r"[A-Z][\w'\u2019-]*(?:\s+[A-Z][\w'\u2019-]*)*")
_BRIDGE_STOP = {
    "a", "an", "and", "as", "at", "by", "for", "from", "he", "her", "his",
    "i", "in", "is", "it", "its", "my", "of", "on", "or", "our", "she",
    "that", "the", "their", "they", "this", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "with", "you", "your",
}


def bridge_phrase(value, query=""):
    """The shortest name-like span of ``value`` the query does not carry yet.

    A decoded value is often a whole window ("Ana works at Acme."), and
    appending it to the query dilutes the next retrieval: every word of the
    old sentence competes with the one new entity. The shortest new
    capitalized span is the entity a next hop should ask about; a value with
    no such span (a number, a lowercase token) is used verbatim, and a value
    whose spans are all already asked stays whole so the query still moves.
    """
    text = " ".join(str(value or "").split())
    if not text:
        return ""
    asked = str(query or "").lower()
    spans = [m.group(0) for m in _NAME_RE.finditer(text)
             if m.group(0).lower() not in _BRIDGE_STOP]
    new = [span for span in spans if span.lower() not in asked]
    if not new:
        return text
    return sorted(new, key=lambda span: (len(span), text.find(span)))[0]


@dataclass(frozen=True)
class FusedField:
    """One organ-computed value with the id that proves where it came from."""

    name: str
    value: str
    kind: str
    source_id: str
    score: float = 0.0
    verified: bool = False
    stale: bool = False
    owner: str | None = None
    #: The text this value was read from (an excerpt, a record body). Kept for
    #: the grounding check only: it is never rendered into the prefix.
    evidence: str = ""
    #: Which retrieval hop produced the field (0 for a one-shot package).
    hop: int = 0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError("unknown fused kind: %r" % (self.kind,))
        if not self.source_id:
            raise ValueError("a fused field needs a source id")

    def text(self):
        """The field as one prompt-safe token: ``name=value``."""
        return "%s=%s" % (_clean(self.name, MAX_NAME) or "ctx",
                         _clean(self.value, MAX_VALUE))

    def grounded(self):
        """Whether the value is backed by evidence, not just retrieved.

        A record, computed value or state label carries its own provenance.
        A document excerpt or evidence item is only grounded when its value
        occurs verbatim in the text it was read from - the C1 rule: a value
        slot may admit only what the evidence actually says.
        """
        if self.verified or self.kind in (
                "record", "tool", "computed", "state", "organ", "imprint",
                "memory"):
            return True
        if not self.evidence:
            return False
        # Whitespace is formatting, not content: an excerpt is re-wrapped by
        # the pipeline while the span it was read from keeps its newlines, so
        # both sides are folded before the containment check.
        value = " ".join(self.value.split()).lower()
        evidence = " ".join(self.evidence.split()).lower()
        if not value:
            return False
        if value in evidence:
            # A bare number is grounded in its own token, not in a longer
            # one: "10" must not be backed by "100" or "1.10".
            if re.fullmatch(r"-?\d+(?:[.,]\d+)?", value):
                return re.search(r"(?<![\w.])%s(?![\w.])" % re.escape(value),
                                 evidence) is not None
            return True
        return False

    def summary(self):
        out = {"name": self.name, "kind": self.kind,
               "source": self.source_id}
        if self.verified:
            out["verified"] = True
        if self.stale:
            out["stale"] = True
        return out


def _window(text, query, cap=MAX_VALUE):
    """A capped excerpt of ``text`` centred on the query's first strong term.

    A document turn can carry the answer a hundred bytes in; taking the first
    ``cap`` bytes would keep the greeting and drop the answer. The window
    starts a third of the cap before the earliest query-term match, so the
    term and what follows it both survive. No match keeps the head.
    """
    text = str(text or "")
    if len(text) <= cap:
        return text
    low = text.lower()
    best = -1
    for tok in sorted({t for t in re.findall(r"[a-z0-9]+", str(query).lower())
                       if len(t) > 2}, key=len, reverse=True):
        at = low.find(tok)
        if at >= 0 and (best < 0 or at < best):
            best = at
    if best < 0:
        return text[:cap]
    start = max(0, best - cap // 3)
    return text[start:start + cap]


def _key_value(item, query=""):
    """A context item's (key, value), without re-deriving what it carries."""
    key = _clean(getattr(item, "key", None) or "", MAX_NAME)
    value = getattr(item, "value", None)
    if value is not None:
        return key or "ctx", str(value)
    text = str(getattr(item, "text", "") or "")
    if key and text.lower().startswith((key + " is ").lower()):
        after = text[len(key) + 4:]
        if after:
            return key, after
    return key or "ctx", _window(text, query)


#: Which kind's value a grammar slot should prefer when two fields share a
#: name. A record or a computed value is an assertion; a document excerpt is
#: evidence for it and must not make the slot ambiguous.
_KIND_RANK = {"state": 0, "record": 1, "tool": 1, "computed": 1,
              "imprint": 2, "memory": 2, "organ": 3, "document": 4,
              "evidence": 5}


def _verified(item):
    meta = getattr(item, "meta", None) or {}
    return bool(meta.get("verified"))


@dataclass
class FusedContext:
    """The bounded, owner-scoped context one decoder turn may fuse.

    ``fields`` keep document order of the caller's selection; ``values`` is a
    derived name -> distinct values map used by the grammar conditioning.
    """

    query: str
    fields: tuple = ()
    verification: dict = field(default_factory=dict)
    budget: int = DEFAULT_BUDGET
    dropped: int = 0
    adapter: str = ""

    def __bool__(self):
        return bool(self.fields)

    def sources(self):
        seen, out = set(), []
        for f in self.fields:
            if f.source_id not in seen:
                seen.add(f.source_id)
                out.append(f.source_id)
        return out

    def values(self):
        """name -> distinct values, in first-seen order (grammar input)."""
        out = {}
        for f in self.fields:
            bucket = out.setdefault(f.name, [])
            if f.value not in bucket:
                bucket.append(f.value)
        return {k: tuple(v) for k, v in out.items()}

    def value_for(self, slot):
        """The values a template slot may take, conservatively.

        An exact name match wins; then a slot that contains the field name (or
        the reverse) so ``{item}`` meets ``item`` and ``{tool}`` meets
        ``shopping`` only when the name is a whole word of the slot. With no
        match, a single distinct fused value is offered to every slot -
        one context value cannot make a slot ambiguous - and nothing else is.
        """
        slot = _clean(slot, MAX_NAME).lower()

        def pick(fields):
            if not fields:
                return ()
            best = min(_KIND_RANK.get(f.kind, 9) for f in fields)
            out = []
            for f in fields:
                if _KIND_RANK.get(f.kind, 9) == best and f.value not in out:
                    out.append(f.value)
            return tuple(out)

        grounded = [f for f in self.fields if f.grounded()]
        exact = [f for f in grounded if f.name.lower() == slot]
        if exact:
            return pick(exact)
        near = [f for f in grounded
                if slot and (f.name.lower() in slot.split("_")
                             or slot in f.name.lower().split("_"))]
        if near:
            return pick(near)
        # No name relation: offer nothing. A value that happens to be the only
        # one is still not evidence that this slot asked for it - guessing
        # here is how a template word gets re-picked as a value.
        return ()

    def state_fields(self):
        return tuple(f for f in self.fields if f.kind == "state")

    def fingerprint(self):
        """A stable digest of everything the fused decode depends on."""
        payload = {
            "query": self.query,
            "fields": [[f.name, f.value, f.kind, f.source_id,
                        round(float(f.score), 6), f.verified, f.stale]
                       for f in self.fields],
            "verification": self.verification,
            "budget": self.budget,
            "adapter": self.adapter,
        }
        # default=str: a verification row may carry a tuple, a path or an
        # error object from a Rust package. A digest that raises on one of
        # them would fail the turn it was meant to make reproducible.
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True,
                         default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def lines(self, max_chars=None):
        """The prefix fields as prompt lines, dropped from the end to fit.

        Returns ``(lines, kept_fields)``: the lines that fit the budget and
        the fields they came from, in the same order, so a memory row can be
        aligned to each line.
        """
        cap = self.budget if max_chars is None else max(0, int(max_chars))
        lines, kept, used = [], [], 0
        for f in self.fields:
            line = "m:%s:%s" % (f.kind, f.text())
            need = len(line) + (1 if lines else 0)
            if used + need > cap:
                continue
            lines.append(line)
            kept.append(f)
            used += need
        return lines, tuple(kept)

    def prefix_text(self, max_chars=None):
        lines, _kept = self.lines(max_chars)
        return "\n".join(lines)

    def summary(self):
        return {"fields": len(self.fields), "sources": self.sources(),
                "budget": self.budget, "dropped": self.dropped,
                "chars": len(self.prefix_text()),
                "fingerprint": self.fingerprint(),
                "verification": dict(self.verification),
                "adapter": self.adapter}


#: Hard ceiling on the evidence union of a hop chain. Each hop is already
#: bounded on its own, so the union may grow with the hops, but never without
#: a limit: the prefix is prompt bytes, and a chain is not a document.
MAX_UNION_CHARS = 4096


def _bounded(fields, budget_chars, adapter="", max_fields=MAX_FIELDS):
    """Dedupe, rank and cap fields so the prefix fits the budget.

    State fields are always kept (they are two short always-on lines), tool
    and computed values rank by score, evidence after them. The order is
    deterministic: score descending, then source id and name.
    """
    seen, uniq = set(), []
    for f in fields:
        key = (f.kind, f.name, f.value, f.source_id)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(f)
    state = [f for f in uniq if f.kind == "state"]
    rest = [f for f in uniq if f.kind != "state"]
    # Newest hop first, then score: a one-shot package is all hop 0, so its
    # order is unchanged, while a multi-hop union keeps the evidence the last
    # hop just grounded instead of letting an early high-score hop crowd it
    # out of the budget.
    rest.sort(key=lambda f: (-int(f.hop), -float(f.score or 0.0),
                             not bool(f.verified), f.source_id, f.name))
    cap = max(0, int(budget_chars))
    out, used = [], 0
    for f in state + rest:
        need = len("m:%s:%s" % (f.kind, f.text())) + (1 if out else 0)
        if used + need > cap or len(out) >= max_fields:
            continue
        out.append(f)
        used += need
    dropped = len(uniq) - len(out)
    return FusedContext(query="", fields=tuple(out), budget=cap,
                        dropped=dropped, adapter=adapter)


def from_envelope(envelope, user=None, query=None, budget_chars=None,
                  extra=()):
    """A fused context from a selected reasoning envelope.

    The envelope already passed the owner filter and the budget in
    ``reason_context.select``; this re-checks the owner (an item built by a
    caller with a different user is dropped), drops credentials, and adds the
    ``extra`` fields (organ state, computed values) the turn holds.
    """
    fields = []
    items = getattr(envelope, "items", None) or ()
    for item in items:
        owner = getattr(item, "owner", None)
        if not owner_visible(owner, user):
            continue
        try:
            key, value = _key_value(item,
                                    query or getattr(envelope, "query", ""))
            text = str(getattr(item, "text", "") or "")
        except Exception:
            # One malformed item is one missing field, not a failed turn.
            continue
        if _secret(key, value, text):
            continue
        kind = getattr(item, "kind", "")
        if kind not in KINDS:
            # A new organ kind must not raise here: the fused context would
            # vanish for the whole turn because one item was ahead of this
            # module's vocabulary.
            continue
        if kind == "organ" and (item.meta or {}).get("always"):
            kind = "state"
        fields.append(FusedField(
            name=key or "ctx", value=value, kind=kind,
            source_id=str(item.source_id),
            score=float((item.meta or {}).get("score") or 0.0),
            verified=_verified(item), stale=bool(item.stale),
            owner=owner, evidence=text))
    fields.extend(extra or ())
    ctx = _bounded(fields, budget() if budget_chars is None else budget_chars)
    return replace(ctx, query=str(query if query is not None
                                  else getattr(envelope, "query", "")))


#: Which fused-core slot kind reads as which fused field kind. A value is an
#: assertion, a passage is evidence, a memory is a prior, a check is computed.
_BUNDLE_KIND = {"value": "record", "evidence": "document",
                "memory": "memory", "verification": "computed"}


def from_bundle(bundle, user=None, query=None, budget_chars=None):
    """A fused context from a fused-core ``Bundle`` (organ/fused_core.py).

    The main line already builds one bundle per turn (values, evidence,
    memory, checks). The hop chain starts from that same bundle instead of
    re-deriving the turn: one context, two readings. Guidance and stale
    slots are skipped - exactly what ``Bundle.citable`` refuses - so a hop
    can never bridge on material the answer may not cite.
    """
    fields = []
    for slot in getattr(bundle, "slots", ()) or ():
        if getattr(slot, "stale", False) or not getattr(slot, "citable", True):
            continue
        kind = _BUNDLE_KIND.get(getattr(slot, "kind", "") or "")
        if not kind:
            continue
        name = str(getattr(slot, "name", "") or "ctx")
        value = str(getattr(slot, "value", "") or "")
        source = str(getattr(slot, "source", "") or "")
        if not source or _secret(name, value):
            continue
        owner = getattr(slot, "owner", None)
        if not owner_visible(owner, user):
            continue
        fields.append(FusedField(
            name=name, value=value, kind=kind, source_id=source,
            score=float(getattr(slot, "score", 0.0) or 0.0),
            verified=bool(getattr(slot, "citable", False)),
            owner=owner,
            evidence=value if kind == "document" else ""))
    ctx = _bounded(fields, budget() if budget_chars is None else budget_chars)
    return replace(ctx, query=str(query if query is not None
                                  else getattr(bundle, "query", "") or ""))


def from_package(package, user=None, query=None, budget_chars=None, extra=()):
    """A fused context from a Rust ``ContextPackage`` (dict or JSON text).

    Computed values are fused as verified only when the package says both
    that the population was complete and that the arithmetic reconciled -
    the same conjunctive rule the package documents. Evidence contributes its
    source and section, never a whole excerpt: the field is a pointer the
    trace can resolve, not a second copy of the document.
    """
    if isinstance(package, (str, bytes, bytearray)):
        try:
            package = json.loads(package)
        except ValueError:
            package = {}
    if not isinstance(package, dict):
        package = {}
    task = package.get("task") or {}
    query = query if query is not None else task.get("intent")
    verification = dict(package.get("verification") or {})
    fields = []
    for row in package.get("computed") or []:
        if not isinstance(row, dict):
            continue
        name, value = row.get("name"), row.get("value")
        if value is None:
            continue
        refs = row.get("refs") or []
        # A ref that is not a mapping (or an empty one) still leaves a field:
        # the value is the package's, and dropping it because its pointer is
        # malformed would lose a computed number the answer may need.
        src = (_ref_id(refs[0]) if refs else "") \
            or "computed:%s" % (name or "?")
        verified = bool(row.get("complete_population")
                        and row.get("arithmetic_verified"))
        if _secret(name, value):
            continue
        fields.append(FusedField(
            name=str(name or "computed"), value=str(value),
            kind="computed", source_id=src,
            score=1.0 if verified else 0.5, verified=verified,
            hop=int(row.get("hop") or 0)))
    for i, row in enumerate(package.get("evidence") or []):
        if not isinstance(row, dict):
            continue
        source = row.get("source") if isinstance(row.get("source"), dict) \
            else row
        src = _ref_id(source) or "evidence:%d" % i
        excerpt = _clean(row.get("excerpt") or "", MAX_VALUE)
        value = _window(excerpt, query or "") if excerpt \
            else str(source.get("section") or "")
        if not value or _secret(value, excerpt):
            continue
        fields.append(FusedField(
            name="ev%d" % i, value=value, kind="evidence", source_id=src,
            score=float(row.get("score") or 0.0), evidence=excerpt,
            hop=int(row.get("hop") or 0)))
    fields.extend(extra or ())
    ctx = _bounded(fields, budget() if budget_chars is None else budget_chars)
    return replace(ctx, query=str(query or ""), verification=verification)


def _ref_id(ref):
    if not isinstance(ref, dict):
        return ""
    doc = ref.get("doc_id") or ref.get("source_id") or ""
    if not doc:
        return ""
    bits = [str(doc)]
    if ref.get("section"):
        bits.append(str(ref["section"]))
    if ref.get("start") is not None:
        bits.append("%s-%s" % (ref.get("start"), ref.get("end")))
    return ":".join(bits)


def from_result(result, user=None, query=None, budget_chars=None, extra=()):
    """A fused context from one tool result (answer, records, evidence).

    Only the result's own answer material is read: an answer is one field,
    each cited record one more. The result belongs to the turn's owner, so no
    owner filter applies beyond the ``user`` the caller names.
    """
    fields = []
    if isinstance(result, dict):
        answer = result.get("answer")
        if answer is not None and not _secret(answer):
            fields.append(FusedField(
                name="answer", value=str(answer), kind="tool",
                source_id="result:%s" % (result.get("tool") or "turn"),
                score=1.0, verified=result.get("status") == "done"))
        for i, rec in enumerate(result.get("records") or []):
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("id") or "rec%d" % i)
            text = rec.get("text") or rec.get("value") or ""
            if not text or _secret(rid, text):
                continue
            fields.append(FusedField(
                name=rid, value=str(text), kind="record",
                source_id=str(rec.get("source") or "result:record:%s" % rid),
                score=0.5, evidence=str(text)))
        for i, ev in enumerate(result.get("evidence") or []):
            if not isinstance(ev, dict):
                continue
            text = ev.get("text") or ev.get("id") or ""
            if not text or _secret(text):
                continue
            fields.append(FusedField(
                name="ev%d" % i, value=str(text), kind="evidence",
                source_id=str(ev.get("id") or ev.get("source")
                              or "result:ev:%d" % i),
                score=0.25, evidence=str(text)))
    fields.extend(extra or ())
    ctx = _bounded(fields, budget() if budget_chars is None else budget_chars)
    return replace(ctx, query=str(query or ""))


def state_field(name, value, source_id="organ:state"):
    """One always-on organ state label (window, date, route)."""
    return FusedField(name=name, value=value, kind="state",
                      source_id=source_id, score=0.0, verified=True)


def merge(*contexts, budget_chars=None, adapter="", max_fields=None):
    """Union of several contexts, bounded and deduped (first keeps order).

    ``max_fields`` defaults to the one-context cap; a caller that merges n
    already-bounded contexts (the hop chain) may raise it to keep the union,
    and is then responsible for its own ceiling.
    """
    fields, verification = [], {}
    query = ""
    for ctx in contexts:
        if not ctx:
            continue
        fields.extend(ctx.fields)
        verification.update(ctx.verification or {})
        query = query or ctx.query
    out = _bounded(fields, budget() if budget_chars is None else budget_chars,
                   adapter=adapter,
                   max_fields=MAX_FIELDS if max_fields is None else max_fields)
    return replace(out, query=query, verification=verification)


@dataclass(frozen=True)
class HopChain:
    """Evidence packed one hop at a time, each hop bridged by the last value.

    The joint-fusion rule from the fusion research: a hop's query is the
    question plus the grounded value the previous hop found, and a hop never
    re-packs a source an earlier hop spent. The chain is immutable - every
    extend returns a new chain - so a caller can keep the one-shot context and
    the grown one side by side and compare them.

    Every hop is verified before it is packed (``verify_field``): a field that
    is ungrounded, stale, or carries an impossible date or a unit the question
    did not ask for is rejected and recorded in ``verdicts``, never bridged on.
    The chain therefore grows only on evidence that survived the check, and
    the verdict is part of the trace even when a hop adds nothing.
    """

    query: str
    hops: tuple = ()
    budget: int = DEFAULT_BUDGET
    verdicts: tuple = ()

    def sources(self):
        seen, out = set(), []
        for hop in self.hops:
            for f in hop.fields:
                if f.source_id not in seen:
                    seen.add(f.source_id)
                    out.append(f.source_id)
        return tuple(out)

    def citations(self):
        """source id -> the hop that first cited it (union across hops)."""
        out = {}
        for index, hop in enumerate(self.hops):
            for f in hop.fields:
                if f.kind == "state":
                    continue
                out.setdefault(f.source_id, index)
        return out

    def extend(self, ctx, query=None, verify=True):
        """This chain plus ``ctx``'s unspent fields as the next hop."""
        spent = set(self.sources())
        asked = self.query if query is None else str(query)
        kept, rejected = [], []
        for f in ctx.fields:
            if f.kind != "state" and f.source_id in spent:
                continue
            if verify and f.kind != "state":
                verdict = verify_field(f, asked)
                if not verdict["ok"]:
                    rejected.append(verdict)
                    continue
            kept.append(replace(f, hop=len(self.hops)))
        verdict = {"hop": len(self.hops), "query": asked,
                   "kept": tuple(f.source_id for f in kept
                                 if f.kind != "state"),
                   "rejected": tuple(rejected)}
        if not any(f.kind != "state" for f in kept):
            return replace(self, verdicts=self.verdicts + (verdict,))
        hop = replace(ctx, fields=tuple(kept), dropped=ctx.dropped)
        return replace(self, hops=self.hops + (hop,),
                       verdicts=self.verdicts + (verdict,))

    def bridge_field(self, exclude=()):
        """The newest grounded field a next hop may bridge on, or None.

        Only the newest hop with a usable field is read, so the query keeps
        moving forward through the chain instead of re-bridging on an early
        value. ``exclude`` names values already spent as bridges.
        """
        blocked = {str(v).strip().lower() for v in exclude or ()}
        asked = self.query.lower()
        for hop in reversed(self.hops):
            vals = [f for f in hop.fields
                    if f.kind != "state" and f.grounded() and f.value.strip()
                    and f.value.strip().lower() not in blocked
                    and f.value.strip().lower() not in asked]
            if vals:
                return sorted(vals, key=lambda f: (-float(f.score or 0.0),
                                                   len(f.value),
                                                   f.source_id))[0]
        return None

    def bridge(self, exclude=()):
        """The next hop's query: the question plus the last grounded value."""
        best = self.bridge_field(exclude)
        if best is None:
            return self.query
        return "%s %s" % (self.query, bridge_phrase(best.value, self.query))

    def context(self):
        """Every hop merged into the one context a decode reads.

        The union keeps each hop's own bounded evidence instead of shrinking
        the whole chain back into one hop's budget: the per-hop budget is the
        unit, the union is capped at ``MAX_UNION_CHARS`` and a field ceiling
        that grows with the hops. A later hop therefore adds evidence instead
        of evicting what an earlier hop already grounded.
        """
        n = max(1, len(self.hops))
        cap = max(self.budget, min(MAX_UNION_CHARS, self.budget * n))
        merged = merge(*self.hops, budget_chars=cap,
                       max_fields=min(4 * MAX_FIELDS, MAX_FIELDS * n))
        return replace(merged, query=self.query, verification={
            "hops": len(self.hops), "citations": self.citations(),
            "verdicts": self.verdicts, "chars": len(merged.prefix_text()),
            "budget": cap})

    def summary(self):
        return {"hops": len(self.hops), "sources": list(self.sources()),
                "citations": self.citations(), "verdicts": list(self.verdicts),
                "bridge": self.bridge()}


def fuse_hops(query, retrieve, max_hops=2, budget_chars=None, verify=True):
    """Grow a :class:`HopChain` by calling ``retrieve(query, spent)`` per hop.

    ``retrieve`` is the organ query (an archive in production, a fixture in a
    test); it receives the bridge query and the source ids already spent, and
    returns a FusedContext or None. A hop with nothing new stops the chain,
    so the deterministic fallback is the one-shot package. A hop whose fields
    all fail verification also stops the chain: the bridge would not move and
    retrying the same query would only re-pack the same rejected sources.
    """
    chain = HopChain(query=str(query),
                     budget=budget() if budget_chars is None else budget_chars)
    seen = set()
    prev = chain.query
    for _ in range(max(0, int(max_hops))):
        if chain.hops:
            field_ = chain.bridge_field(exclude=seen)
            if field_ is None:
                break
            seen.add(field_.value.strip().lower())
            # the phrase is read against the last query asked, so the entity
            # the previous hop already spent is not chosen again
            bridge = "%s %s" % (chain.query,
                               bridge_phrase(field_.value, prev))
        else:
            # the first hop asks the question itself
            bridge = chain.query
        prev = bridge
        try:
            nxt = call_retrieve(retrieve, bridge, chain.sources())
        except Exception:
            # A retrieval failure is the deterministic fallback, never a
            # failed turn: the chain stops where the evidence stops.
            break
        if not nxt:
            break
        grown = chain.extend(nxt, query=bridge, verify=verify)
        before = len(chain.hops)
        chain = grown
        if len(chain.hops) == before:
            break
    return chain
