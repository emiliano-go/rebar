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

    REBAR_FUSION         fusion modes (see fused_decode.modes); unset is the
                         shipped default
    REBAR_FUSION_BUDGET  fused prefix characters (default 240)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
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
    """Whether any fusion mode is on (see ``fused_decode.modes``)."""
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
        return self.value.strip().lower() in self.evidence.lower()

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
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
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


def _bounded(fields, budget_chars, adapter=""):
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
    rest.sort(key=lambda f: (-float(f.score or 0.0), f.source_id, f.name))
    cap = max(0, int(budget_chars))
    out, used = [], 0
    for f in state + rest:
        need = len("m:%s:%s" % (f.kind, f.text())) + (1 if out else 0)
        if used + need > cap or len(out) >= MAX_FIELDS:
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
        if owner is not None and user is not None and str(owner) != str(user):
            continue
        key, value = _key_value(item, query or getattr(envelope, "query", ""))
        text = str(getattr(item, "text", "") or "")
        if _secret(key, value, text):
            continue
        kind = item.kind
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
        src = _ref_id(refs[0]) if refs else "computed:%s" % (name or "?")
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


def merge(*contexts, budget_chars=None, adapter=""):
    """Union of several contexts, bounded and deduped (first keeps order)."""
    fields, verification = [], {}
    query = ""
    for ctx in contexts:
        if not ctx:
            continue
        fields.extend(ctx.fields)
        verification.update(ctx.verification or {})
        query = query or ctx.query
    out = _bounded(fields, budget() if budget_chars is None else budget_chars,
                   adapter=adapter)
    return replace(out, query=query, verification=verification)


@dataclass(frozen=True)
class HopChain:
    """Evidence packed one hop at a time, each hop bridged by the last value.

    The joint-fusion rule from the fusion research: a hop's query is the
    question plus the grounded value the previous hop found, and a hop never
    re-packs a source an earlier hop spent. The chain is immutable - every
    extend returns a new chain - so a caller can keep the one-shot context and
    the grown one side by side and compare them.
    """

    query: str
    hops: tuple = ()
    budget: int = DEFAULT_BUDGET

    def sources(self):
        seen, out = set(), []
        for hop in self.hops:
            for f in hop.fields:
                if f.source_id not in seen:
                    seen.add(f.source_id)
                    out.append(f.source_id)
        return tuple(out)

    def extend(self, ctx):
        """This chain plus ``ctx``'s unspent fields as the next hop."""
        spent = set(self.sources())
        kept = []
        for f in ctx.fields:
            if f.kind != "state" and f.source_id in spent:
                continue
            kept.append(replace(f, hop=len(self.hops)))
        if not any(f.kind != "state" for f in kept):
            return self
        hop = replace(ctx, fields=tuple(kept), dropped=ctx.dropped)
        return replace(self, hops=self.hops + (hop,))

    def bridge(self):
        """The next hop's query: the question plus the last grounded value."""
        for hop in reversed(self.hops):
            vals = [f for f in hop.fields
                    if f.kind != "state" and f.grounded()]
            if vals:
                best = sorted(vals, key=lambda f: (-f.score, f.source_id))[0]
                return "%s %s" % (self.query, best.value)
        return self.query

    def context(self):
        """Every hop merged into the one context a decode reads."""
        merged = merge(*self.hops, budget_chars=self.budget)
        return replace(merged, query=self.query)


def fuse_hops(query, retrieve, max_hops=2, budget_chars=None):
    """Grow a :class:`HopChain` by calling ``retrieve(query, spent)`` per hop.

    ``retrieve`` is the organ query (an archive in production, a fixture in a
    test); it receives the bridge query and the source ids already spent, and
    returns a FusedContext or None. A hop with nothing new stops the chain,
    so the deterministic fallback is the one-shot package.
    """
    chain = HopChain(query=str(query),
                     budget=budget() if budget_chars is None else budget_chars)
    for _ in range(max(0, int(max_hops))):
        try:
            nxt = retrieve(chain.bridge(), chain.sources())
        except TypeError:
            nxt = retrieve(chain.bridge())
        if not nxt:
            break
        grown = chain.extend(nxt)
        if grown.hops == chain.hops:
            break
        chain = grown
    return chain
