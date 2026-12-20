"""The pre-call gate: argument provenance in, execute/ask/retrieve/decline out.

A call is not ready merely because a tool was chosen.  Every required
argument must be bound to a value that still exists, and each bound value has
a source: the user's own words, an earlier tool result, a document span, or a
declared default.  This module keeps that ledger and turns a partially bound
call into one of four explicit outcomes with a named reason:

``execute``   every required argument is bound and fresh
``retrieve``  a missing value is available from a tool result or a call
``ask``       a missing value only the user can supply; one targeted question
``decline``   the request cannot be served with this registry at all

It is deliberately model-free and side-effect free: the caller decides what to
do with the outcome.  A value copied from an older tool result is not fresh
once a later call touched the same entity (``supersede``), which is the whole
reason provenance is recorded per argument instead of per call.
"""
from __future__ import annotations

from core_py.effects import effect_of

#: Where a bound value came from.  Ordered from most to least authoritative.
SOURCE_KINDS = ("user", "tool_result", "doc_span", "default",
                "previous_result", "approved_default")

#: Source kinds that are still evidence after a later turn.
_FRESH = frozenset(SOURCE_KINDS)


class Ledger:
    """Append-only per-argument provenance with supersession.

    Entries are dicts: ``turn``, ``key``, ``value``, ``source_kind``,
    ``source_ref``, ``valid_from`` and ``superseded_by``.  A key's current
    entry is the last one not superseded, so a stale value stays readable
    (why it was believed) while never being used again.
    """

    def __init__(self):
        self.entries = []

    def record(self, key, value, source_kind, source_ref=None, turn=0,
               valid_from=None):
        if source_kind not in SOURCE_KINDS:
            raise ValueError("unknown source kind %r" % (source_kind,))
        entry = {"turn": turn, "key": str(key), "value": value,
                 "source_kind": source_kind, "source_ref": source_ref,
                 "valid_from": valid_from, "superseded_by": None}
        self.entries.append(entry)
        return entry

    def current(self, key):
        """The newest live entry for ``key``, or None."""
        for entry in reversed(self.entries):
            if entry["key"] == str(key) and entry["superseded_by"] is None:
                return entry
        return None

    def lookup(self, key):
        entry = self.current(key)
        return None if entry is None else entry["value"]

    def is_fresh(self, key, turn=None):
        entry = self.current(key)
        if entry is None or entry["source_kind"] not in _FRESH:
            return False
        return turn is None or entry["turn"] <= turn

    def supersede(self, key, by, turn=None):
        """Retire every live entry for ``key``; ``by`` names the replacement.

        Called when a later call mutates the entity an argument was read
        from: the old value is no longer evidence, whatever its source.
        """
        hit = 0
        for entry in self.entries:
            if entry["key"] == str(key) and entry["superseded_by"] is None:
                entry["superseded_by"] = by
                entry["superseded_turn"] = turn
                hit += 1
        return hit

    def invalidate_tool(self, tool, turn=None):
        """Retire values that came from one tool, after it was used again."""
        hit = 0
        for entry in self.entries:
            if entry["superseded_by"] is None \
                    and entry["source_kind"] in ("tool_result",
                                                 "previous_result") \
                    and (entry["source_ref"] or "").split(":", 1)[0] == tool:
                entry["superseded_by"] = "tool:%s" % tool
                entry["superseded_turn"] = turn
                hit += 1
        return hit

    def by_source(self, kind):
        return [e for e in self.entries
                if e["source_kind"] == kind and e["superseded_by"] is None]


def required_args(spec):
    """A tool spec's required argument names, schema first."""
    params = (spec or {}).get("parameters") or {}
    required = params.get("required")
    if required:
        return [str(x) for x in required]
    fields = (spec or {}).get("fields") or {}
    return [k for k in fields if not str(k).startswith("_")]


def supplied_by(spec):
    """Which argument names a tool can produce (its declared inputs)."""
    params = (spec or {}).get("parameters") or {}
    props = params.get("properties") or {}
    if props:
        return set(str(k) for k in props)
    return set(str(k) for k in ((spec or {}).get("fields") or {}))


def decide(spec, args, ledger=None, registry=None, text="", turn=None,
           destructive_ok=False):
    """The four-outcome pre-call decision for one tool.

    ``spec`` is the tool spec (``parameters``/``fields``), ``args`` the values
    already bound, ``registry`` an iterable of other specs that could supply a
    missing value.  The reason is always named so a trace can say which rule
    stopped the call.
    """
    ledger = ledger or Ledger()
    args = dict(args or {})
    required = required_args(spec)
    provenance = {}
    for key in args:
        entry = ledger.current(key)
        if entry is not None:
            provenance[key] = entry["source_kind"]
    missing = []
    for key in required:
        if args.get(key) not in (None, "", [], {}):
            continue
        value = ledger.lookup(key)
        if value not in (None, "", [], {}) and ledger.is_fresh(key, turn):
            args[key] = value
            provenance[key] = ledger.current(key)["source_kind"]
        else:
            missing.append(key)
    if not missing:
        return {"outcome": "execute", "reason": "all_required_bound",
                "args": args, "missing": [], "provenance": provenance}
    # A missing value that another tool can return is a retrieval, not a
    # question: the person asked for an outcome, not an interrogation.
    suppliers = []
    for other in registry or []:
        name = ((other.get("function") or {}).get("name")
                if "function" in other else other.get("name"))
        if name and name == (spec or {}).get("name"):
            continue
        can = supplied_by(other.get("function") or other)
        if can & set(missing):
            suppliers.append(str(name))
    known = {e["key"] for e in ledger.entries}
    stale = [k for k in missing if k in known and not ledger.is_fresh(k, turn)]
    if stale:
        return {"outcome": "retrieve", "reason": "stale_value",
                "args": args, "missing": missing, "stale": stale,
                "suppliers": suppliers[:4], "provenance": provenance}
    if suppliers:
        return {"outcome": "retrieve", "reason": "value_from_tool",
                "args": args, "missing": missing,
                "suppliers": suppliers[:4], "provenance": provenance}
    if destructive_ok or not effect_of(spec)["destructive"]:
        names = ", ".join(missing)
        question = ("What %s should I use for %s?" %
                    (names, (spec or {}).get("name") or "this call"))
        return {"outcome": "ask", "reason": "needs_user_value",
                "args": args, "missing": missing, "question": question,
                "provenance": provenance}
    return {"outcome": "decline", "reason": "no_tool_fits",
            "args": args, "missing": missing, "provenance": provenance}


def apply(spec, args, ledger, registry=None, text="", turn=None):
    """Decide and, for an execute, write the call's provenance to the ledger."""
    out = decide(spec, args, ledger, registry=registry, text=text, turn=turn)
    if out["outcome"] == "execute":
        for key, value in out["args"].items():
            if ledger.current(key) is None:
                ledger.record(key, value, "user", turn=turn)
    return out
