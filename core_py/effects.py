"""Tool-effect knowledge: what a call does, and whether its footprint is legal.

A tool's name and argument schema do not say what calling it changes.  This
module derives an effect declaration from the spec the registry already
carries - read or write, destructive, idempotent, and the footprint (which
record paths it may read and write) - and answers the two questions a gate
asks before a call goes out:

* is every argument inside the declared footprint (no smuggled field)?
* is a destructive call justified by the request that named it?

It is deliberately spec-derived: no tool names are listed here, so a new
tool gets the same treatment as a shipped one.  The vocabulary comes from the
shared CRUD verbs the rules layer already uses.
"""
from __future__ import annotations

import re

from core_py.shared import (CREATE_VERBS, DELETE_VERBS, EDIT_VERBS,
                            QUERY_VERBS)

#: Action names a record envelope uses, mapped to their effect class.
ACTION_EFFECT = {
    "create": "write", "add": "write", "edit": "write", "update": "write",
    "delete": "destructive", "remove": "destructive", "cancel": "destructive",
    "query": "read", "list": "read", "get": "read", "read": "read",
}

#: Words in a tool's own name that make a call destructive even when the
#: action is a generic create (``delete_contact``, ``cancel_order``).
_DESTRUCTIVE_VERBS = frozenset(str(v).lower() for v in DELETE_VERBS) | {
    "cancel", "drop", "erase", "destroy", "purge", "revoke", "clear", "reset"}

#: Words in the *request* that ask for a destructive outcome.
_DESTRUCTIVE_INTENT = _DESTRUCTIVE_VERBS | {
    "remove", "discard", "trash", "wipe", "clean", "unsubscribe", "stop"}


def _name_words(spec):
    name = str((spec or {}).get("name") or "").lower()
    return set(w for w in re.split(r"[^a-z0-9]+", name) if w)


def effect_of(spec, action=None):
    """The declared effect of one call, derived from its spec and action.

    Returns ``{"effect", "read", "write", "destructive", "idempotent",
    "footprint": {"reads", "writes"}}``.  ``effect`` is the strongest class:
    ``destructive`` > ``write`` > ``read``.
    """
    spec = spec or {}
    words = _name_words(spec)
    act = str(action or "").lower()
    declared_action = act or next(
        (a for a in ("delete", "remove", "cancel", "edit", "update", "create",
                     "add", "query", "get", "list", "read")
         if a in words), "")
    kind = ACTION_EFFECT.get(declared_action, "")
    destructive = (kind == "destructive"
                   or bool(words & _DESTRUCTIVE_VERBS)
                   or declared_action in ("delete", "remove", "cancel"))
    write = kind == "write" or destructive
    read = kind == "read" or not write
    fields = [str(k) for k in ((spec or {}).get("fields") or {})
              if not str(k).startswith("_")]
    params = ((spec or {}).get("parameters") or {})
    props = [str(k) for k in (params.get("properties") or {})]
    required = [str(k) for k in (params.get("required") or [])]
    known = fields or props
    writes = set(required) if write else set()
    # A write action writes every field it was given; a read only reads.
    writes |= set(f for f in known if write)
    effect = "destructive" if destructive else ("write" if write else "read")
    return {"effect": effect, "read": read, "write": write,
            "destructive": destructive,
            # deletes and queries are naturally idempotent; a create is not
            "idempotent": destructive or (not write and read),
            "footprint": {"reads": sorted(set(known) - writes) if not write
                          else [],
                          "writes": sorted(writes)}}


def effect_line(spec, action=None):
    """The compact presentation line: ``effect=write,non-idempotent +a +b``."""
    e = effect_of(spec, action)
    flags = [e["effect"]]
    if not e["idempotent"]:
        flags.append("non-idempotent")
    written = ",".join(e["footprint"]["writes"])
    return "effect=%s%s" % (",".join(flags),
                           (" footprint=+%s" % written) if written else "")


def footprint_violation(spec, args):
    """Arguments outside the tool's declared footprint, with a reason.

    Only checked when the spec declares its arguments at all: a tool with no
    schema cannot have an illegal field, and guessing one would refuse valid
    calls.  Internal keys (``_persons`` and friends) are not arguments.
    """
    declared = set(str(k) for k in ((spec or {}).get("fields") or {}))
    declared |= set(str(k) for k in
                    (((spec or {}).get("parameters") or {})
                     .get("properties") or {}))
    if not declared:
        return [], ""
    bad = sorted(str(k) for k in (args or {})
                 if not str(k).startswith("_") and str(k) not in declared)
    if not bad:
        return [], ""
    return bad, ("%s would write outside the declared footprint (%s)"
                 % (", ".join(bad), ", ".join(sorted(declared)[:8])))


def destructive_intent(text):
    """Whether the request itself asks for a destructive outcome."""
    words = set(w for w in re.split(
        r"[^a-z0-9]+", str(text or "").lower()) if w)
    return bool(words & _DESTRUCTIVE_INTENT)


def refusal_safe(spec, text, action=None):
    """Whether a destructive call is safe to execute for this request.

    Safe means the request asked for it in its own words; a destructive tool
    reached by a vague or read-shaped request must not run (the caller asks or
    declines instead).  A non-destructive call is always safe.
    """
    e = effect_of(spec, action)
    if not e["destructive"]:
        return True
    return destructive_intent(text)
