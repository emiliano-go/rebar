"""Argument binder (C4): legal candidates per argument, an injected ranker picks, code verifies.

For each schema property, code lists the candidates that are legal for its type:
mentions (normalized to the type), ledger entries with the same key, enum members and the
schema default. A required string with no candidate may be `needs_generation`; any other
required slot with none is `missing`. Optional slots with no candidate are left out.

When several options are legal, the ranker picks one by candidate id. The ranker cannot
create a value. An optional slot that has a value candidate also offers "absent", so using
or omitting it is a choice the ranker makes. Without a ranker any real choice is
`ambiguous`. Each chosen value is checked against its property schema again.

Binding is per argument, so one mention can match several slots. After all slots are
bound, a mention chosen by two or more slots makes those slots `ambiguous`
(`shared_mention`). Code does not decide which slot keeps it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.schema import SchemaError, check_schema, validate
from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal.mentions import Mention
from organ.internal.normalize import normalize

SOURCES = ("mention", "ledger", "enum", "default")
Ranker = Callable[[str, tuple["Candidate", ...]], str]
_NUMERIC_TYPES = ("number", "integer")


class BinderError(GraphError):
    """A binder input is malformed. `reason` is a snake_case code."""


@dataclass(frozen=True)
class Candidate:
    """One legal value for one argument. `cid` is what a ranker must answer with."""

    cid: str
    source: str
    value: Any
    ref: str = ""


@dataclass(frozen=True)
class ArgBinding:
    """Outcome for one argument. `value` is set only when status is done."""

    name: str
    status: str
    value: Any = None
    source: str = ""
    ref: str = ""
    candidates: tuple[Candidate, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class BindResult:
    """Outcome for a whole call. `arguments` holds the done bindings, or {} when failed."""

    status: str
    arguments: dict[str, Any]
    bindings: tuple[ArgBinding, ...]
    reason: str = ""


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _legal(value: Any, prop: Mapping[str, Any]) -> bool:
    try:
        validate(value, dict(prop))
    except SchemaError:
        return False
    return True


def _mention_values(mention: Mention, prop: Mapping[str, Any]) -> list[tuple[Any, str]]:
    """Values a mention can supply for `prop`, as (value, ref) pairs."""
    ref = f"mention:{mention.start}-{mention.end}"
    kind = prop["type"]
    if kind in _NUMERIC_TYPES and isinstance(mention.value, (int, float)) \
            and not isinstance(mention.value, bool):
        return [(mention.value, ref)]
    if kind in _NUMERIC_TYPES and isinstance(mention.value, dict) \
            and isinstance(mention.value.get("value"), (int, float)):
        return [(mention.value["value"], ref)]
    # A quoted mention's text keeps its quote marks; its value is the quoted content.
    literal = mention.value if mention.kind == "quoted" else mention.text
    result = normalize(literal, dict(prop))
    if result.status == "done":
        return [(result.value, ref)]
    if result.status == "ambiguous":
        return [(value, ref) for value in result.candidates]
    return []


def candidates_for(name: str, prop: Mapping[str, Any], mentions: Sequence[Mention],
                   ledger_entries: Sequence[Mapping[str, Any]]) -> tuple[Candidate, ...]:
    """Every legal, distinct value for one argument.

    Mention and ledger values come first. Only when neither gives one does the schema
    supply candidates: the default, or else the enum members. A value that appears twice
    keeps its first source.
    """
    raw: list[tuple[str, Any, str]] = []
    for mention in mentions:
        raw.extend(("mention", value, ref) for value, ref in _mention_values(mention, prop))
    for entry in ledger_entries:
        if entry.get("key") == name and not entry.get("stale", False):
            raw.append(("ledger", entry.get("value"), f"ledger:{entry.get('id', '')}"))
    if not raw:
        # The schema's own values are used only when the request and the ledger say nothing:
        # a default stands alone; otherwise every enum member is a legal choice.
        if "default" in prop:
            raw.append(("default", prop["default"], "schema"))
        else:
            for member in prop.get("enum", []) or []:
                raw.append(("enum", member, "schema"))

    out: list[Candidate] = []
    seen: set[str] = set()
    for source, value, ref in raw:
        if not _legal(value, prop):
            continue
        canon = _canon(value)
        if canon in seen:
            continue
        seen.add(canon)
        out.append(Candidate(cid=f"c{len(out) + 1}", source=source, value=value, ref=ref))
    return tuple(out)


def _bind_one(name: str, prop: Mapping[str, Any], required: bool,
              mentions: Sequence[Mention], ledger_entries: Sequence[Mapping[str, Any]],
              ranker: Ranker | None) -> ArgBinding:
    cands = candidates_for(name, prop, mentions, ledger_entries)
    if not required and cands and cands[0].source != "default":
        cands = cands + (Candidate(cid=f"c{len(cands) + 1}", source="absent", value=None),)
    if not cands:
        if not required:
            return ArgBinding(name=name, status="done", source="absent")
        if prop.get("type") == "string" and "enum" not in prop:
            return ArgBinding(name=name, status="needs_generation", source="needs_generation")
        return ArgBinding(name=name, status="missing", reason="no_candidate")

    if len(cands) == 1:
        chosen = cands[0]
    elif ranker is None:
        return ArgBinding(name=name, status="ambiguous", candidates=cands,
                          reason="several_candidates")
    else:
        cid = ranker(name, cands)
        by_id = {c.cid: c for c in cands}
        if not isinstance(cid, str) or cid not in by_id:
            return ArgBinding(name=name, status="failed", candidates=cands,
                              reason="ranker_out_of_set")
        chosen = by_id[cid]

    if chosen.source == "absent":
        return ArgBinding(name=name, status="done", source="absent", candidates=cands)
    if not _legal(chosen.value, prop):
        return ArgBinding(name=name, status="failed", candidates=cands,
                          reason="type_mismatch")
    return ArgBinding(name=name, status="done", value=chosen.value, source=chosen.source,
                      ref=chosen.ref, candidates=cands)


_PRIORITY = ("failed", "missing", "ambiguous", "needs_generation", "done")


def bind(schema: Mapping[str, Any], mentions: Sequence[Mention],
         ledger_entries: Sequence[Mapping[str, Any]] = (), *,
         fixed: Mapping[str, Any] | None = None, ranker: Ranker | None = None,
         trace: TurnTrace | None = None) -> BindResult:
    """Bind (see _bind) and record each argument's choice on `trace`."""
    result = _bind(schema, mentions, ledger_entries, fixed=fixed, ranker=ranker)
    t = trace or NULL_TURN
    if t.enabled:
        t.decision("binder", "bind", result.status,
                   candidates=sorted(schema.get("properties", {})),
                   reason=result.reason or ("ranker" if ranker is not None else "default"))
        for b in result.bindings:
            t.decision("binder", f"arg:{b.name}", b.value if b.status == "done" else None,
                       candidates=[{"cid": c.cid, "source": c.source, "value": c.value}
                                   for c in b.candidates],
                       reason=f"{b.status}:{b.reason or b.source}")
    return result


def _bind(schema: Mapping[str, Any], mentions: Sequence[Mention],
          ledger_entries: Sequence[Mapping[str, Any]] = (), *,
          fixed: Mapping[str, Any] | None = None, ranker: Ranker | None = None) -> BindResult:
    """Bind every property of an object `schema`. Raises SchemaError for an unsupported one.

    `ledger_entries` are ledger entries already chosen as relevant to this call (for
    example Ledger.current results). Entries whose key equals an argument name are
    candidates for it. `fixed` values are passed through and are not bound.
    """
    check_schema(dict(schema))
    if schema.get("type") != "object":
        raise BinderError("invalid_schema", "schema must be an object schema")
    for mention in mentions:
        if not isinstance(mention, Mention):
            raise BinderError("wrong_type", "mentions must be Mention objects")
    props: Mapping[str, Any] = schema.get("properties", {})
    required = set(schema.get("required", []))
    preset = dict(fixed or {})
    for name in preset:
        if name not in props:
            raise BinderError("unknown_argument", f"{name!r} is not a parameter")
    for name, prop in props.items():
        if "type" not in prop and name not in preset:
            return BindResult(status="failed", arguments={}, bindings=(),
                              reason=f"untyped_slot:{name}")

    bindings: list[ArgBinding] = []
    for name, prop in props.items():
        if name in preset:
            continue
        binding = _bind_one(name, prop, name in required, mentions, ledger_entries, ranker)
        bindings.append(binding)

    owners: dict[str, list[str]] = {}
    for b in bindings:
        if b.status == "done" and b.source == "mention":
            owners.setdefault(b.ref, []).append(b.name)
    contested = {n for names in owners.values() if len(names) > 1 for n in names}
    bindings = [replace(b, status="ambiguous", value=None, reason="shared_mention")
                if b.name in contested else b for b in bindings]

    status = min((b.status for b in bindings), key=_PRIORITY.index, default="done")
    arguments = dict(preset)
    arguments.update({b.name: b.value for b in bindings if b.status == "done"
                      and b.source != "absent"})
    if status == "failed":
        arguments = {}  # a failed call carries no arguments, not even the bound ones
    if status == "done":
        try:
            validate(arguments, dict(schema))
        except SchemaError as exc:
            return BindResult(status="failed", arguments={}, bindings=tuple(bindings),
                              reason=f"verify:{exc.reason}")
    return BindResult(status=status, arguments=arguments, bindings=tuple(bindings))
