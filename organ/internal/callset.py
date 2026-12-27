"""Call-set builder (C3): expand one call template into N calls from per-call mention groups.

The caller says which mentions belong to which call. Code copies them into the template
and checks the result: at most 16 calls, more than one call only for a read operation, no
listed mention left out of every call, no mention shared by two calls, every required
slot filled, and no two calls identical. A failed check is `ambiguous` with reasons.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from organ.graph.contracts import ACCESS_MODES
from organ.graph.errors import ContractError
from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal.mentions import Mention

MAX_FANOUT = 16


@dataclass(frozen=True)
class CallTemplate:
    """One operation with the slots it takes. `fixed` is the same in every call."""

    operation: str
    slots: tuple[str, ...]
    required: tuple[str, ...] = ()
    fixed: Mapping[str, Any] = field(default_factory=dict)
    access: str = "read"

    def __post_init__(self) -> None:
        if not isinstance(self.operation, str) or not self.operation.strip():
            raise ContractError("empty_value", "operation must be a non-empty string")
        if not isinstance(self.slots, tuple) or not all(isinstance(s, str) for s in self.slots):
            raise ContractError("wrong_type", "slots must be a tuple of strings")
        if not set(self.required) <= set(self.slots):
            raise ContractError("unknown_required", "every required slot must be in slots")
        if not set(self.fixed) <= set(self.slots):
            raise ContractError("unknown_fixed", "every fixed slot must be in slots")
        if self.access not in ACCESS_MODES:
            raise ContractError("invalid_access", f"access must be one of {ACCESS_MODES}")


@dataclass(frozen=True)
class Call:
    """One expanded call. `index` is its position in the group list."""

    index: int
    operation: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class CallSet:
    """Outcome of expand(). `status` is done, ambiguous, missing or failed."""

    status: str
    calls: tuple[Call, ...] = ()
    reasons: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()
    unfilled: tuple[tuple[int, str], ...] = ()


def _key(mention: Mention) -> tuple[str, int, int]:
    return (mention.kind, mention.start, mention.end)


def _value(mention: Mention) -> Any:
    return mention.value if mention.value is not None else mention.text


def _canon(arguments: Mapping[str, Any]) -> str:
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"))


def _check_inputs(template: CallTemplate, groups: Sequence[Mapping[str, Mention]],
                  listed: Sequence[Mention]) -> None:
    for group in groups:
        if not isinstance(group, Mapping):
            raise ContractError("wrong_type", "each group must map slot names to mentions")
        for slot, mention in group.items():
            if not isinstance(mention, Mention):
                raise ContractError("wrong_type", f"slot {slot!r} must hold a Mention")
    for mention in listed:
        if not isinstance(mention, Mention):
            raise ContractError("wrong_type", "listed entries must be Mention objects")


def expand(template: CallTemplate, groups: Sequence[Mapping[str, Mention]],
           listed: Sequence[Mention] = (), *, trace: TurnTrace | None = None) -> CallSet:
    """Build the call set (see _expand) and record its status and reasons on `trace`."""
    result = _expand(template, groups, listed)
    t = trace or NULL_TURN
    if t.enabled:
        t.decision("callset", "expand", result.status,
                   candidates=["done", "ambiguous", "failed", "missing"],
                   reason=",".join(result.reasons) or "all groups bound",
                   scores={"groups": len(groups), "calls": len(result.calls)})
    return result


def _expand(template: CallTemplate, groups: Sequence[Mapping[str, Mention]],
            listed: Sequence[Mention] = ()) -> CallSet:
    """Build one call per group and verify the set. See the module docstring for the checks.

    `groups[i]` maps slot names to the mentions that fill them for call i. `listed` are the
    mentions the request enumerates; each must appear in some group.
    """
    _check_inputs(template, groups, listed)
    if not groups:
        return CallSet(status="missing", reasons=("no_groups",))
    if len(groups) > MAX_FANOUT:
        return CallSet(status="failed", reasons=("fanout_limit",))
    if len(groups) > 1 and template.access != "read":
        return CallSet(status="failed", reasons=("fanout_write",))
    for group in groups:
        unknown = [slot for slot in group if slot not in template.slots]
        if unknown:
            return CallSet(status="failed", reasons=(f"unknown_slot:{unknown[0]}",))

    # Coverage: a listed mention must be in some group, and only in one.
    usage: dict[tuple[str, int, int], int] = {}
    for group in groups:
        for mention in group.values():
            usage[_key(mention)] = usage.get(_key(mention), 0) + 1
    reasons: list[str] = []
    dropped = tuple(m.text for m in listed if _key(m) not in usage)
    if dropped:
        reasons.append("dropped_entity")
    if any(count > 1 for count in usage.values()):
        reasons.append("shared_entity")

    calls: list[Call] = []
    unfilled: list[tuple[int, str]] = []
    for index, group in enumerate(groups):
        arguments: dict[str, Any] = dict(template.fixed)
        for slot, mention in group.items():
            arguments[slot] = _value(mention)
        for slot in template.required:
            if slot not in arguments:
                unfilled.append((index, slot))
        calls.append(Call(index=index, operation=template.operation, arguments=arguments))
    if unfilled:
        reasons.append("unfilled_slot")

    seen: set[str] = set()
    for call in calls:
        canon = _canon(call.arguments)
        if canon in seen:
            reasons.append("duplicate_call")
            break
        seen.add(canon)

    if reasons:
        return CallSet(status="ambiguous", calls=tuple(calls), reasons=tuple(reasons),
                       dropped=dropped, unfilled=tuple(unfilled))
    return CallSet(status="done", calls=tuple(calls))
