"""Contract-only verifier for controller calls.

The verifier checks schema contracts, mode/state consistency, duplicate writes,
and argument grounding in observed state.  It does not judge semantic
plausibility.  A contract mismatch is ``reject``; insufficient evidence is
``abstain`` so the controller can route to a fallback instead of blocking a
valid chain.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

from organ.dialogue_state import DialogueState
from organ.mt_schema_world import SchemaWorld, split_call

PASS = "pass"
ABSTAIN = "abstain"
REJECT = "reject"


@dataclass
class VerifierVerdict:
    status: str = PASS
    issues: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status == PASS

    def line(self) -> str:
        return "%s:%s" % (self.status, ",".join(self.issues) or self.reason)


def _worst(a: str, b: str) -> str:
    order = {PASS: 0, ABSTAIN: 1, REJECT: 2}
    return a if order.get(a, 0) >= order.get(b, 0) else b


def _flatten(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except Exception:
        _fell_back()
        return str(value)


class MTVerifier:
    def __init__(self, world: SchemaWorld | Mapping[str, Any] | Iterable[Any]
                 | None = None, strict_grounding: bool = False) -> None:
        if isinstance(world, SchemaWorld):
            self.world = world
        elif world is None:
            self.world = SchemaWorld()
        else:
            self.world = SchemaWorld.from_offered(world)
        self.strict_grounding = bool(strict_grounding)

    def _grounded(self, value: Any, param: str, text: str,
                  state: Optional[DialogueState], card) -> bool:
        if value in (None, "", [], {}):
            return True
        literal = str(value)
        if literal and literal.lower() in str(text or "").lower():
            return True
        if card is not None:
            if value in card.enum_values(param):
                return True
            default = card.param_spec(param).get("default")
            if default is not None and value == default:
                return True
        if state is not None:
            for entity in state.entities:
                if entity.valid and str(entity.value) == literal:
                    return True
            for item in state.recent_results or []:
                if literal.lower() in _flatten(item).lower():
                    return True
            if literal.lower() in _flatten(state.user_facts).lower():
                return True
        return False

    def verify_call(self, name: str, args: Mapping[str, Any] | None,
                    state: Optional[DialogueState] = None,
                    query: str = "") -> VerifierVerdict:
        card = self.world.get(name)
        check = self.world.validate_call(name, args or {})
        if not check.ok:
            codes = set(check.codes())
            abstain_codes = {"missing_required", "enum_mismatch"}
            status = ABSTAIN if codes <= abstain_codes else REJECT
            return VerifierVerdict(status, check.lines())
        if state is not None and card is not None and card.mutating:
            for row in state.tool_history or []:
                if row.get("name") == name and row.get("args") == dict(args or {}):
                    return VerifierVerdict(REJECT, ["duplicate_write"])
        issues = []
        for param, value in (args or {}).items():
            if not self._grounded(value, str(param), query, state, card):
                issues.append("ungrounded_arg:%s.%s" % (name, param))
        if issues and self.strict_grounding:
            return VerifierVerdict(ABSTAIN, issues)
        return VerifierVerdict(PASS)

    def verify_turn(self, state: DialogueState, text: str,
                    calls: Iterable[Mapping[str, Any] | str],
                    mode: str = "call",
                    offered: Mapping[str, Any] | Iterable[Any] | None = None
                    ) -> VerifierVerdict:
        if offered is not None:
            self.world = SchemaWorld.from_offered(offered)
        normalized = []
        for raw in calls or ():
            name, args = split_call(raw)
            if name:
                normalized.append((name, args))
        if mode == "call" and not normalized:
            return VerifierVerdict(REJECT, ["empty_call"])
        if mode not in ("call", "repair") and normalized:
            return VerifierVerdict(REJECT, ["non_call_has_calls"])
        if mode == "need_slot":
            if not (state.pending or (state.goal is not None
                                      and state.goal.missing())):
                return VerifierVerdict(
                    REJECT, ["clarify_without_missing_slot"])
        if mode == "need_method":
            if not any(v == "missing" for v in state.availability.values()):
                return VerifierVerdict(
                    REJECT, ["need_method_without_missing_method"])
        status = PASS
        issues: list[str] = []
        seen = []
        for name, args in normalized:
            verdict = self.verify_call(name, args, state, text)
            status = _worst(status, verdict.status)
            issues.extend(verdict.issues)
            key = (name, _flatten(args))
            if key in seen:
                status = _worst(status, REJECT)
                issues.append("duplicate_in_plan")
            seen.append(key)
        return VerifierVerdict(status, issues)
