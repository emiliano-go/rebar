"""Chainable, schema-conditioned controller for MT turns.

The controller composes: state update -> candidate provider -> contract
verifier -> deterministic fallback -> execution -> state update.  It never
emits free-form tool text and routes verifier reject/abstain verdicts to a
fallback instead of blocking the turn.  Every intervention is logged.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
from core_py import observe
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

from organ.dialogue_state import DialogueState
from organ.mt_schema_world import SchemaWorld, split_call
from organ.mt_verifier import (
    ABSTAIN, PASS, REJECT, MTVerifier, VerifierVerdict)


@dataclass
class ControllerDecision:
    mode: str = "no_call"
    calls: list = field(default_factory=list)
    verdict: VerifierVerdict = field(default_factory=VerifierVerdict)
    used_fallback: bool = False
    forced: bool = False
    message: str = ""
    interventions: list = field(default_factory=list)


class MTController:
    def __init__(self, verifier: Optional[MTVerifier] = None,
                 fallback: Optional[Callable[[DialogueState, str], Any]]
                 = None,
                 logger: Optional[Callable[[str], None]] = None,
                 max_steps: int = 4) -> None:
        self.verifier = verifier or MTVerifier()
        self.fallback = fallback
        self.logger = logger
        self.max_steps = max(1, int(max_steps))
        self.interventions: list[dict] = []

    def _log(self, record: dict) -> None:
        self.interventions.append(record)
        text = str(record.get("kind") or "")
        if self.logger is not None:
            try:
                self.logger(text)
            except Exception:
                _fell_back()
                pass
        else:
            observe.emit("debug", "mt-controller", part="mt", kind=text)

    @staticmethod
    def _normalize(calls: Iterable[Any] | None) -> list[tuple[str, dict]]:
        out = []
        for raw in calls or ():
            if isinstance(raw, tuple) and len(raw) == 2:
                name, args = str(raw[0]), dict(raw[1] or {})
            else:
                name, args = split_call(raw)
            if name:
                out.append((name, dict(args or {})))
        return out

    @staticmethod
    def _message(state: DialogueState, mode: str) -> str:
        if mode == "need_slot":
            missing = list(state.goal.missing()) if state.goal else []
            for item in state.pending:
                if item.status == "open":
                    missing.extend(x for x in item.missing
                                   if x not in missing)
            return ("Missing required slot(s): " + ", ".join(missing)
                    if missing else "")
        if mode == "need_method":
            missing = [k for k, v in state.availability.items()
                       if v == "missing"]
            return ("Required tool is not offered: " + ", ".join(missing)
                    if missing else "")
        return ""

    def _verify(self, state: DialogueState, text: str, calls, mode: str,
                offered) -> VerifierVerdict:
        raw_calls = []
        for item in calls or ():
            if isinstance(item, tuple):
                raw_calls.append({"name": item[0], "args": item[1]})
            else:
                raw_calls.append(item)
        return self.verifier.verify_turn(
            state, text, raw_calls, mode=mode, offered=offered)

    def plan_turn(self, state: DialogueState, text: str, offered,
                  candidate_calls: Iterable[Any] | None = None,
                  predicted_mode: str = "call",
                  observe: bool = True) -> ControllerDecision:
        if observe:
            state.observe_user(text)
        world = SchemaWorld.from_offered(offered)
        state.observe_availability(world.names(), offered=True)
        candidate = self._normalize(candidate_calls)
        if candidate:
            mode = str(predicted_mode or "call")
            if mode not in ("call", "repair"):
                mode = "call"
            verdict = self._verify(state, text, candidate, mode, offered)
            if verdict.ok:
                return ControllerDecision(mode, candidate, verdict)
            self._log({"kind": "verifier_%s:%s" % (
                verdict.status, ",".join(verdict.issues)),
                "mode": mode})
            if self.fallback is not None:
                try:
                    fallback_calls = self._normalize(
                        self.fallback(state, text))
                except Exception as exc:
                    fallback_calls = []
                    self._log({"kind": "fallback_error:%s" %
                               type(exc).__name__})
                if fallback_calls:
                    fb_verdict = self._verify(
                        state, text, fallback_calls, "call", offered)
                    if fb_verdict.ok:
                        return ControllerDecision(
                            "call", fallback_calls, fb_verdict,
                            used_fallback=True,
                            interventions=list(self.interventions[-2:]))
                    self._log({"kind": "fallback_%s:%s" % (
                        fb_verdict.status,
                        ",".join(fb_verdict.issues))})
            if verdict.status == ABSTAIN and (
                    state.clarify_budget_exhausted()):
                # Budget exhausted: commit to the best current interpretation
                # but keep the uncertainty visible on the decision.
                self._log({"kind": "forced_commit"})
                return ControllerDecision(
                    mode, candidate, verdict, forced=True,
                    message=self._message(state, mode),
                    interventions=list(self.interventions[-2:]))
        # No verified candidate: derive a typed no-call/defer decision.
        mode = "no_call"
        if state.goal is not None and state.goal.missing() or state.pending:
            mode = "need_slot"
        elif any(v == "missing" for v in state.availability.values()):
            mode = "need_method"
        elif str(predicted_mode) in ("need_slot", "need_method"):
            mode = str(predicted_mode)
        verdict = self._verify(state, text, [], mode, offered)
        if not verdict.ok and mode != "no_call":
            # A contract reject (e.g. clarify without proof) degrades to
            # no-call rather than blocking the user turn.
            self._log({"kind": "downgrade_%s:%s" % (
                mode, ",".join(verdict.issues))})
            mode = "no_call"
            verdict = self._verify(state, text, [], mode, offered)
        if mode == "need_slot":
            if state.clarify_budget_exhausted():
                self._log({"kind": "clarify_budget_downgrade"})
                mode = "no_call"
                verdict = self._verify(state, text, [], mode, offered)
            else:
                state.record_clarify(self._message(state, mode))
        return ControllerDecision(
            mode, [], verdict,
            message=self._message(state, mode),
            interventions=list(self.interventions[-2:]))

    def execute_chain(self, state: DialogueState, text: str, offered,
                      provider: Callable[[DialogueState, int], Any],
                      execute: Callable[[dict], Any],
                      max_steps: Optional[int] = None) -> list[dict]:
        """Plan/verify/execute up to ``max_steps`` calls, updating state.

        ``provider(state, step)`` may return a list of candidate calls or
        ``None``.  An execution error is recorded in the ledger and stops the
        chain so the next turn can repair it instead of blessing bad state.
        """
        steps = max_steps or self.max_steps
        executed: list[dict] = []
        for step in range(steps):
            try:
                candidate = provider(state, step)
            except Exception as exc:
                self._log({"kind": "provider_error:%s" %
                           type(exc).__name__})
                break
            candidate = self._normalize(candidate)
            decision = self.plan_turn(
                state, text,
                offered, candidate_calls=candidate,
                predicted_mode="call" if candidate else "",
                observe=(step == 0))
            if decision.mode != "call" or not decision.calls:
                break
            state.set_plan_cursor([
                {"name": n, "args": a} for n, a in decision.calls])
            for name, args in decision.calls:
                state.pop_plan_step()
                call = {"name": name, "args": args}
                result = execute(call)
                state.record_call(name, args, result)
                executed.append({"call": call, "result": result})
                text_result = str(result).lower()
                if text_result.startswith("error") or "not found" in text_result:
                    self._log({"kind": "execution_error:%s" % name})
                    return executed
            if len(executed) >= steps:
                break
        return executed
