"""State-aware multi-turn gate and OODA controller.

This implements the state side of the StateAlign/OODA-Tool findings in the
runtime shape REBAR already has:

* :func:`compile_state` turns an agent's live turn state into a typed
  snapshot (offered tools, pending requests, missing slots, previous result);
* :func:`classify` and :func:`gate_calls` decide between execute / ask /
  retrieve / decline before a call is executed;
* :class:`OODAController` exposes the Observe -> Orient -> Decide -> Act
  cycle as a small pure object so the MT agent and tests share one contract;
* :func:`contrastive_examples` builds the execute/ask/retrieve/decline
  contrast set used to test or train the state gate.

Nothing here reads benchmark rows or invents a tool: every decision is a
function of the snapshot and the offered catalogue.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

MODES = ("execute", "ask", "retrieve", "decline")


@dataclass(frozen=True)
class StateSnapshot:
    """A typed, immutable view of one turn's task state."""

    turn: int = 0
    text: str = ""
    cwd: str = ""
    open_files: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    pending_method: str = ""
    last_method: str = ""
    last_result: str = ""
    available: tuple[str, ...] = ()
    missing: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def lines(self) -> list[str]:
        out = []
        if self.cwd:
            out.append("cwd=" + self.cwd)
        if self.open_files:
            out.append("open=" + ",".join(self.open_files[:5]))
        if self.pending:
            out.append("pending=" + str(self.pending[0])[:160])
        if self.pending_method:
            out.append("pending_method=" + self.pending_method)
        if self.last_method:
            out.append("last_method=" + self.last_method)
        if self.last_result:
            out.append("last_result=" + self.last_result[:160])
        return out


@dataclass(frozen=True)
class StateDecision:
    mode: str
    calls: tuple[dict[str, Any], ...] = ()
    missing: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()


def _method_name(method: Any) -> str:
    if isinstance(method, Mapping):
        return str(method.get("name") or "")
    return str(getattr(method, "name", "") or "")


def _method_required(method: Any) -> tuple[str, ...]:
    if isinstance(method, Mapping):
        params = method.get("parameters") or {}
        return tuple(params.get("required") or method.get("required") or ())
    return tuple(getattr(method, "required", ()) or ())


def _method_properties(method: Any) -> dict:
    if isinstance(method, Mapping):
        params = method.get("parameters") or {}
        return dict(params.get("properties") or method.get("properties") or {})
    return dict(getattr(method, "properties", {}) or {})


def _catalogue_map(catalogue: Any) -> dict[str, Any]:
    if isinstance(catalogue, Mapping):
        return dict(catalogue)
    return {}


def _normalise_call(raw: Any) -> tuple[str, dict]:
    if isinstance(raw, Mapping):
        if "name" in raw:
            name = str(raw.get("name") or "")
            args = raw.get("args") or raw.get("arguments") or {}
        elif len(raw) == 1:
            name, args = next(iter(raw.items()))
            name = str(name)
        else:
            return "", {}
        return name, dict(args or {}) if isinstance(args, Mapping) else {}
    name = str(getattr(raw, "name", "") or "")
    args = getattr(raw, "args", None) or {}
    return name, dict(args) if isinstance(args, Mapping) else {}


def compile_state(agent: Any) -> StateSnapshot:
    """Compile an agent (or a plain state mapping) into a StateSnapshot."""
    if isinstance(agent, Mapping):
        return StateSnapshot(
            turn=int(agent.get("turn") or agent.get("turn_no") or 0),
            text=str(agent.get("text") or ""),
            cwd=str(agent.get("cwd") or ""),
            open_files=tuple(agent.get("open_files") or ()),
            pending=tuple(str(p) for p in (agent.get("pending") or ())),
            pending_method=str(agent.get("pending_method") or ""),
            last_method=str(agent.get("last_method") or ""),
            last_result=str(agent.get("last_result") or ""),
            available=tuple(sorted(str(n) for n in (
                agent.get("available") or agent.get("catalogue") or {}))),
            missing=dict(agent.get("missing") or {}),
        )
    state = getattr(agent, "state", None)
    catalogue = getattr(agent, "catalogue", None) or {}
    last = getattr(state, "last_result", {}) or {}
    last_result = last.get("result") if isinstance(last, Mapping) else None
    pending = []
    for item in getattr(agent, "pending", ()) or ():
        pending.append(str(getattr(item, "text", item)))
    open_files = getattr(state, "open_files", ()) or ()
    missing = getattr(state, "missing", {}) or {}
    return StateSnapshot(
        turn=int(getattr(agent, "turn_no", 0) or 0),
        text=str(getattr(state, "text", "") or getattr(agent, "turn_text", "")),
        cwd=str(getattr(state, "cwd", "") or ""),
        open_files=tuple(str(x) for x in open_files),
        pending=tuple(pending),
        pending_method=str(getattr(state, "pending_method", "") or ""),
        last_method=str((last or {}).get("method") or "") if isinstance(last, Mapping) else "",
        last_result="" if last_result is None else str(last_result),
        available=tuple(sorted(str(n) for n in catalogue)),
        missing={str(k): tuple(v or ()) for k, v in missing.items()},
    )


def _catalogue_has(catalogue: Mapping[str, Any], name: str,
                   available: Iterable[str]) -> Any:
    if name in catalogue:
        return catalogue[name]
    if name in set(available or ()):
        return {"name": name}
    return None


def classify(state: StateSnapshot, calls: Iterable[Any] | None = None,
             catalogue: Any = None) -> StateDecision:
    """Execute/ask/retrieve/decline decision for the next action."""
    cat = _catalogue_map(catalogue)
    available = set(state.available) | set(cat)
    raw_calls = list(calls or ())
    if raw_calls:
        accepted: list[dict[str, Any]] = []
        missing: dict[str, tuple[str, ...]] = {}
        reasons: list[str] = []
        for raw in raw_calls:
            name, args = _normalise_call(raw)
            if not name:
                reasons.append("malformed_call")
                continue
            method = _catalogue_has(cat, name, available)
            if method is None:
                reasons.append("unknown_tool:%s" % name)
                continue
            required = _method_required(method)
            props = _method_properties(method)
            vals = {k: v for k, v in args.items()
                    if not props or k in props}
            lost = tuple(p for p in required
                         if p not in vals or vals[p] in (None, ""))
            if lost:
                missing[name] = lost
                continue
            accepted.append({name: vals})
        if reasons:
            mode = "decline" if not accepted else "ask"
            return StateDecision(mode, tuple(accepted), missing,
                                 tuple(reasons))
        if missing:
            return StateDecision("ask", tuple(accepted), missing,
                                 ("missing_required",))
        return StateDecision("execute", tuple(accepted), {}, ("ready",))
    if state.pending:
        return StateDecision("retrieve", (), {},
                             ("pending_request",))
    if state.last_result:
        return StateDecision("retrieve", (), {},
                             ("awaiting_followup",))
    if not available:
        return StateDecision("decline", (), (), ("no_tools",))
    return StateDecision("ask", (), {}, ("no_action",))


def gate_calls(state: StateSnapshot, calls: Iterable[Any],
               catalogue: Any = None) -> list[dict[str, Any]]:
    """Keep only calls that are executable in this state."""
    decision = classify(state, calls, catalogue)
    return list(decision.calls) if decision.mode == "execute" else []


@dataclass(frozen=True)
class OODAResult:
    state: StateSnapshot
    orient: tuple[str, ...]
    decision: StateDecision


class OODAController:
    """Observe -> Orient -> Decide -> Act over the typed turn state."""

    def observe(self, agent: Any) -> StateSnapshot:
        return compile_state(agent)

    def orient(self, state: StateSnapshot) -> tuple[str, ...]:
        needs = []
        if state.missing:
            needs.append("missing_arguments")
        if state.pending:
            needs.append("pending_work")
        if state.last_result:
            needs.append("previous_result")
        if not state.available:
            needs.append("no_catalogue")
        if state.open_files:
            needs.append("open_files")
        return tuple(needs)

    def decide(self, state: StateSnapshot, proposals: Iterable[Any] | None = None,
               catalogue: Any = None) -> StateDecision:
        return classify(state, proposals, catalogue)

    def step(self, agent: Any, proposals: Iterable[Any] | None = None,
             catalogue: Any = None) -> OODAResult:
        state = self.observe(agent)
        return OODAResult(state=state, orient=self.orient(state),
                          decision=self.decide(state, proposals, catalogue))


def contrastive_examples(catalogue: Mapping[str, Any] | None = None
                         ) -> list[dict[str, Any]]:
    """Four-way state/action contrast set for training or regression tests."""
    cat = _catalogue_map(catalogue)
    if not cat:
        cat = {
            "write_file": {
                "name": "write_file",
                "parameters": {
                    "type": "dict",
                    "properties": {"path": {"type": "string"},
                                   "body": {"type": "string"}},
                    "required": ["path", "body"],
                },
            },
            "read_file": {
                "name": "read_file",
                "parameters": {
                    "type": "dict",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    names = sorted(cat)
    first = names[0]
    required = _method_required(cat[first])
    empty = StateSnapshot(available=tuple(names))
    pending = StateSnapshot(available=tuple(names), pending=("finish the report",),
                            pending_method=first)
    examples = [
        {"state": empty, "calls": [{first: {p: "value" for p in required}}],
         "label": "execute"},
        {"state": empty, "calls": [{first: {}}], "label": "ask"},
        {"state": pending, "calls": [], "label": "retrieve"},
        {"state": empty, "calls": [{"missing_tool": {}}], "label": "decline"},
    ]
    for example in examples:
        decision = classify(example["state"], example["calls"], cat)
        example["mode"] = decision.mode
        example["valid"] = decision.mode == example["label"]
    return examples
