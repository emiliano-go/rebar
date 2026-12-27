"""New default BFCL multi-turn agent.

This path deliberately does not call the legacy phrase/heuristic planner.
Each turn is: typed ledger update -> schema-conditioned decoder -> controller
guardrails -> execute -> ledger update.  The legacy agent remains importable
only for local A/B while the new default is being validated.
"""
from __future__ import annotations

import os

from bfcl_mt_agent import Call, MultiTurnAgent, TurnState


DEFAULT_CKPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "mt_state_planner", "mt_state_planner_balanced768.pt")


def _configure_planner() -> None:
    if not os.environ.get("REBAR_MT_STATE_PLANNER_CKPT"):
        if os.path.isfile(DEFAULT_CKPT):
            os.environ["REBAR_MT_STATE_PLANNER_CKPT"] = DEFAULT_CKPT
    os.environ.setdefault("REBAR_MT_STATE_MAX_LEN", "768")


def _learned_planner_abstains(agent: "MTDefaultAgent", text: str) -> bool:
    """True when the state planner has no call proposal for this turn.

    The learned head is the primary path; an abstention falls back to the
    deterministic planner so a low-confidence head cannot turn a turn into an
    empty response.  A planner with calls is always left to the learned path.
    """
    try:
        _configure_planner()
        from organ.mt_plan import get_mt_state_planner, specs_from_catalogue
        organ = get_mt_state_planner()
        if not organ.available():
            return True
        pred = organ.plan(
            agent._mt_query(text), specs_from_catalogue(agent.catalogue))
        return not bool(pred.get("calls"))
    except Exception:
        return True


def default_turn(agent: "MTDefaultAgent", user_text, injected=False):
    """One turn of the new default typed pipeline (no legacy planner)."""
    text = str(user_text or "")
    if (injected and not text.strip() and agent.states):
        text = str(getattr(agent.states[-1], "text", "") or "")
    if os.environ.get("REBAR_MT_LEGACY_FALLBACK", "1").strip() != "0":
        if _learned_planner_abstains(agent, text):
            return MultiTurnAgent.turn(agent, user_text, injected)
    agent.turn_no += 1
    agent.turn_text = text
    try:
        agent.dialogue_state.observe_user(text)
    except Exception:
        pass
    agent.turn_literals = []
    agent.turn_entities = []
    agent.trace = []
    agent.last_message = ""
    try:
        from organ.mt_dialogue import update as _dialogue_update
        _dialogue_update(agent, text)
    except Exception:
        pass
    state = TurnState(turn=agent.turn_no, text=text)
    agent.state = state
    agent.prev_state = getattr(agent, "state", state)

    probe = None

    calls = []
    if os.environ.get("REBAR_MT_PIPELINE", "0").strip() == "1":
        try:
            _configure_planner()
            from organ.mt_plan import specs_from_catalogue
            if os.environ.get("REBAR_MT_MODE_PIPELINE", "0").strip() == "1":
                from organ.mt_mode_pipeline import get_mode_pipeline
                organ = get_mode_pipeline()
            else:
                from organ.mt_pipeline import get_mt_pipeline
                organ = get_mt_pipeline()
            if organ.available():
                graph = organ.plan(
                    agent._mt_query(text),
                    specs_from_catalogue(agent.catalogue))
                for name in list(graph.get("calls") or []):
                    method = agent.method(name)
                    if method is None:
                        continue
                    try:
                        from organ.mt_arg_bind import bind_args
                        args = bind_args(method, text, {})
                    except Exception:
                        args = {}
                    try:
                        state_args = agent._state_bind_args(method, {}) or {}
                    except Exception:
                        state_args = {}
                    for k, v in state_args.items():
                        if k in method.properties:
                            args.setdefault(k, v)
                    args = {k: v for k, v in args.items()
                            if k in method.properties}
                    calls.append(Call(name, args))
        except Exception:
            calls = []
    if not calls:
        try:
            _configure_planner()
            from organ.mt_plan import (get_mt_state_planner,
                                       specs_from_catalogue)
            organ = get_mt_state_planner()
            if organ.available():
                query = agent._mt_query(text)
                pred = organ.plan(query, specs_from_catalogue(agent.catalogue))
                if str(pred.get("mode") or "") == "call":
                    for raw in list(pred.get("calls") or []):
                        if not isinstance(raw, dict) or len(raw) != 1:
                            continue
                        name, args = next(iter(raw.items()))
                        method = agent.method(name)
                        if method is None:
                            continue
                        existing = dict(args or {})
                        try:
                            from organ.mt_arg_bind import bind_args
                            args = bind_args(method, text, existing)
                        except Exception:
                            args = existing
                        try:
                            state_args = agent._state_bind_args(
                                method, existing) or {}
                        except Exception:
                            state_args = {}
                        for k, v in state_args.items():
                            if k in method.properties:
                                args.setdefault(k, v)
                        args = {k: v for k, v in args.items()
                                if k in method.properties}
                        calls.append(Call(name, args))
        except Exception:
            calls = []

    if not calls and os.environ.get(
            "REBAR_MT_EMPTY_PIPELINE", "0").strip() == "1":
        try:
            _configure_planner()
            from organ.mt_pipeline import get_mt_pipeline
            from organ.mt_plan import specs_from_catalogue
            organ = get_mt_pipeline()
            if organ.available():
                graph = organ.plan(
                    agent._mt_query(text),
                    specs_from_catalogue(agent.catalogue))
                for name in list(graph.get("calls") or []):
                    method = agent.method(name)
                    if method is None:
                        continue
                    try:
                        from organ.mt_arg_bind import bind_args
                        args = bind_args(method, text, {})
                    except Exception:
                        args = {}
                    try:
                        state_args = agent._state_bind_args(method, {}) or {}
                    except Exception:
                        state_args = {}
                    for k, v in state_args.items():
                        if k in method.properties:
                            args.setdefault(k, v)
                    args = {k: v for k, v in args.items()
                            if k in method.properties}
                    calls.append(Call(name, args))
        except Exception:
            pass
    if probe is None and calls:
        try:
            from organ.mt_probe import discover as _discover_probe
            probe = _discover_probe(agent, text)
        except Exception:
            probe = None
    if calls and os.environ.get("REBAR_MT_VALUE_INVENTORY", "1").strip() != "0":
        try:
            from collections import Counter
            from organ.mt_value_inventory import resolve_calls_args
            methods = [agent.method(c.name) for c in calls]
            if all(m is not None for m in methods):
                resolved = resolve_calls_args(methods, text)
                counts = Counter(c.name for c in calls)
                for call, args in zip(calls, resolved):
                    for k, v in args.items():
                        if (k not in call.args or call.args.get(k) in
                                (None, "", [], {}) or counts[call.name] > 1):
                            call.args[k] = v
        except Exception:
            pass
    if calls:
        try:
            calls = agent._mt_controller_filter(text, calls)
        except Exception:
            pass
    if probe:
        try:
            from organ.mt_probe import resolve_calls as _resolve_probe
            calls = _resolve_probe(agent, text, calls, probe)
        except Exception:
            pass
    try:
        from organ.mt_file_loop import plan as _file_loop_plan
        calls = _file_loop_plan(agent, text, calls)
    except Exception:
        pass

    steps = []
    executed = []
    rendered = []
    for call in calls:
        try:
            call = agent._resolve_call(call, executed)
            text_call = call.render()
            if text_call in rendered:
                continue
            result = agent.env.execute([text_call])[0]
            executed.append(result)
            rendered.append(text_call)
            agent._note_execution(call, result)
            agent.last_calls = [call]
        except Exception:
            continue
    if rendered:
        steps = [rendered]

    state.steps = steps
    state.pending_after = list(agent.pending)
    try:
        agent._refresh_state(state)
    except Exception:
        pass
    agent.states.append(state)
    return steps


class MTDefaultAgent(MultiTurnAgent):
    """Default entry point used by the BFCL runner and dev evaluator."""

    def turn(self, user_text, injected=False):
        # Schema resolver is the default path; set REBAR_MT_SCHEMA_RESOLVER=0
        # for the legacy planner in A/B and regression runs.
        if os.environ.get("REBAR_MT_SCHEMA_RESOLVER", "1").strip() != "0" \
                and not injected:
            try:
                from organ.mt_schema_resolver import plan_turn
                plan = plan_turn(self, str(user_text or ""))
            except Exception:
                plan = None
            if plan:
                return _execute_schema_plan(self, str(user_text or ""), plan)
        if os.environ.get("REBAR_MT_TYPED_DEFAULT", "0").strip() == "1":
            return default_turn(self, user_text, injected)
        return MultiTurnAgent.turn(self, user_text, injected)


def _execute_schema_plan(agent, user_text, calls):
    """Execute a high-confidence schema plan through the production path."""
    from organ.dialogue_state import DialogueState  # noqa: F401
    agent.turn_no += 1
    agent.turn_text = user_text
    try:
        agent.dialogue_state.observe_user(user_text)
    except Exception:
        pass
    try:
        from organ.mt_dialogue import update as _dialogue_update
        _dialogue_update(agent, user_text)
    except Exception:
        pass
    state = TurnState(turn=agent.turn_no, text=user_text)
    agent.state = state
    agent.prev_state = getattr(agent, "state", state)
    executed = []
    rendered = []
    for call in calls:
        try:
            call = agent._resolve_call(call, executed)
            text_call = call.render()
            if text_call in rendered:
                continue
            result = agent.env.execute([text_call])[0]
            executed.append(result)
            rendered.append(text_call)
            agent._note_execution(call, result)
            agent.last_calls = [call]
        except Exception:
            continue
    steps = [rendered] if rendered else []
    state.steps = steps
    state.pending_after = list(agent.pending)
    try:
        agent._refresh_state(state)
    except Exception:
        pass
    agent.states.append(state)
    return steps

