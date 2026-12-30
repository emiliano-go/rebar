"""The BFCL runner's multi-turn agent: schema resolver first, then the deterministic planner."""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import os

from bfcl_mt_agent import Call, MultiTurnAgent, TurnState


class MTDefaultAgent(MultiTurnAgent):
    """Default entry point used by the BFCL runner and dev evaluator."""

    def turn(self, user_text, injected=False):
        # Schema resolver is the default path; set REBAR_MT_SCHEMA_RESOLVER=0
        # for the legacy planner in A/B and regression runs.
        if os.environ.get("REBAR_MT_SCHEMA_RESOLVER", "1").strip() != "0" \
                and not injected:
            try:
                plan_turn = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.mt_schema_resolver', 'plan_turn')
                plan = plan_turn(self, str(user_text or ""))
            except Exception:
                _fell_back()
                plan = None
            if plan:
                return _execute_schema_plan(self, str(user_text or ""), plan)
        return MultiTurnAgent.turn(self, user_text, injected)


def _execute_schema_plan(agent, user_text, calls):
    """Execute a high-confidence schema plan through the production path."""
    DialogueState = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.dialogue_state', 'DialogueState')
    agent.turn_no += 1
    agent.turn_text = user_text
    try:
        agent.dialogue_state.observe_user(user_text)
    except Exception:
        _fell_back()
        pass
    try:
        _dialogue_update = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.mt_dialogue', 'update')
        _dialogue_update(agent, user_text)
    except Exception:
        _fell_back()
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
            _fell_back()
            continue
    steps = [rendered] if rendered else []
    state.steps = steps
    state.pending_after = list(agent.pending)
    try:
        agent._refresh_state(state)
    except Exception:
        _fell_back()
        pass
    agent.states.append(state)
    return steps

