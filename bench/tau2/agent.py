"""A tau2 half-duplex agent whose policy decisions are made by Rebar.

The agent is the benchmark's own participant interface
(``HalfDuplexAgent.generate_next_message``) with Rebar behind it:

  * a user turn is planned by :class:`~bench.tau2.engine.RebarEngine` - route a
    tool, bind its declared arguments, ask for what is missing;
  * a tool result is appended to the conversation ledger, and the ledger is
    what repairs the next call's arguments (an id printed by an earlier call
    is available to a later one without the user repeating it);
  * a text reply is composed from the policy and the ledger, never from the
    task's evaluation criteria.

Nothing in this file reads ``task.evaluation_criteria``; the task object is
accepted only because tau2's factory passes it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as dc_field

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from engine import Plan, get_engine


@dataclass
class RebarAgentState:
    """Conversation, observations and calls for one episode."""

    messages: list = dc_field(default_factory=list)
    ledger: list = dc_field(default_factory=list)
    calls: list = dc_field(default_factory=list)
    pending: dict | None = None
    done: dict = dc_field(default_factory=dict)
    values: dict = dc_field(default_factory=dict)
    request: str = ""
    request_log: list = dc_field(default_factory=list)

    def add(self, msg: Message) -> None:
        self.messages.append(msg)


def _short(value, limit: int = 220) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit - 1] + "…"


class RebarAgent(HalfDuplexAgent[RebarAgentState]):
    """Half-duplex tau2 agent backed by the Rebar engine."""

    def __init__(self, tools, domain_policy: str, llm=None, llm_args=None,
                 task=None, workdir: str | None = None, **kwargs):
        super().__init__(tools=tools, domain_policy=domain_policy)
        import tempfile

        self.task = task
        self.domain = (task and getattr(task, "domain", None)) or ""
        self.workdir = workdir or tempfile.mkdtemp(prefix="rebar_tau2_")
        self.engine = get_engine(self.domain or "tau2", tools, self.workdir)
        self._turn = 0

    # -- tau2 participant API ---------------------------------------------
    def get_init_state(self, message_history: list[Message] | None = None):
        state = RebarAgentState()
        for msg in message_history or []:
            state.add(msg)
        return state

    def generate_next_message(self, message: ValidAgentInputMessage,
                              state: RebarAgentState):
        if isinstance(message, MultiToolMessage):
            for tm in message.tool_messages:
                self._observe(tm, state)
        elif isinstance(message, ToolMessage):
            self._observe(message, state)
        else:
            state.add(message)
            if isinstance(message, UserMessage) and message.content:
                state.request = message.content
                state.request_log.append(message.content)
        self._turn += 1
        assistant = self._decide(state)
        state.add(assistant)
        return assistant, state

    # -- internals ---------------------------------------------------------
    def _observe(self, tm: ToolMessage, state: RebarAgentState) -> None:
        state.add(tm)
        call = state.pending or {}
        state.pending = None
        content = tm.content or ""
        error = bool(getattr(tm, "error", False))
        state.ledger.append({
            "tool": call.get("tool") or "",
            "args": call.get("args") or {},
            "content": content,
            "error": error,
        })
        if not error:
            self._remember(content, state)

    @staticmethod
    def _remember(content: str, state: RebarAgentState) -> None:
        """Record every scalar a tool result printed under its own key.

        This is a value memory, not an answer table: only values the
        environment itself returned are kept, keyed by the name the
        environment used for them, so a later call can fill ``reservation_id``
        with the reservation id this conversation already saw.
        """
        try:
            data = json.loads(content) if isinstance(content, str) else content
        except ValueError:
            return

        def walk(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    if isinstance(v, (dict, list)):
                        walk(v)
                    elif v is not None and not isinstance(v, bool):
                        state.values.setdefault(str(k), []).append(v)
            elif isinstance(node, list):
                for v in node[:20]:
                    walk(v)

        walk(data)

    def _fill_from_memory(self, call, state: RebarAgentState) -> None:
        """Bind a missing required argument from values already observed."""
        if not call.missing:
            return
        still = []
        for arg in call.missing:
            pool = state.values.get(arg) or []
            if not pool:
                # Same value under the parameter's own anchor spelling
                # (the environment may print "id" where the schema says
                # "reservation_id").
                parts = [p for p in arg.split("_") if p]
                for key, vals in state.values.items():
                    kp = [p for p in str(key).lower().split("_") if p]
                    if kp and parts and kp[-1] == parts[-1] and len(kp) <= len(parts):
                        pool = pool + vals
            seen = []
            for v in pool:
                if v not in seen:
                    seen.append(v)
            if len(seen) == 1:
                call.args[arg] = seen[0]
            else:
                still.append(arg)
        call.missing = still

    def _decide(self, state: RebarAgentState) -> AssistantMessage:
        last = state.messages[-1] if state.messages else None
        if isinstance(last, ToolMessage):
            return self._after_tool(last, state)
        return self._plan_turn(state.request, state)

    def _after_tool(self, tm: ToolMessage, state: RebarAgentState) -> AssistantMessage:
        """What to do once a call came back.

        Baseline: report the observation and stop. A successful call is
        summarized; a failed one is explained so the user can correct it.
        """
        obs = state.ledger[-1] if state.ledger else {}
        sig = self._signature(obs.get("tool") or "", obs.get("args") or {})
        if obs.get("error"):
            return AssistantMessage.text(
                "I could not complete %s: %s. Could you check the details?"
                % (obs.get("tool") or "that", _short(tm.content, 160)))
        state.done[sig] = tm.content or ""
        return AssistantMessage.text(
            "%s finished. %s" % (obs.get("tool") or "The request",
                                _short(tm.content)))

    def _plan_turn(self, request: str, state: RebarAgentState) -> AssistantMessage:
        plan: Plan = self.engine.plan(request, self._context_text(state))
        call = plan.call
        if call is None:
            return AssistantMessage.text(self._no_call_reply(plan, state))
        self._fill_from_memory(call, state)
        if call.missing:
            return AssistantMessage.text(
                self._missing_reply(call, state))
        sig = self._signature(call.tool, call.args)
        if sig in state.done:
            # The same call was already executed in this episode. The user
            # repeating a sentence is not a request to do it twice, and the
            # tau2 database is stateful: a second write changes state twice.
            return AssistantMessage.text(
                "That is already done: %s. %s" % (
                    call.tool.replace("_", " "),
                    _short(state.done[sig], 180)))
        state.calls.append({"tool": call.tool, "args": dict(call.args)})
        state.pending = {"tool": call.tool, "args": dict(call.args)}
        return AssistantMessage.text(
            content=None,
            tool_calls=[ToolCall(id="call_%d" % len(state.calls),
                                 name=call.tool, arguments=call.args)])

    @staticmethod
    def _signature(tool: str, args: dict) -> str:
        return "%s(%s)" % (tool, json.dumps(args, sort_keys=True, default=str))

    def _context_text(self, state: RebarAgentState) -> str:
        """Observations this conversation already made, for binding only.

        Only values are useful here (ids, names, dates the tools printed), so
        the last few results are kept and older ones fall away.  Errors are
        skipped: an error message names what failed, not a value to reuse.
        """
        lines = []
        for obs in state.ledger[-4:]:
            if obs.get("error"):
                continue
            lines.append("[%s result] %s" % (obs.get("tool") or "tool",
                                             _short(obs.get("content") or "", 500)))
        return "\n".join(lines)

    def _no_call_reply(self, plan: Plan, state: RebarAgentState) -> str:
        if plan.routed:
            return ("I found %s but could not read the details I need from "
                    "that. Could you rephrase what you want done?"
                    % plan.routed.replace("_", " "))
        return ("I can help with reservations, flights, users and policies. "
                "What would you like me to do?")

    def _missing_reply(self, call, state: RebarAgentState) -> str:
        fn = self.engine.schemas[call.tool]
        props = (fn.get("parameters") or {}).get("properties") or {}
        wanted = []
        for arg in call.missing[:3]:
            desc = (props.get(arg) or {}).get("description") or ""
            wanted.append("%s%s" % (arg.replace("_", " "),
                                    " (%s)" % _short(desc, 70) if desc else ""))
        return ("To %s I still need: %s."
                % (call.tool.replace("_", " "), "; ".join(wanted)))


def create_rebar_agent(tools, domain_policy, llm=None, llm_args=None,
                       task=None, **kwargs):
    """Factory registered with tau2's registry under ``rebar_agent``."""
    return RebarAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                      llm_args=llm_args, task=task, **kwargs)
