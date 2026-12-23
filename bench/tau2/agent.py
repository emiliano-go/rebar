"""A tau2 half-duplex agent whose policy decisions are made by Rebar.

The agent is the benchmark's own participant interface
(``HalfDuplexAgent.generate_next_message``) with Rebar behind it:

  * a user turn is planned by :class:`~bench.tau2.engine.RebarEngine` - route a
    tool, bind its declared arguments, ask for what is missing;
  * a tool result is appended to the conversation ledger, and the ledger is
    what repairs the next call's arguments (an id printed by an earlier call
    is available to a later one without the user repeating it);
  * a read that was planning toward a write is followed through: the goal
    request is re-planned with the observation in scope, so a lookup does not
    end the episode before the change the user asked for;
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
    goal: str = ""
    asked: list = dc_field(default_factory=list)
    repeats: int = 0
    await_identity: tuple | None = None
    failed: dict = dc_field(default_factory=dict)

    def add(self, msg: Message) -> None:
        self.messages.append(msg)


def _short(value, limit: int = 220) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit - 1] + "…"


#: Keys a tool result uses to carry the human-readable outcome.  When one is
#: present it is the summary; the remaining fields are the values the user
#: may need to hear (ids, totals, status).
_SAID = ("message", "error", "detail", "reason", "status", "summary")


class RebarAgent(HalfDuplexAgent[RebarAgentState]):
    """Half-duplex tau2 agent backed by the Rebar engine."""

    def __init__(self, tools, domain_policy: str, llm=None, llm_args=None,
                 task=None, workdir: str | None = None, **kwargs):
        super().__init__(tools=tools, domain_policy=domain_policy)
        import tempfile

        self.task = task
        self.domain = (task and getattr(task, "domain", None)) or ""
        self.workdir = workdir or tempfile.mkdtemp(prefix="rebar_tau2_")
        self.engine = get_engine(self.domain or "tau2", tools, self.workdir,
                                 policy=domain_policy)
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
                prev = state.request
                state.request = message.content
                state.repeats = (state.repeats + 1
                                 if prev and _same(prev, message.content) else 0)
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
        if error and call.get("tool"):
            state.failed[call["tool"]] = state.failed.get(call["tool"], 0) + 1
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

    @staticmethod
    def _fill_from_memory(call, state: RebarAgentState) -> None:
        """Bind a missing required argument from values already observed."""
        if not call.missing:
            return
        still = []
        for arg in call.missing:
            pool = list(state.values.get(arg) or [])
            if not pool:
                # Same value under the parameter's own anchor spelling
                # (the environment may print "id" where the schema says
                # "reservation_id").
                parts = [p for p in arg.split("_") if p]
                for key, vals in state.values.items():
                    kp = [p for p in str(key).lower().split("_") if p]
                    if kp and parts and kp[-1] == parts[-1] \
                            and len(kp) <= len(parts):
                        pool.extend(vals)
            seen = []
            for v in pool:
                if v not in seen:
                    seen.append(v)
            if len(seen) == 1:
                call.args[arg] = seen[0]
            else:
                still.append(arg)
        call.missing = still

    def _restricted(self, tool: str) -> bool:
        """A tool whose own description says it needs an explicit request."""
        desc = str((self.engine.schemas.get(tool) or {}).get("description")
                   or "").lower()
        return "only" in desc and any(
            w in desc for w in ("if the user", "explicitly", "do not use",
                                "must ask"))

    def _allowed(self, tool: str, request: str) -> bool:
        """Whether a restricted tool's precondition is met by the request.

        The tool's own contract is the test ("Only transfer if the user
        explicitly asks for a human agent"): a restricted tool is called only
        when the request shares a content word with its name.  Nothing about
        a particular domain is encoded - the restriction and the vocabulary
        both come from the offered tool.
        """
        if not self._restricted(tool):
            return True
        asked = set(re.findall(r"[a-z]+", (request or "").lower()))
        owned = set(re.findall(r"[a-z]+", tool.lower())) - {"to", "the", "a"}
        return bool(asked & owned)

    def _is_read(self, tool: str) -> bool:
        spec = self.engine.specs.get(tool) or {}
        verbs = set((spec.get("verbs") or {}).keys())
        return verbs == {"query"}

    def _decide(self, state: RebarAgentState) -> AssistantMessage:
        last = state.messages[-1] if state.messages else None
        if isinstance(last, ToolMessage):
            return self._after_tool(last, state)
        return self._plan_turn(state.request, state)

    def _after_tool(self, tm: ToolMessage,
                    state: RebarAgentState) -> AssistantMessage:
        """What to do once a call came back.

        A failed call is explained. A successful READ is followed through
        when the standing goal also asks for a change: the goal is planned
        again with the observation in scope and, if that yields a different
        complete call, it is made. Otherwise the result is summarized.
        """
        obs = state.ledger[-1] if state.ledger else {}
        sig = self._signature(obs.get("tool") or "", obs.get("args") or {})
        if obs.get("error"):
            alt = self._retry_alternative(obs, state)
            if alt is not None:
                return alt
            return AssistantMessage.text(self._error_reply(obs))
        state.done[sig] = tm.content or ""
        goal = state.goal or state.request
        if self._is_read(obs.get("tool") or "") and goal:
            plan = self.engine.plan(goal, self._context_text(state))
            call = plan.call
            if call is not None and call.tool != obs.get("tool"):
                self._fill_from_memory(call, state)
                next_sig = self._signature(call.tool, call.args)
                if not call.missing and next_sig not in state.done:
                    return self._emit(call, state)
        return AssistantMessage.text(self._summary(obs))

    #: Parameter names that identify the person the agent is serving.  A
    #: domain that declares one of these on a read tool can be asked for it.
    IDENTITY_PARAMS = ("user_id", "customer_id", "account_id", "caller_id")

    def _identity_tool(self):
        for name in sorted(self.engine.schemas):
            if not self._is_read(name):
                continue
            props = ((self.engine.schemas[name].get("parameters") or {})
                     .get("properties") or {})
            for p in self.IDENTITY_PARAMS:
                if p in props:
                    return name, p
        return None

    def _resolve_identity(self, request: str, state: RebarAgentState,
                          context: str) -> AssistantMessage | None:
        """Run the identity lookup the agent asked the user to unblock.

        The user was asked for the principal id; if this turn contains one,
        the identity read is bound and called (it is a READ, so it cannot
        change state), and its result feeds the follow-through re-plan.
        """
        tool, param = state.await_identity
        call = self.engine.bind(tool, request, context)
        if call.missing:
            return None
        state.await_identity = None
        return self._emit(call, state)

    def _identity_probe(self, state: RebarAgentState, request: str = ""):
        """Ask for the principal id when the conversation has no identifiers.

        A customer-service agent cannot act on an account it has not
        identified, and the person is the one who knows their own id.
        """
        if state.await_identity is not None:
            return None
        if any(k in state.values for k in self.IDENTITY_PARAMS):
            return None
        found = self._identity_tool()
        if found is None:
            return None
        tool, param = found
        state.await_identity = (tool, param)
        state.goal = state.goal or request
        return AssistantMessage.text(
            "Could you give me your %s so I can look up your account?"
            % param.replace("_", " "))

    def _helper_for_missing(self, call,
                            state: RebarAgentState) -> AssistantMessage | None:
        """Call a read tool that can supply an argument the plan is missing.

        An identity argument ("user_id") is usually obtainable from another
        offered tool ("find_user_id_by_email") rather than from the user.
        A helper is only used when it is a READ, its name shares the missing
        argument's entity word, and every required argument it needs is
        already present.  Its result lands in the value memory, so the
        follow-through re-plans the original call with the argument filled.
        """
        goal = state.goal or state.request
        ctx = self._context_text(state)
        # The entity of the planned call and of its missing arguments: a
        # read tool about any of them can supply what the write lacks
        # (order details supply the item ids an exchange needs).
        entity = {w for w in call.tool.lower().split("_")}
        for arg in call.missing:
            entity |= {w for w in arg.lower().split("_")
                       if w not in ("id", "ids", "number", "no", "code")}
        entity -= {"get", "update", "cancel", "book", "modify", "exchange",
                   "send", "create", "the", "to"}
        if entity:
            for name in self.engine.shortlist_candidates(
                    goal + " " + " ".join(call.missing))[:4]:
                if name == call.tool or not self._is_read(name):
                    continue
                if not entity & set(name.split("_")):
                    continue
                helper = self.engine.bind(name, goal, ctx)
                self._fill_from_memory(helper, state)
                sig = self._signature(helper.tool, helper.args)
                if helper.missing or sig in state.done:
                    continue
                return self._emit(helper, state)
        return None

    def _alternative_for(self, blocked: str, request: str,
                         state: RebarAgentState) -> AssistantMessage | None:
        """The best other complete call for the same request."""
        ctx = self._context_text(state)
        for name in self.engine.shortlist_candidates(request)[:5]:
            if name == blocked or not self._allowed(name, request) \
                    or state.failed.get(name, 0) >= 2:
                continue
            call = self.engine.bind(name, request, ctx)
            self._fill_from_memory(call, state)
            sig = self._signature(call.tool, call.args)
            if call.missing or sig in state.done:
                continue
            return self._emit(call, state)
        return None

    def _retry_alternative(self, obs: dict,
                           state: RebarAgentState) -> AssistantMessage | None:
        """Try the next plausible tool after a failed call.

        The failure is the environment's own message, and the candidate list
        is the same catalogue-bounded shortlist every turn uses.  Nothing is
        retried that already ran, and a candidate is only called when its
        required arguments are all present.
        """
        goal = state.goal or state.request
        for name in self.engine.shortlist_candidates(goal)[:3]:
            if name == obs.get("tool") or state.failed.get(name, 0) >= 2:
                continue
            call = self.engine.bind(name, goal, self._context_text(state))
            self._fill_from_memory(call, state)
            sig = self._signature(call.tool, call.args)
            if call.missing or sig in state.done:
                continue
            return self._emit(call, state)
        return None

    def _plan_turn(self, request: str,
                   state: RebarAgentState) -> AssistantMessage:
        context = self._context_text(state)
        if state.await_identity is not None:
            probe = self._resolve_identity(request, state, context)
            if probe is not None:
                return probe
        plan: Plan = self.engine.plan(request, context)
        used = request
        if plan.call is None and self._looks_like_continuation(request,
                                                             state):
            # "EHGLP3", "yes, that one", "my email is ..." carry no request
            # of their own: they continue the previous one.  The previous
            # request is the routing text; the short answer stays in it so
            # its value is still bound.
            previous = state.request_log[-2] if len(state.request_log) > 1 \
                else ""
            if previous:
                joined = previous + "\n" + request
                plan2 = self.engine.plan(joined, context)
                if plan2.call is not None:
                    plan, used = plan2, joined
        call = plan.call
        if call is not None and not self._allowed(call.tool, used):
            # The request does not meet this tool's own stated precondition;
            # try the next plausible tool instead of taking the action.
            alt = self._alternative_for(call.tool, used, state)
            if alt is not None:
                return alt
            return AssistantMessage.text(
                "I can help with that without handing you off. What exactly "
                "do you need?")
        if call is None:
            return AssistantMessage.text(self._no_call_reply(plan, state))
        self._fill_from_memory(call, state)
        if call.missing:
            helper = self._helper_for_missing(call, state)
            if helper is not None:
                return helper
            if all(a.endswith(("_id", "_ids")) for a in call.missing):
                probe = self._identity_probe(state, used)
                if probe is not None:
                    return probe
            return AssistantMessage.text(self._missing_reply(call, state))
        if state.failed.get(call.tool, 0) >= 2:
            # Two failures of the same tool mean the argument reading is
            # wrong, not that a third attempt will differ.
            return AssistantMessage.text(
                "I can't get %s to work with what I have. Could you give me "
                "the details again?" % call.tool.replace("_", " "))
        sig = self._signature(call.tool, call.args)
        if sig in state.done:
            # The same call was already executed in this episode. The user
            # repeating a sentence is not a request to do it twice, and the
            # tau2 database is stateful: a second write changes state twice.
            return AssistantMessage.text(
                "That is already done: %s. %s" % (
                    call.tool.replace("_", " "),
                    _short(state.done[sig], 180)))
        state.goal = used
        return self._emit(call, state)

    def _emit(self, call, state: RebarAgentState) -> AssistantMessage:
        state.calls.append({"tool": call.tool, "args": dict(call.args)})
        state.pending = {"tool": call.tool, "args": dict(call.args)}
        return AssistantMessage.text(
            content=None,
            tool_calls=[ToolCall(id="call_%d" % len(state.calls),
                                 name=call.tool, arguments=call.args)])

    @staticmethod
    def _looks_like_continuation(request: str, state: RebarAgentState) -> bool:
        """A short answer to the agent's own last question, not a request."""
        if not state.request_log or len(state.request_log) < 2:
            return False
        words = re.findall(r"[A-Za-z0-9_#@.\-]+", request or "")
        return 0 < len(words) <= 8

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
        # What the user said earlier is a source of values too: an id or an
        # email stated two turns ago is still the same id.  Only the user's
        # own words are kept (the agent's questions are not facts).
        for msg in state.messages[-8:]:
            if isinstance(msg, UserMessage) and msg.content:
                lines.append("[user said] %s" % _short(msg.content, 300))
        for obs in state.ledger[-4:]:
            if obs.get("error"):
                continue
            lines.append("[%s result] %s" % (obs.get("tool") or "tool",
                                             _short(obs.get("content") or "",
                                                    500)))
        return "\n".join(lines)

    def _summary(self, obs: dict) -> str:
        """A short human sentence about what a tool just returned."""
        tool = (obs.get("tool") or "the request").replace("_", " ")
        content = obs.get("content") or ""
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            data = None
        said = ""
        if isinstance(data, dict):
            for key in _SAID:
                val = data.get(key)
                if isinstance(val, (str, int, float)) and str(val).strip():
                    said = str(val).strip()
                    break
            extras = ["%s %s" % (k.replace("_", " "), v)
                      for k, v in data.items()
                      if isinstance(v, (str, int, float))
                      and k not in _SAID and k not in (
                          "id", "owner", "tenant", "space", "acl",
                          "valid_from", "valid_to", "superseded_by",
                          "source", "pid", "timestamp")][:3]
            tail = (", ".join(extras))
        elif isinstance(data, list):
            tail = "%d result%s" % (len(data), "" if len(data) == 1 else "s")
        else:
            tail = _short(content, 160)
        body = said or tail or "done"
        if said and tail:
            body = "%s (%s)" % (said, tail)
        return "%s: %s. Is there anything else you need?" % (tool, body)

    def _error_reply(self, obs: dict) -> str:
        tool = (obs.get("tool") or "that").replace("_", " ")
        msg = _short(obs.get("content") or "", 200)
        hint = ""
        low = msg.lower()
        if "not found" in low or "no such" in low or "invalid" in low:
            hint = " Could you check the identifier you gave me?"
        elif "user" in low and ("mismatch" in low or "different" in low):
            hint = " The reservation may belong to another account."
        return "I could not complete %s: %s.%s" % (tool, msg, hint)

    def _no_call_reply(self, plan: Plan, state: RebarAgentState) -> str:
        if state.repeats >= 2:
            return ("I do not have what I need to go further on this. "
                    "Please send it again with the missing details, or start "
                    "a new request.")
        if plan.routed:
            return ("I found %s but could not read the details I need from "
                    "that. Could you rephrase what you want done?"
                    % plan.routed.replace("_", " "))
        if self._is_question(state.request):
            para = self.engine.policy_answer(state.request)
            if para:
                return ("The policy says: %s" % _short(para, 600))
        names = sorted(self.engine.specs)[:5]
        return ("I can help with %s. What would you like me to do?" % (
            ", ".join(n.replace("_", " ") for n in names) or "your request"))

    @staticmethod
    def _is_question(text: str) -> bool:
        low = (text or "").strip().lower()
        return (low.endswith("?") or low.startswith(
            ("can ", "could ", "do ", "does ", "is ", "are ", "what ", "how ",
             "why ", "when ", "where ", "who ", "am ", "will ", "would ")))

    def _missing_reply(self, call, state: RebarAgentState) -> str:
        fn = self.engine.schemas[call.tool]
        props = (fn.get("parameters") or {}).get("properties") or {}
        arg = call.missing[0]
        desc = (props.get(arg) or {}).get("description") or ""
        desc = re.split(r"(?<=[.!?])\s", desc)[0][:110]
        question = "Could you give me the %s?" % arg.replace("_", " ")
        if desc:
            question += " " + desc
        key = (call.tool, arg)
        if key in state.asked:
            return ("I still need the %s to %s." %
                    (arg.replace("_", " "), call.tool.replace("_", " ")))
        state.asked.append(key)
        return question


def _same(a: str, b: str) -> bool:
    """Whether two user turns are the same request, allowing for filler."""
    norm = lambda s: " ".join(re.findall(r"[a-z0-9]+", (s or "").lower()))
    return norm(a) == norm(b)


def create_rebar_agent(tools, domain_policy, llm=None, llm_args=None,
                       task=None, **kwargs):
    """Factory registered with tau2's registry under ``rebar_agent``."""
    return RebarAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                      llm_args=llm_args, task=task, **kwargs)
