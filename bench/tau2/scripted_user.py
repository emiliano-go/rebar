"""A deterministic user for tau2 that needs no model at all.

The benchmark's user role is normally a hosted LLM.  When no hosted model is
available, the choice is between a weak local model and a scripted user; this
is the scripted one, so a run can be repeated exactly and no model sits in
the loop except the agent under test.

It reads only ``user_scenario`` - the customer's own goal and facts - never
the evaluation criteria:

  * the opening turn states the reason for the call;
  * a question from the agent is answered with the matching known facts
    ("your user id is ..." answers "could you give me your user id?");
  * a request for something unknown is met with what the customer does know;
  * the agent's closing question ends the call with ``###STOP###``.

It is deliberately simple and its limits are the point: it cannot reason
about the agent's actions, so it measures whether the agent's calls change
the environment correctly under a fixed, reproducible dialogue.
"""
from __future__ import annotations

import re
from typing import Optional

from tau2.data_model.message import AssistantMessage, Message, UserMessage
from tau2.user.user_simulator_base import (
    HalfDuplexUser,
    UserState,
    ValidUserInputMessage,
)

#: Facts a customer may be asked for, with the words either side may use.
_ALIASES = {
    "user id": ("user id", "userid", "account id", "customer id", "username"),
    "email": ("email", "e-mail", "mail address"),
    "order id": ("order id", "order number", "order #", "order"),
    "reservation id": ("reservation id", "reservation number", "booking",
                       "confirmation"),
    "phone": ("phone", "telephone", "mobile", "number to call"),
    "zip": ("zip", "postal"),
    "name": ("name", "who am i", "your name"),
    "address": ("address", "street"),
}

_STOP_ASK = re.compile(r"anything else|else you need|anything more|"
                       r"that (?:is|should be) (?:all|everything)", re.I)


def _parse_known(text: str) -> dict[str, str]:
    """Key -> value facts from the scenario's prose.

    Only explicit ``X is Y`` statements and ``You are NAME`` are read.  A
    sentence that merely mentions a topic is not a fact.
    """
    facts: dict[str, str] = {}
    for line in re.split(r"[\n.]", text or ""):
        line = line.strip(" -*\t")
        if not line:
            continue
        m = re.match(r"(?i)you are ([A-Z][\w' -]{1,40}?)"
                     r"(?:\s+(?:in|at|with|and|from)\b|[,.;]|$)", line)
        if m:
            facts.setdefault("name", m.group(1).strip())
            zipm = re.search(r"(?i)zip(?: code)?\s*(\d{4,10})", line)
            if zipm:
                facts.setdefault("zip", zipm.group(1))
            continue
        m = re.match(r"(?i)(?:your |the )?([a-z][a-z _#-]{2,30}?)\s+"
                     r"(?:is|are|was|were)\s+(.+)$", line)
        if m:
            key = m.group(1).strip().lower()
            value = m.group(2).strip().strip("'\"")
            if value and len(value) < 120:
                facts.setdefault(key, value)
    return facts


def _key_for(question: str, facts: dict[str, str]) -> Optional[str]:
    """The known fact a question is asking for, if any."""
    low = (question or "").lower()
    best = None
    for key in facts:
        for alias in (key,) + _ALIASES.get(key, ()):
            if alias in low:
                if best is None or len(alias) > len(best[1]):
                    best = (key, alias)
    if best:
        return best[0]
    for canon, aliases in _ALIASES.items():
        if any(a in low for a in aliases):
            for key in facts:
                if key == canon:
                    return key
    return None


class ScriptedUser(HalfDuplexUser[UserState]):
    """Deterministic customer driven by the task's user scenario."""

    def __init__(self, instructions: Optional[str] = None, tools=None,
                 llm=None, llm_args=None,
                 global_guidelines_override=None, **kwargs):
        super().__init__(instructions=instructions, tools=tools)
        text = instructions or ""
        self.reason = ""
        m = re.search(r"(?is)reason for contacting support:\s*(.+?)(?:\n\n|$)",
                      text)
        if m:
            self.reason = " ".join(m.group(1).split())
        self.facts = _parse_known(text)
        self.said: set[str] = set()
        self.turn = 0

    def get_init_state(self, message_history: Optional[list[Message]] = None):
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message: ValidUserInputMessage,
                              state: UserState):
        self.turn += 1
        content = getattr(message, "content", "") or ""
        text = self._reply(content)
        msg = UserMessage(role="user", content=text)
        state.messages.append(msg)
        return msg, state

    def _reply(self, agent_text: str) -> str:
        if self.turn == 1 or not getattr(self, "_opened", False):
            self._opened = True
            return self.reason or "Hello, I need help with my account."
        if _STOP_ASK.search(agent_text):
            return "No, that's all. ###STOP###"
        key = _key_for(agent_text, self.facts)
        if key:
            return "Sure - my %s is %s." % (key, self.facts[key])
        if "?" in agent_text:
            known = "; ".join("%s: %s" % (k, v)
                              for k, v in list(self.facts.items())[:3])
            if known:
                return ("I'm not sure about that. What I do know: %s." % known)
            return "I don't have that information, sorry."
        # a statement: acknowledge, and restate the goal every few turns so a
        # stalled call does not lose the request
        if self.turn % 3 == 0 and self.reason:
            return "Okay. To be clear, I still need help with this: %s" % self.reason
        return "Okay, thank you."


def create_scripted_user(instructions: Optional[str] = None, tools=None,
                         llm=None, llm_args=None, **kwargs):
    return ScriptedUser(instructions=instructions, tools=tools)
