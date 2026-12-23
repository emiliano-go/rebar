"""A compact user simulator for a small local model.

tau2's :class:`UserSimulator` prompt is written for a frontier model: long
guidelines, the whole flipped transcript, tool schemas and persona rules.  The
only chat model available in this environment is a 0.8B local one, and it
loses the role inside that prompt - it starts answering as the agent, then
repeats its own last line until ``max_steps``.

This class keeps the benchmark's contract (the user is a participant that
reads the agent's message and replies in the customer role, and ends with
``###STOP###``) but states the task the way a small model can hold it:

  * the customer's situation, from the task's own ``user_scenario``;
  * the agent's last message, and only a short tail of the exchange;
  * one explicit rule: you are the customer, never offer help.

It is a documented substitution for the released gpt-5.5 user simulator, not
part of the Rebar measurement: the agent under test never sees it.
"""
from __future__ import annotations

import re
from typing import Optional

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    UserMessage,
)
from tau2.agent.base.llm_config import LLMConfigMixin
from tau2.user.user_simulator_base import (
    HalfDuplexUser,
    UserState,
    ValidUserInputMessage,
)
from tau2.utils.llm_utils import generate

SYSTEM = """You are the CUSTOMER in a phone call to a company's support line.

Your situation:
{situation}

Rules:
- You are the customer asking for help. Never offer to help the agent.
- Reply in 1-2 short spoken sentences, as yourself.
- When the agent asks for a name, id, email, order number, date or amount, \
look it up under "What you know" and answer with that exact value. Never \
say you do not have it if it is written there.
- Do not invent information that is not written above.
- If the agent has solved your problem, or you cannot make progress, reply \
exactly ###STOP###.

Example ending:
Agent: Your reservation EHGLP3 is cancelled. Is there anything else?
You: No, that's all. ###STOP###
"""

#: The customer's own facts are more useful to a small model than the whole
#: scenario object, so the situation is the task instructions verbatim.
_TAIL = 4


class LocalUser(LLMConfigMixin, HalfDuplexUser[UserState]):
    """Half-duplex customer driven by a small local chat model."""

    def __init__(self, llm: str, instructions: Optional[str] = None,
                 tools=None, llm_args: Optional[dict] = None,
                 global_guidelines_override: Optional[str] = None,
                 **kwargs):
        super().__init__(instructions=instructions, tools=tools, llm=llm,
                         llm_args=llm_args)
        self.guidelines_override = global_guidelines_override

    def get_init_state(self, message_history: Optional[list[Message]] = None):
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message: ValidUserInputMessage,
                              state: UserState):
        msg = self._reply(message, state)
        state.messages.append(msg)
        return msg, state

    def _reply(self, message: ValidUserInputMessage, state: UserState):
        situation = self.instructions or "You need help from the company."
        system = SYSTEM.format(situation=situation)
        if self.guidelines_override:
            system += "\n" + self.guidelines_override
        convo = []
        for m in state.messages[-_TAIL:]:
            content = getattr(m, "content", None)
            if not content:
                continue
            if isinstance(m, AssistantMessage):
                # the agent's words become the model's "user" turn
                convo.append(UserMessage(role="user", content=content))
            elif isinstance(m, UserMessage):
                convo.append(AssistantMessage(role="assistant", content=content))
        last = getattr(message, "content", None) or ""
        if last:
            convo.append(UserMessage(role="user", content=last))
        if not convo:
            convo = [UserMessage(role="user", content="Hello?")]
        args = dict(self.llm_args or {})
        out = generate(model=self.llm,
                       messages=[SystemMessage(role="system", content=system)]
                       + convo,
                       tools=None, call_name="user_response", **args)
        text = (out.content or "").strip()
        text = self._repair(text, state)
        text = self._maybe_close(text, message)
        return UserMessage(role="user", content=text)

    @staticmethod
    def _maybe_close(text: str, agent_msg) -> str:
        """End the call when the agent has asked whether anything is left.

        The customer is satisfied by a completed request, and a 0.8B model
        rarely decides that on its own; without this every episode runs to
        ``max_steps`` and is never scored.  The rule only fires on the
        agent's own closing question and only when the reply does not open a
        new need, so a real follow-up request still continues the call.
        """
        last = (getattr(agent_msg, "content", "") or "").lower()
        if "anything else" not in last and "else you need" not in last:
            return text
        if "###STOP###" in text:
            return text
        need = re.search(r"\b(i need|i want|can you|could you|please|another|"
                         r"also|one more|help me with)\b", text, re.I)
        if need:
            return text
        return "No, that's all. ###STOP###"

    @staticmethod
    def _repair(text: str, state: UserState) -> str:
        """Keep a weak model from looping or from speaking as the agent."""
        previous = ""
        for m in reversed(state.messages):
            if isinstance(m, UserMessage) and m.content:
                previous = m.content
                break
        norm = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))
        if not text:
            return "Sorry, could you repeat that?"
        if "###STOP###" in text:
            return "###STOP###"
        if re.search(r"\b(i can help you|how can i help|i'?ll help you with)\b",
                     text, re.I):
            return "Could you help me with my request, please?"
        if previous and norm(text) == norm(previous):
            return "Sorry, I did not catch that. Could you say it again?"
        return text


def create_local_user(llm: str, instructions: Optional[str] = None,
                      tools=None, llm_args: Optional[dict] = None,
                      global_guidelines_override: Optional[str] = None,
                      **kwargs):
    return LocalUser(llm=llm, instructions=instructions, tools=tools,
                     llm_args=llm_args,
                     global_guidelines_override=global_guidelines_override)
