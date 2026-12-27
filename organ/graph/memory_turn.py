"""One memory turn over the graph: plan -> executor -> evidence -> checked segments.

The planner here is a stand-in for the input and decision heads. It reads only sentence
grammar (question or not, first person or not, a leading correction word, yes/no), never
the topic. Anything it does not own returns None, and the caller's normal path handles it.
"""
from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.executor import Catalogue, Executor, Operation, OrganResult
from organ.graph.segments import Span, render
from organ.graph.store import EvidenceStore
from organ.internal.fact_recall import Proposal, Statement, StatementStore, is_question
from organ.internal.facts import FactError

_WORD = re.compile(r"[a-z']+")
_FIRST_PERSON = frozenset({"my", "i", "i'm", "im", "i've", "our", "we"})
_CORRECTION = ("actually", "correction", "no it's", "no its", "change it", "make it")
_YES = frozenset({"yes", "yes please", "confirm", "yep", "yeah", "ok do it"})
_NO = frozenset({"no", "cancel", "decline", "nope"})
_CORRECTION_LEAD = re.compile(
    r"^\s*(?:actually|correction|no)?[\s,:]*(?:(?:please\s+)?(?:make|change)\s+(?:it|that)(?:\s+to)?"
    r"|it\s+is|it'?s)?[\s,:]*", re.I)
_LEAD = re.compile(r"^\s*(?:please\s+)?remember(?:\s+that)?[\s:,]+", re.I)
_TAIL = re.compile(r"[\s,;]+remember\s+(?:that|this)\s*[.!]?\s*$", re.I)
_ANY = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
_NONE = {"type": "object", "properties": {}}


def statement_of(text: str) -> str | None:
    """The fact sentence, if this message tells us something about its author."""
    stripped = text.strip()
    body = _TAIL.sub("", _LEAD.sub("", stripped))
    asked_to_keep = body != stripped
    if not body or (asks(body) and not asked_to_keep):
        return None
    words = _WORD.findall(body.casefold())
    if asked_to_keep or (len(words) >= 3 and words[0] in _FIRST_PERSON):
        return body.rstrip(" .!")
    return None


def is_correction(text: str) -> bool:
    low = text.strip().casefold()
    return low.startswith(_CORRECTION)


def asks(text: str) -> bool:
    """A question, including chat spelling of contractions ("whats", "whos", "hows")."""
    words = _WORD.findall(text.casefold())
    first = words[0].replace("'", "") if words else ""
    return is_question(text) or (first.endswith("s") and is_question(first[:-1] + " x"))


def new_value_of(correction: str) -> str:
    """What the correction changes the value to: its words after the lead, up to a clause."""
    rest = _CORRECTION_LEAD.sub("", correction, count=1)
    return re.split(r"[,.;!?]", rest)[0].strip()


def restated(statement: str, value: str) -> str:
    """The statement with its value replaced, when it has the shape "X is Y"."""
    head, verb, _ = statement.partition(" is ")
    return f"{head} is {value}" if verb else f"{statement} (now: {value})"


def about_me(text: str) -> bool:
    return asks(text) and "about me" in text.casefold()


def _capital(line: str) -> str:
    return line[:1].upper() + line[1:]


class MemoryTurn:
    """Memory for one user. `pending` holds a correction waiting for yes or no."""

    def __init__(self, store: StatementStore) -> None:
        self.memory = store
        self.pending: Proposal | None = None
        self._turn = 0

    # -- organ operations ---------------------------------------------------
    def _save(self, args: dict[str, Any]) -> OrganResult:
        try:
            saved = self.memory.save(args["text"])
        except FactError as error:
            return OrganResult("blocked", reason=error.reason)
        return self._found([saved])

    def _found(self, statements: list[Statement], value: str | None = None) -> OrganResult:
        evidence = tuple(("text", s.text, {"uri": f"memory:{s.id}"}) for s in statements)
        return OrganResult("done", value={"answer": value}, evidence=evidence)

    def _ask(self, args: dict[str, Any]) -> OrganResult:
        answer = self.memory.ask(args["text"])
        if answer.status == "missing":
            return OrganResult("missing", reason="not_in_memory")
        if answer.status == "ambiguous":
            return OrganResult("ambiguous", reason="several_values",
                               value={"candidates": list(answer.candidates)})
        source = next(s for s in self.memory.list_all() if s.id == answer.statement_id)
        return self._found([source], answer.value)

    def _list(self, args: dict[str, Any]) -> OrganResult:
        live = self.memory.list_all()
        if not live:
            return OrganResult("missing", reason="memory_empty")
        return self._found(live)

    def _catalogue(self) -> Catalogue:
        return Catalogue([
            Operation("memory_save", _ANY, "write", self._save, "memory"),
            Operation("memory_ask", _ANY, "read", self._ask, "memory"),
            Operation("memory_list", _NONE, "read", self._list, "memory"),
        ])

    def _run(self, operation: str, arguments: dict[str, Any]):
        """One plan, one node. A save is authorised by the user's own statement."""
        self._turn += 1
        write = operation == "memory_save"
        key = f"save-{self._turn}" if write else None
        evidence = EvidenceStore()
        executor = Executor(self._catalogue(), evidence, confirmed={key} if key else set())
        node = TaskNode("n1", operation, arguments, access="write" if write else "read",
                        idempotency_key=key)
        observation = executor.execute(PlanDelta(f"t{self._turn}", 0, (node,)))[0]
        return observation, evidence

    # -- turn ----------------------------------------------------------------
    def handle(self, text: str) -> dict[str, Any] | None:
        """Reply to a memory turn, or None when this message is not ours."""
        low = text.strip().casefold().rstrip(" .!")
        if self.pending is not None and low in _YES | _NO:
            return self._resolve_correction(low in _YES)
        self.pending = None
        if is_correction(text) and self.memory.list_all():
            return self._propose(text)
        if about_me(text):
            return self._reply(*self._run("memory_list", {}), listing=True)
        if statement := statement_of(text):
            observation, evidence = self._run("memory_save", {"text": statement})
            if observation.status != "done":
                return self._note(observation, "I did not save that: it looks like a secret."
                                  if observation.reason == "secret" else
                                  "I did not save that.")
            return self._quote("Saved: ", observation, evidence)
        if asks(text) and self.memory.list_all():
            observation, evidence = self._run("memory_ask", {"text": text})
            if observation.status == "missing":
                return None  # not something memory holds: records and tools may know it
            return self._reply(observation, evidence)
        return None

    def _propose(self, text: str) -> dict[str, Any]:
        value = new_value_of(text)
        if not value:
            return {"text": "I could not tell what the new value is. "
                            "Say the whole sentence again and I will save it.",
                    "status": "missing", "sources": []}
        old = self.memory.list_all()[-1]
        self.pending = Proposal(statement_id=old.id, new_value=value)
        return {"text": f'Change "{_capital(old.text)}" to '
                        f'"{_capital(restated(old.text, value))}"? Reply yes or no.',
                "status": "pending_confirm", "sources": []}

    def _resolve_correction(self, agreed: bool) -> dict[str, Any]:
        proposal, self.pending = self.pending, None
        if not agreed:
            return {"text": "Left as it was.", "status": "done", "sources": []}
        old = next(s.text for s in self.memory.list_all() if s.id == proposal.statement_id)
        self.memory.apply_correction(proposal, confirmed=True)
        updated = self.memory.save(restated(old, proposal.new_value))
        return {"text": f"Updated: {_capital(updated.text)}.", "status": "done",
                "sources": [updated.id]}

    # -- replies -------------------------------------------------------------
    def _note(self, observation: Any, text: str) -> dict[str, Any]:
        return {"text": text, "status": observation.status, "sources": []}

    def _quote(self, lead: str, observation: Any, evidence: EvidenceStore) -> dict[str, Any]:
        """Quote the stored sentence through the segment checker."""
        item = evidence.get(observation.evidence_ids[0])
        quoted = render([Span(item["id"], 0, len(item["value"]))], evidence)
        return {"text": f"{lead}{_capital(quoted)}.", "status": "done",
                "sources": [item["source"]["uri"]]}

    def _reply(self, observation: Any, evidence: EvidenceStore,
               listing: bool = False) -> dict[str, Any]:
        if observation.status == "missing":
            return self._note(observation, "You have not told me anything yet.")
        if observation.status == "ambiguous":
            choices = " or ".join(observation.value["candidates"])
            return self._note(observation, f"I have more than one answer: {choices}. "
                                           "Which one do you mean?")
        if observation.status != "done":
            return self._note(observation, "I could not look that up.")
        items = [evidence.get(i) for i in observation.evidence_ids]
        if listing:
            lines = "\n".join(f"- {_capital(item['value'])}" for item in items)
            return {"text": f"Here is what you have told me:\n\n{lines}", "status": "done",
                    "sources": [item["source"]["uri"] for item in items]}
        item, value = items[0], observation.value["answer"]
        start = item["value"].index(value)
        answer = render([Span(item["id"], start, start + len(value))], evidence)
        return {"text": f'{_capital(answer)}.\n\n*You told me: "{item["value"]}"*',
                "status": "done", "sources": [item["source"]["uri"]]}

    # -- persistence ---------------------------------------------------------
    def dump(self) -> list[dict[str, Any]]:
        return [asdict(s) for s in self.memory.list_all(include_superseded=True)]
