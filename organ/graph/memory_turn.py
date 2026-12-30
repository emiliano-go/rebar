"""One memory turn over the graph: plan -> executor -> evidence -> checked segments.

The planner here is a stand-in for the input and decision heads. It reads only sentence
grammar (question or not, first person or not, a leading correction word, yes/no), never
the topic. Anything it does not own returns None, and the caller's normal path handles it.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from core_py.voice_lines import compose, say
from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.errors import GraphError
from organ.graph.executor import Catalogue, Executor, Operation, OrganResult
from organ.graph.segments import Connective, Field, Span, render
from organ.graph.store import EvidenceStore
from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal import think
from organ.internal.fact_recall import Proposal, Statement, StatementStore, is_question
from organ.internal.facts import FactError
from organ.internal.reasoner import DEFAULT_MAX_STEPS, Want, reason

_WORD = re.compile(r"[a-z']+")
_FIRST_PERSON = frozenset({"my", "i", "i'm", "im", "i've", "our", "we"})
_CORRECTION = ("actually", "correction", "no it's", "no its", "change it", "make it",
               "change that", "make that")
_YES = frozenset({"yes", "yes please", "confirm", "yep", "yeah", "ok do it"})
_NO = frozenset({"no", "cancel", "decline", "nope"})
_CORRECTION_LEAD = re.compile(
    r"^\s*(?:actually|correction|no)?[\s,:]*(?:(?:please\s+)?(?:make|change)\s+(?:it|that)(?:\s+to)?"
    r"|it\s+is|it'?s)?[\s,:]*", re.I)
_LEAD = re.compile(r"^\s*(?:please\s+)?remember(?:\s+that)?[\s:,]+", re.I)
_TAIL = re.compile(r"[\s,;]+remember\s+(?:that|this)\s*[.!]?\s*$", re.I)
_ANY = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
_NONE = {"type": "object", "properties": {}}
ROUTES = ("resolve_correction", "propose_correction", "list_memory", "save_statement",
          "ask_memory", "not_ours")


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
    value = re.split(r"[,.;!?]", rest)[0].strip()
    return re.sub(r"\s+(?:now|instead)$", "", value, flags=re.I)


def restated(statement: str, value: str) -> str:
    """The statement with its value replaced, when it has the shape "X is Y"."""
    head, verb, _ = statement.partition(" is ")
    return f"{head} is {value}" if verb else f"{statement} (now: {value})"


_ABOUT_ME = re.compile(r"\babout\s+me\b", re.I)
# words that carry no referent: the correction's lead, its filler, and function words
_NO_REFERENT = frozenset({
    "actually", "correction", "change", "make", "made", "it", "that", "this", "now", "instead",
    "to", "is", "are", "was", "be", "a", "an", "the", "my", "your", "i", "i'm", "im", "we", "our",
    "changed", "mind", "just", "really", "more", "less", "bit", "little", "please",
    "want", "should", "would", "and", "or", "of", "in", "on", "for", "with", "at", "by", "it's",
    "its", "no", "yes", "so", "then", "also", "too", "do", "does", "did", "not", "isnt", "isn't"})
#: A sentence about money spent or paid, or about an appointment or reminder at a time. Such a
#: sentence is a record (an expense, a booking, a reminder), not a fact about the author.
_SPEND = re.compile(r"\b(?:spent|spend|spending|paid|pay|paying|bought|buy|cost me|costs me|owe)\b")
_AMOUNT = re.compile(r"(?:[$€£¥]\s?\d|\b\d[\d,.]*\s*(?:dollars?|euros?|pounds?|bucks?|usd|eur|gbp"
                     r"|yen|cents?)\b)", re.I)
_BOOKING = re.compile(r"\b(?:appointment|meeting|call|lunch|dinner|breakfast|reminder|remind|"
                      r"booking|flight|interview)\b", re.I)
_WHEN = re.compile(r"\b(?:today|tomorrow|tonight|monday|tuesday|wednesday|thursday|friday|"
                   r"saturday|sunday|next week|this week|every \w+|in the (?:morning|afternoon"
                   r"|evening)|at \d{1,2}(?::\d{2})?\s*(?:am|pm)?|\d{1,2}\s*(?:am|pm)\b)", re.I)


_ASK_ME = re.compile(r"^\s*(?:please\s+)?(?:tell|show|list|give)\s+me\b", re.I)


def about_me(text: str) -> bool:
    return (asks(text) or bool(_ASK_ME.search(text))) and bool(_ABOUT_ME.search(text))


def record_like(statement: str) -> bool:
    """Money spent or paid, or a booking with a day or time: a record for another store."""
    if _SPEND.search(statement) and _AMOUNT.search(statement):
        return True
    return bool(_BOOKING.search(statement) and _WHEN.search(statement))


def explicit_keep(text: str) -> bool:
    """The user asked to keep it ("remember that ..."): it is a fact whatever its words."""
    return bool(_LEAD.search(text.strip()) or _TAIL.search(text.strip()))


def referent_words(text: str) -> set[str]:
    """The words of a sentence that can name the statement it is about."""
    return {w.strip("'") for w in _WORD.findall(text.casefold())
            if len(w.strip("'")) > 1 and w.strip("'") not in _NO_REFERENT}


#: The best statement is the referent when its cosine similarity reaches REFER_MIN and leads
#: the next one by REFER_MARGIN. Chosen on 30 dev corrections (26 right); checked on 20
#: held-out phrasings (17 right). Corrections that share no meaning with the fact (a bare
#: value such as "teal") fall below REFER_MIN and are not claimed.
REFER_MIN = 0.43
REFER_MARGIN = 0.05


def embedding_scores(text: str, statements: Sequence[str]) -> list[float]:
    """Cosine similarity of the correction to each statement, from the frozen sentence embedder."""
    from organ.mt_embed_rank import _encode  # local model files only
    vectors = _encode([text, *statements])
    query = vectors[0]
    return [float(query @ vector) for vector in vectors[1:]]


def _shares_words(correction: str, statements: Sequence[Statement]) -> bool:
    words = referent_words(correction)
    return any(words & referent_words(s.text) for s in statements)


def referents(correction: str, statements: Sequence[Statement]) -> list[Statement]:
    """The saved statements a correction is about: those sharing the most words with it.

    One statement is the referent only when it shares a word and no other statement shares as
    many. An empty list means the correction names nothing saved, and the user must say which.
    """
    words = referent_words(correction)
    scored = [(len(words & referent_words(s.text)), s) for s in statements]
    best = max((score for score, _ in scored), default=0)
    if best == 0:
        return []
    top = [s for score, s in scored if score == best]
    return top if len(top) == 1 else []


def replacement(statement: str, value: str) -> str:
    """The statement after a correction. A corrected sentence that restates the whole fact
    ("my sister's name is Ana") replaces it; a bare value replaces the part after " is "."""
    if " is " in value:
        return value
    return restated(statement, value)


def _capital(line: str) -> str:
    return line[:1].upper() + line[1:]


def _trace_line(entry: dict[str, Any]) -> str:
    """One step of the reasoning trace, in plain words."""
    number, goal = entry["step"], entry["goal_id"]
    if entry["status"] != "applied":
        return f"Step {number}: {entry['rule']} for {goal} was refused ({entry['reason']})."
    if entry["derived_id"] is None or entry["rule"] == "split":
        return f"Step {number}: split the question into its parts."
    value = entry["value"].get("value")
    return (f"Step {number}: {entry['rule']} for {goal} from {len(entry['parents'])} "
            f"stated or derived facts gave {value}.")


@dataclass(frozen=True)
class Reasoning:
    """Injected heads for derivation questions. Without them, derivation is off.

    plan: question -> goals, or None when the question is not a derivation (a trained planner).
    facts: saved statements -> (statement id, typed fact) pairs (a trained extractor).
    today: the injected clock; nothing in the derivation reads the system date.
    """

    plan: Callable[[str], Sequence[Want] | None]
    facts: Callable[[Sequence[Statement]], Sequence[tuple[str, dict[str, Any]]]]
    today: Callable[[], datetime.date]
    max_steps: int = DEFAULT_MAX_STEPS


class MemoryTurn:
    """Memory for one user. `pending` holds a correction waiting for yes or no."""

    def __init__(self, store: StatementStore, reasoning: Reasoning | None = None,
                 scorer: Callable[[str, Sequence[str]], list[float]] | None = None) -> None:
        self.memory = store
        self.reasoning = reasoning
        self.scorer = scorer or embedding_scores
        self.pending: Proposal | None = None
        self._turn = 0
        self._trace: TurnTrace = NULL_TURN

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
        source = next(s for s in self._known() if s.id == answer.statement_id)
        return self._found([source], answer.value)

    def _known(self) -> list[Statement]:
        return [*self.memory.list_all(), *self.memory.beside]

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
        executor = Executor(self._catalogue(), evidence, confirmed={key} if key else set(),
                            trace=self._trace)
        node = TaskNode("n1", operation, arguments, access="write" if write else "read",
                        idempotency_key=key)
        observation = executor.execute(PlanDelta(f"t{self._turn}", 0, (node,)))[0]
        return observation, evidence

    def _choose(self, chosen: str, reason: str) -> None:
        self._trace.decision("memory_turn", "route", chosen, candidates=list(ROUTES),
                             reason=reason)

    # -- turn ----------------------------------------------------------------
    def handle(self, text: str, trace: TurnTrace | None = None) -> dict[str, Any] | None:
        """Reply to a memory turn, or None when this message is not ours."""
        self._trace = trace or NULL_TURN
        low = text.strip().casefold().rstrip(" .!")
        if self.pending is not None and low in _YES | _NO:
            self._choose("resolve_correction", "a correction is pending a yes or no")
            return self._resolve_correction(low in _YES)
        self.pending = None
        saved = self.memory.list_all()
        if is_correction(text) and saved and not record_like(text):
            target, verdict = self._referee(text, saved)
            if verdict != "none":
                self._choose("propose_correction", f"referee: {verdict}")
                return self._propose(text, target)
            if statement_of(_CORRECTION_LEAD.sub("", text, count=1)) is None:
                # a rewrite or a value for another turn ("make it 9pm" after "what time?"):
                # nothing saved is named, so memory leaves it to the other organs
                self._choose("not_ours", "correction names no saved statement")
                return None
            # "Actually, my sister is Ana" with no sister saved is a new fact, not a correction

        if about_me(text):
            self._choose("list_memory", "question about the user")
            return self._reply(*self._run("memory_list", {}), listing=True)
        statement = statement_of(_CORRECTION_LEAD.sub("", text, count=1)
                                 if is_correction(text) else text)
        if statement and not explicit_keep(text) and record_like(statement):
            # an expense or a booking: the record organs own it, memory does not claim it
            self._choose("not_ours", "record sentence: money spent or a booking with a time")
            return None
        if statement:
            self._choose("save_statement", "first-person statement of a fact")
            observation, evidence = self._run("memory_save", {"text": statement})
            if observation.status != "done":
                return self._note(observation, say(None, "memory.secret")
                                  if observation.reason == "secret" else
                                  say(None, "memory.not_saved"))
            return self._quote("memory.saved", observation, evidence)
        if asks(text) and self._known():
            # a sum over what was said comes first: the reader would answer "how old" with
            # the birth date it can see
            if derived := self._think(text) or self._derive(text):
                return derived
            self._choose("ask_memory", "question and saved statements exist")
            observation, evidence = self._run("memory_ask", {"text": text})
            if observation.status == "missing":
                return None
            return self._reply(observation, evidence)
        self._choose("not_ours", "no branch matched")
        return None

    def _think(self, question: str) -> dict[str, Any] | None:
        """A question with more than one step, worked through over the saved statements."""
        if self.reasoning is None:
            return None
        thought = think.solve(question, self._known(), self.reasoning.today())
        if thought is None:
            return None
        self._trace.decision("memory_turn", "think", thought.status,
                             candidates=["done", "missing", "ambiguous"],
                             reason=f"{len(thought.steps)} steps")
        return {"text": thought.text, "status": thought.status, "sources": thought.sources,
                "reasoning_content": thought.steps}

    def _derive(self, question: str) -> dict[str, Any] | None:
        """Answer by derivation over saved statements, or None when this is not ours.

        Ours means: something has to be computed (a plain lookup is the reader's), and every
        entity asked about is the speaker or is named in a saved statement.
        """
        candidates = ["derivation", "none"]
        if self.reasoning is None:
            self._trace.decision("memory_turn", "derive", "none", candidates=candidates,
                                 reason="derivation heads are not configured")
            return None
        if re.search(r"\b(?:than|compared|when (?:i|my|he|she|they))\b", question, re.IGNORECASE):
            return None  # two things weighed against each other: one value would mislead
        goals = self.reasoning.plan(question)
        if not goals:
            self._trace.decision("memory_turn", "derive", "none", candidates=candidates,
                                 reason="planner found no derivation goals")
            return None
        said = " ".join(s.text.casefold() for s in self.memory.list_all())
        if all(g.rule == "direct" for g in goals) or any(
                g.entity != "user" and not re.search(r"\b" + re.escape(g.entity) + r"\b", said)
                for g in goals):
            self._trace.decision("memory_turn", "derive", "none", candidates=candidates,
                                 reason="a plain lookup, or about something never mentioned")
            return None
        self._trace.decision("memory_turn", "derive", "derivation", candidates=candidates,
                             reason=f"planner gave {len(goals)} goals")
        try:
            return self._derivation_reply(list(goals), self.reasoning)
        except GraphError as exc:
            self._trace.event("memory_turn", "derivation_refused", reason=exc.reason)
            return {"text": "I could not work that out.", "status": "failed", "sources": [],
                    "reasoning_content": [f"Derivation refused: {exc.reason}."]}

    def _derivation_reply(self, goals: list[Want], reasoning: Reasoning) -> dict[str, Any]:
        statements = self.memory.list_all()
        known = {s.id for s in statements}
        evidence = EvidenceStore()
        for statement_id, fact in reasoning.facts(statements):
            if statement_id not in known:
                raise GraphError("unknown_statement", statement_id)
            evidence.add("record", fact, "memory.facts", {"uri": f"memory:{statement_id}"})
        report = reason(evidence, goals, today=reasoning.today(), max_steps=reasoning.max_steps)
        segments: list[Any] = []
        for entry in report.satisfied:
            if "evidence_ids" not in entry:
                continue  # a compound goal is answered through its parts
            if segments:
                segments.append(Connective("also"))
            segments.append(Field(entry["evidence_ids"][0], ("value",)))
            segments.append(Connective("period"))
        lines = [f"Stated facts used: {len(evidence.items())}."]
        sentences: list[str] = []
        if segments:
            sentences.append(render(segments, evidence))
        for entry in report.missing:
            for need in entry.get("needs", []):
                sentences.append(say(None, "memory.need", why=need["why"],
                                     entity=need["entity"],
                                     attribute=need["attribute"]))
        # what the goals read: their own attribute, what their rule takes, and for an age the
        # birth date
        asked = {a for g in goals for a in (g.attribute, *(g.params or {}).values(),
                                           "birth_date" if g.rule == "age" else None)
                 if isinstance(a, str)}
        conflicts = [c for c in report.conflicts if c["attribute"] in asked]
        for conflict in conflicts:
            sentences.append(say(None, "memory.conflict",
                                 entity=conflict["entity"],
                                 attribute=conflict["attribute"]))
        for refusal in report.refused:
            sentences.append(say(None, "memory.refused",
                                 reason=refusal["reason"]))
        for entry in report.chain:
            lines.append(_trace_line(entry))
        used = {p for e in report.chain for p in e["parents"]}
        sources = sorted({evidence.get(i)["source"]["uri"] for i in used
                          if evidence.get(i)["source"] is not None})
        status = ("ambiguous" if conflicts else "missing" if report.missing
                  else "failed" if report.refused or report.pending else "done")
        if status == "missing" and not sources and all(g.rule != "age" for g in goals):
            return None  # nothing saved bears on it: not ours to answer
        if segments:
            # what the answer rests on, in the user's own words
            used_text = [s.text for s in statements if f"memory:{s.id}" in set(sources)]
            sentences.insert(1, say(None, "memory.basis",
                                    source="\"; \"".join(used_text[:5])))
        text = " ".join(sentences) or say(None, "memory.underivable")
        return {"text": text, "status": status, "sources": sources, "reasoning_content": lines}

    def _referee(self, text: str, saved: Sequence[Statement]) -> tuple[Statement | None, str]:
        """The saved statement a correction is about: (statement, "one"), (None, "tie") when two
        lead alike, or (None, "none") when nothing is close enough. Scored by the sentence
        embedder; word overlap only when the embedder cannot load."""
        body = _CORRECTION_LEAD.sub("", text, count=1) or text
        try:
            scores = self.scorer(body, [s.text for s in saved])
        except (ImportError, OSError) as error:
            self._trace.event("memory_turn", "referee_fallback", reason=type(error).__name__)
            target = referents(text, saved)
            if target:
                return target[0], "one"
            return (None, "tie") if _shares_words(text, saved) else (None, "none")
        order = sorted(range(len(saved)), key=lambda i: scores[i], reverse=True)
        top = scores[order[0]]
        if top < REFER_MIN:
            return None, "none"
        if len(order) > 1 and top - scores[order[1]] < REFER_MARGIN:
            return None, "tie"
        return saved[order[0]], "one"

    def _propose(self, text: str, target: Statement | None = None) -> dict[str, Any]:
        value = new_value_of(text)
        if not value:
            return {"text": say(None, "memory.no_value", _extra=(text,)),
                    "status": "missing", "sources": []}
        saved = self.memory.list_all()
        if target is None:
            # more than one fact bears on the correction equally: never guess one
            choices = "; ".join(f"\"{_capital(s.text)}\"" for s in saved)
            return {"text": say(None, "memory.which_fact", choices=choices),
                    "status": "missing", "sources": []}
        old = target
        self.pending = Proposal(statement_id=old.id, new_value=value)
        return {"text": say(None, "memory.propose", old=_capital(old.text),
                            new=_capital(replacement(old.text, value))),
                "status": "pending_confirm", "sources": []}

    def _resolve_correction(self, agreed: bool) -> dict[str, Any]:
        proposal, self.pending = self.pending, None
        if not agreed:
            return {"text": say(None, "memory.kept"), "status": "done", "sources": []}
        old = next(s.text for s in self.memory.list_all() if s.id == proposal.statement_id)
        self.memory.apply_correction(proposal, confirmed=True)
        updated = self.memory.save(replacement(old, proposal.new_value))
        return {"text": say(None, "memory.updated", _extra=(updated.text,),
                            statement=_capital(updated.text)), "status": "done",
                "sources": [updated.id]}

    # -- replies -------------------------------------------------------------
    def _note(self, observation: Any, text: str) -> dict[str, Any]:
        return {"text": text, "status": observation.status, "sources": []}

    def _quote(self, lead: str, observation: Any, evidence: EvidenceStore) -> dict[str, Any]:
        """Quote the stored sentence through the segment checker."""
        item = evidence.get(observation.evidence_ids[0])
        quoted = render([Span(item["id"], 0, len(item["value"]))], evidence)
        return {"text": say(None, lead, _extra=(quoted,),
                            statement=_capital(quoted)), "status": "done",
                "sources": [item["source"]["uri"]]}

    def _reply(self, observation: Any, evidence: EvidenceStore,
               listing: bool = False) -> dict[str, Any]:
        if observation.status == "missing":
            return self._note(observation, say(None, "memory.none"))
        if observation.status == "ambiguous":
            choices = " or ".join(observation.value["candidates"])
            return self._note(observation, say(None, "memory.which", choices=choices))
        if observation.status != "done":
            return self._note(observation, say(None, "memory.lookup_failed"))
        items = [evidence.get(i) for i in observation.evidence_ids]
        if listing:
            lines = "\n".join(f"- {_capital(item['value'])}" for item in items)
            return {"text": compose(None, "memory.listing", lines), "status": "done",
                    "sources": [item["source"]["uri"] for item in items]}
        item, value = items[0], observation.value["answer"]
        start = item["value"].index(value)
        answer = render([Span(item["id"], start, start + len(value))], evidence)
        return {"text": say(None, "memory.quote", answer=_capital(answer),
                            source=item["value"]),
                "status": "done", "sources": [item["source"]["uri"]]}

    # -- persistence ---------------------------------------------------------
    def dump(self) -> list[dict[str, Any]]:
        return [asdict(s) for s in self.memory.list_all(include_superseded=True)]
