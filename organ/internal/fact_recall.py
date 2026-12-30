"""Raw-sentence memory: gate, store and grounded recall, with models injected as callables.

Design
- Gate: a question is never stored. Question form is read from grammar (a question mark, or a
  leading wh-word or auxiliary). Chit-chat cannot be detected reliably here, so statements that
  hold no fact are NOT refused by this gate; that needs a trained classifier.
- Store: a statement is kept verbatim with an id. Secrets are refused (looks_secret).
- Ask: an injected reader answers the question over every stored statement. Two readers must
  agree: each returns a span that is a substring of its context, the primary with margin >=
  primary_min and the secondary with margin >= secondary_min, and the spans must match after
  normalizing. The best candidate wins; another different value within `did_you_mean_gap` of
  the best makes the answer "ambiguous". Nothing is invented: every value is a substring of a
  stored statement.
- Correction: a correction proposes a new value for the last statement. Nothing changes until
  the caller confirms with confirmed=True. An applied correction supersedes the statement, so a
  stale value is never served; the corrected fact is then missing until the new value can be
  grounded in a stored sentence (see the report: value-span tagging needs training data).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime

from organ.internal.facts import FactError, looks_secret

QUESTION_OPENERS = frozenset({
    "what", "who", "whom", "whose", "where", "when", "why", "how", "which", "is", "are",
    "was", "were", "do", "does", "did", "can", "could", "would", "will", "should", "shall",
    "has", "have", "had", "may", "might", "must",
})
_WORD = re.compile(r"[a-z']+")


@dataclass(frozen=True)
class Reading:
    """A reader's best span for one context. `text` must occur verbatim in that context."""

    text: str
    margin: float


ReaderFn = Callable[[str, list[str]], list["Reading | None"]]


@dataclass(frozen=True)
class Statement:
    id: str
    text: str
    superseded: bool = False
    pending_value: str | None = None
    saved_at: str | None = None  # when it was said: "tomorrow" means nothing without it


@dataclass(frozen=True)
class Answer:
    """`status` is found (value and statement_id set), ambiguous (candidates) or missing."""

    status: str
    value: str | None = None
    statement_id: str | None = None
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class Proposal:
    """A correction waiting for the user's confirmation."""

    statement_id: str
    new_value: str


def is_question(text: str) -> bool:
    """Question form by grammar: a question mark or a leading wh-word or auxiliary."""
    stripped = text.strip()
    if stripped.endswith("?"):
        return True
    words = _WORD.findall(stripped.casefold())
    return bool(words) and words[0] in QUESTION_OPENERS


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.casefold()).split())


@dataclass
class StatementStore:
    primary: ReaderFn
    secondary: ReaderFn
    primary_min: float = 3.0
    secondary_min: float = 6.0
    did_you_mean_gap: float = 1.0
    clock: Callable[[], datetime] = field(default=lambda: datetime.now().astimezone())
    _statements: list[Statement] = field(default_factory=list)
    beside: list[Statement] = field(default_factory=list)      # what other stores hold, read here and kept there

    def save(self, text: str) -> Statement:
        """Store one statement. Questions and secrets are refused with a typed error."""
        if not isinstance(text, str) or not text.strip():
            raise FactError("empty_value", "statement must be non-empty")
        if is_question(text):
            raise FactError("question", "a question is not stored")
        if looks_secret(text):
            raise FactError("secret", "this looks like a secret and is not stored")
        statement = Statement(id=f"stmt_{len(self._statements) + 1}", text=text.strip(),
                              saved_at=self.clock().isoformat(timespec="seconds"))
        self._statements.append(statement)
        return statement

    def _live(self) -> list[Statement]:
        return [s for s in self._statements if not s.superseded]

    def list_all(self, include_superseded: bool = False) -> list[Statement]:
        return list(self._statements) if include_superseded else self._live()

    def ask(self, question: str) -> Answer:
        """Answer from stored statements, or say ambiguous or missing."""
        if not isinstance(question, str) or not question.strip():
            raise FactError("empty_value", "question must be non-empty")
        live = [*self._live(), *self.beside]
        if not live:
            return Answer("missing")
        contexts = [s.text for s in live]
        first = self.primary(question, contexts)
        second = self.secondary(question, contexts)
        if len(first) != len(contexts) or len(second) != len(contexts):
            raise FactError("bad_reading", "a reader returned the wrong number of results")
        cands: list[tuple[float, str, Statement]] = []
        for statement, p, s in zip(live, first, second):
            for reading in (p, s):
                if reading is not None and reading.text not in statement.text:
                    raise FactError("bad_reading", "a reader returned text not in its context")
            if p is None or p.margin < self.primary_min:
                continue
            if s is None or s.margin < self.secondary_min or _norm(s.text) != _norm(p.text):
                continue
            cands.append((p.margin, p.text, statement))
        if not cands:
            return Answer("missing")
        cands.sort(key=lambda c: -c[0])
        top_margin, top_text, top_statement = cands[0]
        rivals = [c for c in cands[1:]
                  if _norm(c[1]) != _norm(top_text)
                  and top_margin - c[0] < self.did_you_mean_gap]
        if rivals:
            return Answer("ambiguous", candidates=tuple([top_text] + [c[1] for c in rivals]))
        return Answer("found", value=top_text, statement_id=top_statement.id)

    def propose_correction(self, correction: str, value_reader: ReaderFn) -> Proposal:
        """Propose a new value for the last live statement. Does not change anything yet."""
        live = self._live()
        if not live:
            raise FactError("nothing_to_correct", "no statement to correct")
        if not isinstance(correction, str) or not correction.strip():
            raise FactError("empty_value", "correction must be non-empty")
        readings = value_reader("what is the new value?", [correction])
        if len(readings) != 1 or readings[0] is None:
            raise FactError("no_new_value", "no new value found in the correction")
        if readings[0].text not in correction:
            raise FactError("bad_reading", "reader returned text not in the correction")
        return Proposal(statement_id=live[-1].id, new_value=readings[0].text)

    def apply_correction(self, proposal: Proposal, confirmed: bool) -> Statement:
        """Supersede the statement the proposal names. Needs confirmed=True."""
        if confirmed is not True:
            raise FactError("needs_confirmation", "a correction needs confirmed=True")
        for index, statement in enumerate(self._statements):
            if statement.id == proposal.statement_id:
                if statement.superseded:
                    raise FactError("not_current", f"{statement.id} is already superseded")
                self._statements[index] = replace(
                    statement, superseded=True, pending_value=proposal.new_value)
                return self._statements[index]
        raise FactError("unknown_statement", f"{proposal.statement_id} does not exist")
