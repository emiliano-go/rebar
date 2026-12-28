"""Typed fact memory: (subject, attribute, value), the date as stated, and where it came from.

Rules
- One fact is one (subject, attribute, value) triple from one sentence. The injected extractor
  may return several candidates; every candidate is validated and then all are stored, or none.
- `value` and `when` must be exact substrings of the sentence (case and spacing kept). The span
  of the value is kept as the source.
- A date keeps only the precision the text states. "2019" is stored as year "2019", never as
  2019-01-01. Text that is not a recognised date is refused, not guessed.
- Secrets and empty values are refused. A (subject, attribute) pair already held is refused:
  change it with update(), which needs confirmed=True and keeps the old fact in history.
- Recall goes through the injected ConceptIndex, so a related but different fact is never
  returned as the answer.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from organ.graph.errors import GraphError
from organ.internal.concept_index import ConceptIndex, Query, normalize_term

PRECISIONS = ("year", "month", "day")
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
    "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_ISO_YEAR = re.compile(r"(\d{4})")
_ISO_MONTH = re.compile(r"(\d{4})-(\d{2})")
_ISO_DAY = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_NAME_MONTH = re.compile(r"([A-Za-z]+)\.?,?\s+(\d{4})")
_DAY_MONTH_YEAR = re.compile(r"(\d{1,2})\s+([A-Za-z]+)\.?,?\s+(\d{4})")
_MONTH_DAY_YEAR = re.compile(r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})")

_SECRET_WORDS = re.compile(
    r"password|passwd|passcode|\bpin\b|secret|\btoken|api[ _-]?key|private[ _-]?key"
    r"|credential|\bssn\b|social security|credit card|card number|\bcvv\b|\botp\b"
    r"|one[ -]time (?:code|password)|recovery code|seed phrase", re.IGNORECASE)
_SECRET_SHAPES = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:sk|pk|ghp|gho|xox[abprs]|AKIA|ASIA)[-_][A-Za-z0-9_-]{8,}"),
    re.compile(r"\beyJ[\w-]{5,}\.[\w-]{5,}\.[\w-]{5,}"),
    re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),
)


class FactError(GraphError):
    """A fact operation was refused. `reason` is a snake_case code."""


@dataclass(frozen=True)
class StatedDate:
    """A date as the text states it. `value` keeps only the stated parts: "2019", "2019-03"."""

    text: str
    precision: str
    value: str

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ValueError("precision must be year, month or day")


@dataclass(frozen=True)
class Span:
    """Character span in the source sentence. `text` is always sentence[start:end]."""

    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Extraction:
    """One candidate triple from the injected extractor (the future model head).

    Contract: `value` and `when` (if given) must occur verbatim in the sentence. If `value`
    occurs more than once, the extractor must give `value_at`, the character offset it means.
    """

    subject: str
    attribute: str
    value: str
    when: str | None = None
    value_at: int | None = None


@dataclass(frozen=True)
class Fact:
    id: str
    subject: str
    attribute: str
    value: str
    when: StatedDate | None
    source: Span
    sentence: str
    created: str
    supersedes: str | None


@dataclass(frozen=True)
class Answer:
    """Outcome of FactStore.recall. `fact` is set when found, `candidates` when ambiguous."""

    status: str
    fact: Fact | None = None
    candidates: tuple[Fact, ...] = ()


ExtractFn = Callable[[str], list[Extraction]]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def parse_stated_date(text: str) -> StatedDate:
    """Read a date exactly as written, keeping only the precision it states."""
    if not isinstance(text, str):
        raise FactError("bad_date", "date must be a string")
    raw = text.strip()
    if match := _ISO_DAY.fullmatch(raw):
        return _day(raw, *(int(g) for g in match.groups()))
    if match := _ISO_MONTH.fullmatch(raw):
        return _month(raw, int(match.group(1)), int(match.group(2)))
    if match := _ISO_YEAR.fullmatch(raw):
        return StatedDate(raw, "year", match.group(1))
    if match := _NAME_MONTH.fullmatch(raw):
        return _month(raw, int(match.group(2)), _month_number(match.group(1), raw))
    if match := _DAY_MONTH_YEAR.fullmatch(raw):
        month = _month_number(match.group(2), raw)
        return _day(raw, int(match.group(3)), month, int(match.group(1)))
    if match := _MONTH_DAY_YEAR.fullmatch(raw):
        month = _month_number(match.group(1), raw)
        return _day(raw, int(match.group(3)), month, int(match.group(2)))
    raise FactError("bad_date", f"{raw!r} is not a date this memory can keep exactly")


def _month_number(name: str, raw: str) -> int:
    number = _MONTHS.get(name.casefold())
    if number is None:
        raise FactError("bad_date", f"{raw!r} has no known month name")
    return number


def _month(raw: str, year: int, month: int) -> StatedDate:
    if not 1 <= month <= 12:
        raise FactError("bad_date", f"{raw!r} has month {month}")
    return StatedDate(raw, "month", f"{year:04d}-{month:02d}")


def _day(raw: str, year: int, month: int, day: int) -> StatedDate:
    try:
        stated = datetime.date(year, month, day)
    except ValueError as error:
        raise FactError("bad_date", f"{raw!r} is not a real calendar day") from error
    return StatedDate(raw, "day", stated.isoformat())


def looks_secret(*texts: str) -> bool:
    """True when any text names a secret kind, has a token shape, or has an opaque word."""
    for text in texts:
        if _SECRET_WORDS.search(text) or any(p.search(text) for p in _SECRET_SHAPES):
            return True
        for word in text.split():
            if len(word) >= 20 and re.search(r"[A-Za-z]", word) and re.search(r"\d", word):
                return True
    return False


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise FactError("wrong_type", f"{name} must be a string")
    if not value.strip():
        raise FactError("empty_value", f"{name} must be non-empty")
    return value.strip()


def _locate(sentence: str, literal: str, at: int | None, name: str) -> Span:
    if at is not None:
        if isinstance(at, bool) or not isinstance(at, int) or at < 0:
            raise FactError("not_substring", f"{name} offset must be a non-negative int")
        if not sentence.startswith(literal, at):
            raise FactError("not_substring", f"{name} {literal!r} is not at offset {at}")
        return Span(at, at + len(literal), literal)
    count = sentence.count(literal)
    if count == 0:
        raise FactError("not_substring", f"{name} {literal!r} is not in the sentence")
    if count > 1:
        raise FactError("ambiguous_span", f"{name} {literal!r} occurs {count} times")
    start = sentence.index(literal)
    return Span(start, start + len(literal), literal)


class FactStore:
    """In-memory, append-only fact memory. Superseded facts stay in history."""

    def __init__(self, clock: Callable[[], str] | None = None,
                 index: ConceptIndex | None = None) -> None:
        self._clock = clock if clock is not None else _utc_now
        self._index = index
        self._facts: dict[str, Fact] = {}
        self._superseded_by: dict[str, str] = {}
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"fact_{self._counter}"

    def _current(self) -> list[Fact]:
        return [f for fid, f in self._facts.items() if fid not in self._superseded_by]

    def _prepare(self, extraction: Extraction, sentence: str, name: str = "") -> dict[str, Any]:
        """Validate one candidate against its sentence. Returns the fields for a Fact."""
        if not isinstance(extraction, Extraction):
            raise FactError("wrong_type", "candidate must be an Extraction")
        subject = _require_text(extraction.subject, "subject")
        attribute = _require_text(extraction.attribute, "attribute")
        value = _require_text(extraction.value, "value")
        if not normalize_term(subject) or not normalize_term(attribute):
            raise FactError("empty_value", "subject and attribute need at least one word")
        if looks_secret(subject, attribute, value, sentence):
            raise FactError("secret", "this looks like a secret and is not stored")
        span = _locate(sentence, value, extraction.value_at, "value")
        when = None
        if extraction.when is not None:
            literal = _require_text(extraction.when, "when")
            _locate(sentence, literal, None, "when")
            when = parse_stated_date(literal)
        return {"subject": subject, "attribute": attribute, "value": value, "when": when,
                "source": span}

    def _check_key_free(self, subject: str, attribute: str, ignore: str | None = None) -> None:
        key = (normalize_term(subject), normalize_term(attribute))
        for fact in self._current():
            if fact.id == ignore:
                continue
            if (normalize_term(fact.subject), normalize_term(fact.attribute)) == key:
                raise FactError("exists", f"{fact.id} already holds this subject and attribute; "
                                          "change it with update()")

    def _add(self, fields: dict[str, Any], sentence: str, supersedes: str | None) -> Fact:
        fact = Fact(id=self._next_id(), subject=fields["subject"],
                    attribute=fields["attribute"], value=fields["value"],
                    when=fields["when"], source=fields["source"], sentence=sentence,
                    created=self._clock(), supersedes=supersedes)
        if self._index is not None:
            self._index.add(fact.id, fact.subject, fact.attribute)
        self._facts[fact.id] = fact
        return fact

    def save(self, extraction: Extraction, sentence: str) -> Fact:
        """Store one fact from one sentence. Refuses secrets, empty values and duplicates."""
        return self.save_candidates([extraction], sentence)[0]

    def save_candidates(self, candidates: list[Extraction], sentence: str) -> list[Fact]:
        """Store several candidates from one sentence, all or none."""
        if not isinstance(sentence, str) or not sentence.strip():
            raise FactError("empty_value", "sentence must be non-empty")
        if not isinstance(candidates, list):
            raise FactError("wrong_type", "candidates must be a list")
        prepared = [self._prepare(c, sentence) for c in candidates]
        seen: list[tuple[str, str]] = []
        for fields in prepared:
            key = (normalize_term(fields["subject"]), normalize_term(fields["attribute"]))
            if key in seen:
                raise FactError("duplicate_in_batch", "two candidates share a subject and "
                                                      "attribute; they are one fact or an error")
            seen.append(key)
            self._check_key_free(fields["subject"], fields["attribute"])
        saved: list[Fact] = []
        try:
            for fields in prepared:
                saved.append(self._add(fields, sentence, None))
        except GraphError:
            for fact in saved:
                if self._index is not None:
                    self._index.remove(fact.id)
                del self._facts[fact.id]
            self._counter -= len(saved)
            raise
        return saved

    def save_sentence(self, sentence: str, extract: ExtractFn) -> list[Fact]:
        """Run the injected extractor on the sentence, then store its candidates."""
        if not callable(extract):
            raise FactError("wrong_type", "extract must be callable")
        return self.save_candidates(extract(sentence), sentence)

    def update(self, fact_id: str, extraction: Extraction, sentence: str,
               confirmed: bool) -> Fact:
        """Replace a fact's value or date. Needs confirmed=True. Old version stays in history."""
        if confirmed is not True:
            raise FactError("needs_confirmation", "update needs confirmed=True from the user")
        old = self._facts.get(fact_id)
        if old is None:
            raise FactError("unknown_fact", f"{fact_id} does not exist")
        if fact_id in self._superseded_by:
            raise FactError("not_current", f"{fact_id} was already replaced")
        fields = self._prepare(extraction, sentence)
        if (normalize_term(fields["subject"]), normalize_term(fields["attribute"])) != (
                normalize_term(old.subject), normalize_term(old.attribute)):
            raise FactError("key_changed", "update may change the value or date, not the "
                                           "subject or attribute")
        if self._index is not None:
            self._index.remove(old.id)
        try:
            new = self._add(fields, sentence, old.id)
        except GraphError:
            if self._index is not None:
                self._index.add(old.id, old.subject, old.attribute)
            raise
        self._superseded_by[old.id] = new.id
        return new

    def list_all(self, include_superseded: bool = False) -> list[Fact]:
        """Facts in creation order. Superseded versions only when asked."""
        if include_superseded:
            return list(self._facts.values())
        return self._current()

    def history(self, fact_id: str) -> list[Fact]:
        """Every version of the fact's chain, oldest first."""
        if fact_id not in self._facts:
            raise FactError("unknown_fact", f"{fact_id} does not exist")
        root = self._facts[fact_id]
        while root.supersedes is not None:
            root = self._facts[root.supersedes]
        chain = [root]
        while chain[-1].id in self._superseded_by:
            chain.append(self._facts[self._superseded_by[chain[-1].id]])
        return chain

    def recall(self, question: str, query: Query) -> Answer:
        """Answer a question about a current fact, or say it is ambiguous or missing."""
        if self._index is None:
            raise FactError("no_index", "recall needs a ConceptIndex")
        result = self._index.lookup(question, query)
        if result.status == "found":
            return Answer("found", fact=self._facts[result.fact_id])
        if result.status == "ambiguous":
            return Answer("ambiguous", candidates=tuple(self._facts[f] for f in result.candidates))
        return Answer("missing")
