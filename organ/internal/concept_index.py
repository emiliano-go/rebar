"""Find the stored fact that a question asks about, by subject and attribute.

Two stages. Shortlist: the question and every stored "subject attribute" phrase are embedded
by an injected embed(list[str]) -> vectors, and the best cosine matches are kept. Structural
check: each shortlisted fact must match the query on BOTH subject and attribute. A term matches
when its normalized spelling is equal, when the tokens differ by at most one edit (words of 5+
letters only, so "wife" never matches "life"), or when an injected same-concept scorer is at
or above a threshold.

Result: "found" (exactly one structural match), "ambiguous" (several; the caller asks "did you
mean") or "missing". A related but different fact (sister for brother) is never returned.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from organ.graph.errors import GraphError

try:
    from ..policy_config import section as _policy_section
except ImportError:  # flat import path (script/test)
    from policy_config import section as _policy_section

_CONCEPT_POLICY = dict(_policy_section("concept_index") or {})

EmbedFn = Callable[[list[str]], list[list[float]]]
SameConceptFn = Callable[[str, str], float]

_TOKEN = re.compile(r"[a-z0-9]+")
_DETERMINERS = {"the", "a", "an", "my", "your", "his", "her", "their"}
_ABBREVIATIONS = {
    "fav": "favorite", "addr": "address", "pw": "password", "bday": "birthday",
    "num": "number", "tel": "telephone",
}
_SPELLING = {"centre": "center", "theatre": "theater", "metre": "meter"}
_OUR_EXCEPTIONS = {"our", "four", "hour", "your", "tour", "pour", "sour", "flour", "devour"}


class ConceptError(GraphError):
    """An index operation was rejected. `reason` is a snake_case code."""


@dataclass(frozen=True)
class Query:
    """A question's subject and attribute, as produced by the injected question parser."""

    subject: str
    attribute: str


@dataclass(frozen=True)
class Lookup:
    """Outcome of ConceptIndex.lookup. `candidates` is set only when status is ambiguous."""

    status: str
    fact_id: str | None = None
    candidates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in ("found", "ambiguous", "missing"):
            raise ValueError("status must be found, ambiguous or missing")


def _singular(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _american(token: str) -> str:
    if token in _SPELLING:
        return _SPELLING[token]
    if len(token) > 4 and token.endswith("our") and token not in _OUR_EXCEPTIONS:
        return token[:-3] + "or"
    return token.replace("ourite", "orite")


def _canonical(token: str) -> str:
    token = _american(_singular(token))
    return _ABBREVIATIONS.get(token, token)


def normalize_term(text: str) -> str:
    """Spelling key: case, accents, punctuation, possessive, determiners, plurals, British
    spellings and a few abbreviations are folded. "Dogs" -> "dog", "fav colour" -> "favorite
    color". Returns "" when nothing is left."""
    if not isinstance(text, str):
        raise ConceptError("wrong_type", "term must be a string")
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(c for c in folded if not unicodedata.combining(c)).casefold()
    tokens = [t for t in _TOKEN.findall(folded) if t != "s" and t not in _DETERMINERS]
    return " ".join(_canonical(t) for t in tokens)


def _edit_distance(first: str, second: str) -> int:
    """Optimal string alignment distance (insert, delete, substitute, adjacent swap)."""
    rows = len(first) + 1
    cols = len(second) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if first[i - 1] == second[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1,
                              table[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and first[i - 1] == second[j - 2] and first[i - 2] == second[j - 1]:
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    return table[-1][-1]


def _tokens_typo_equal(first: str, second: str) -> bool:
    """Same token count, each pair equal or one typo apart (5+ letters only)."""
    left, right = first.split(), second.split()
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a == b:
            continue
        if min(len(a), len(b)) < 5 or _edit_distance(a, b) > 1:
            return False
    return True


def term_matches(first: str, second: str, same_concept: SameConceptFn | None = None,
                 threshold: float = 1.0) -> bool:
    """True when two terms name the same concept by the three rules in the module docstring."""
    norm_a, norm_b = normalize_term(first), normalize_term(second)
    if not norm_a or not norm_b:
        raise ConceptError("empty_term", "a term has no words left after normalizing")
    if norm_a == norm_b or _tokens_typo_equal(norm_a, norm_b):
        return True
    if same_concept is None:
        return False
    score = same_concept(norm_a, norm_b)
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ConceptError("bad_score", "same_concept must return a finite number")
    return score >= threshold


def _check_vectors(vectors: object, count: int) -> list[list[float]]:
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ConceptError("bad_embedding", f"embedder must return {count} vectors")
    out: list[list[float]] = []
    dim: int | None = None
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise ConceptError("bad_embedding", "each embedding must be a non-empty list")
        if dim is None:
            dim = len(vector)
        if len(vector) != dim:
            raise ConceptError("bad_embedding", "embeddings differ in length")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                   and math.isfinite(x) for x in vector):
            raise ConceptError("bad_embedding", "embedding entries must be finite numbers")
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            raise ConceptError("bad_embedding", "embedding has zero length")
        out.append([x / norm for x in vector])
    return out


class ConceptIndex:
    """Shortlist by cosine, then keep only structural matches on subject and attribute."""

    # Defaults come from configs/runtime_policy.json (held-out sweep provenance).
    def __init__(self, embed: EmbedFn, same_concept: SameConceptFn | None = None,
                 same_concept_min: float | None = None,
                 shortlist_size: int | None = None,
                 shortlist_floor: float | None = None) -> None:
        if same_concept_min is None:
            same_concept_min = float(_CONCEPT_POLICY.get("same_concept_min", 1.0))
        if shortlist_size is None:
            shortlist_size = int(_CONCEPT_POLICY.get("shortlist_size", 3))
        if shortlist_floor is None:
            shortlist_floor = float(_CONCEPT_POLICY.get("shortlist_floor", 0.0))
        if not callable(embed):
            raise ConceptError("bad_config", "embed must be callable")
        if shortlist_size < 1:
            raise ConceptError("bad_config", "shortlist_size must be at least 1")
        self._embed = embed
        self._same_concept = same_concept
        self._same_concept_min = same_concept_min
        self._shortlist_size = shortlist_size
        self._shortlist_floor = shortlist_floor
        self._entries: dict[str, tuple[str, str, list[float]]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def _embed_one(self, text: str) -> list[float]:
        return _check_vectors(self._embed([text]), 1)[0]

    def add(self, fact_id: str, subject: str, attribute: str) -> None:
        """Index a stored fact under its subject and attribute."""
        if fact_id in self._entries:
            raise ConceptError("duplicate_id", f"{fact_id} is already indexed")
        if not normalize_term(subject) or not normalize_term(attribute):
            raise ConceptError("empty_term", "subject and attribute must have words")
        vector = self._embed_one(f"{subject} {attribute}")
        self._entries[fact_id] = (subject, attribute, vector)

    def remove(self, fact_id: str) -> None:
        """Drop a fact from the index. Unknown ids raise."""
        if fact_id not in self._entries:
            raise ConceptError("unknown_id", f"{fact_id} is not indexed")
        del self._entries[fact_id]

    def lookup(self, question: str, query: Query) -> Lookup:
        """Find the stored fact the question asks about, or say it is ambiguous or missing."""
        if not isinstance(question, str) or not question.strip():
            raise ConceptError("empty_question", "question must be non-empty")
        if not isinstance(query, Query):
            raise ConceptError("wrong_type", "query must be a Query")
        if not self._entries:
            return Lookup("missing")
        question_vec = self._embed_one(question)
        scored = []
        for fact_id, (_, _, vector) in self._entries.items():
            cosine = sum(a * b for a, b in zip(question_vec, vector))
            scored.append((cosine, fact_id))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        shortlist = [fid for cosine, fid in scored[:self._shortlist_size]
                     if cosine >= self._shortlist_floor]
        matches = [fid for fid in shortlist if self._structural_match(query, fid)]
        if not matches:
            return Lookup("missing")
        if len(matches) == 1:
            return Lookup("found", fact_id=matches[0])
        return Lookup("ambiguous", candidates=tuple(matches))

    def _structural_match(self, query: Query, fact_id: str) -> bool:
        subject, attribute, _ = self._entries[fact_id]
        return (term_matches(query.subject, subject, self._same_concept, self._same_concept_min)
                and term_matches(query.attribute, attribute, self._same_concept,
                                 self._same_concept_min))
