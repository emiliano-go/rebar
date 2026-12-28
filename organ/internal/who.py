"""Who is meant: one resolver for people, the assistant and things mentioned earlier.

Surface forms are single words or short phrases, never sentences.
- First person ("I", "me", "my", "mine", "myself") means the speaker, exactly.
- Second person ("you", "your", "yours", "yourself") means the assistant, exactly.
- Third-person pronouns and "it"/"that"/"this" are candidates from recent mentions. They go
  through `references.resolve`: recency decay, an injected scorer, and a margin. A tie within the
  margin is "ambiguous"; nothing is picked.
- "my <relation>" resolves through a relation fact (speaker, relation) whose value is an entity
  reference. A missing or conflicting relation is reported, never guessed.

Mentions are a Ledger whose entries hold entity ids as text. The caller supplies the speaker and
assistant ids; this module never reads the clock or the conversation.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from organ.graph.errors import GraphError
from organ.internal import references
from organ.internal.factset import FactSet, Lookup, normalize_attribute
from organ.internal.ledger import Ledger

FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself"})
SECOND_PERSON = frozenset({"you", "your", "yours", "yourself"})
THIRD_PERSON = frozenset({"he", "she", "they", "him", "her", "them", "his", "hers", "their",
                          "theirs", "it", "its", "that", "this"})
STATUSES = ("resolved", "ambiguous", "missing", "conflict", "failed")
_SPACE_RE = re.compile(r"\s+")


class WhoError(GraphError):
    """A who request is malformed. `reason` is a snake_case code."""


@dataclass(frozen=True)
class Who:
    """Outcome of a resolution. `entity` is set only when status is "resolved"."""

    status: str
    surface: str
    entity: str | None = None
    source: str = ""
    candidates: tuple[str, ...] = ()
    missing: tuple[str, str] | None = None
    evidence: tuple[str, ...] = ()
    reason: str = ""


def _surface(surface: object) -> str:
    if not isinstance(surface, str):
        raise WhoError("wrong_type", "surface must be text")
    norm = _SPACE_RE.sub(" ", surface.strip().lower())
    if not norm:
        raise WhoError("empty_value", "surface must be non-empty")
    return norm


def _entity(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WhoError("empty_value", f"{name} must be a non-empty entity id")
    return value


def resolve(surface: object, *, speaker: str, assistant: str, mentions: Ledger,
            scorer: references.Scorer | None = None,
            margin: float = references.DEFAULT_MARGIN) -> Who:
    """Resolve a pronoun or a person word. Phrases with "my" go through `resolve_my`."""
    speaker = _entity(speaker, "speaker")
    assistant = _entity(assistant, "assistant")
    norm = _surface(surface)
    if norm in FIRST_PERSON:
        return Who("resolved", norm, entity=speaker, source="speaker")
    if norm in SECOND_PERSON:
        return Who("resolved", norm, entity=assistant, source="assistant")
    if norm not in THIRD_PERSON:
        return Who("failed", norm, reason="not_a_reference")
    try:
        found = references.resolve(norm, mentions, None, margin=margin, scorer=scorer)
    except references.ReferenceRequestError as exc:
        raise WhoError(exc.reason, exc.message) from exc
    if found.status == "done":
        return Who("resolved", norm, entity=found.referent.value, source="mention",
                   evidence=(found.referent.entry_id,))
    if found.status == "ambiguous":
        return Who("ambiguous", norm, source="mention",
                   candidates=tuple(r.value for r in found.candidates),
                   evidence=tuple(r.entry_id for r in found.candidates), reason=found.reason)
    if found.status == "missing":
        return Who("missing", norm, source="mention", reason=found.reason)
    return Who("failed", norm, source="mention", reason=found.reason)


def resolve_my(phrase: object, *, speaker: str, facts: FactSet,
               as_of: datetime.date | None = None) -> Who:
    """Resolve "my <relation>" through the relation fact (speaker, relation)."""
    speaker = _entity(speaker, "speaker")
    norm = _surface(phrase)
    if not norm.startswith("my "):
        raise WhoError("not_possessive", "phrase must start with 'my '")
    relation = norm[3:].strip()
    try:
        attribute = normalize_attribute(relation)
    except GraphError as exc:
        raise WhoError("invalid_relation", exc.message) from exc
    lookup: Lookup = facts.lookup(speaker, attribute, as_of)
    evidence = lookup.ids
    if lookup.status == "missing":
        return Who("missing", norm, source="relation", missing=(speaker, attribute))
    if lookup.status == "conflict":
        return Who("conflict", norm, source="relation", evidence=evidence,
                   candidates=tuple(f.value.value for f in lookup.facts
                                    if f.value.vtype == "entity"))
    if lookup.value.vtype != "entity":
        return Who("failed", norm, source="relation", evidence=evidence,
                   reason="relation_not_entity")
    return Who("resolved", norm, entity=lookup.value.value, source="relation", evidence=evidence)


def as_mapping(who: Who) -> Mapping[str, Any]:
    """JSON-compatible view of a resolution."""
    return {"status": who.status, "surface": who.surface, "entity": who.entity,
            "source": who.source, "candidates": list(who.candidates),
            "missing": list(who.missing) if who.missing else None,
            "evidence": list(who.evidence), "reason": who.reason}
