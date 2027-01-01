# Proven in proofs/RebarWriter.lean
"""Explicit ambiguity detector wired to ``UserProfileStore`` and ``TurnGraph``.

Detects underspecified parameters or choices (such as missing framework,
database, currency, or target branch), checks ``UserProfileStore`` first so
previously answered choices resolve silently, and otherwise commits an
``ambiguity`` node to ``TurnGraph`` and returns a single crisp clarifying
question. Once answered, ``resolve_and_remember`` persists the choice to
``UserProfileStore`` so it is never asked twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from organ.graph.code_organ import _tokenize
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


@dataclass(frozen=True)
class AmbiguitySlot:
    """One potentially underspecified choice in a user request."""

    key: str
    question: str
    options: tuple[str, ...]
    context_tokens: tuple[str, ...]


@dataclass(frozen=True)
class AmbiguityCheckResult:
    """Outcome of checking a request for underspecified choices."""

    resolved: dict[str, str]
    resolved_from_profile: dict[str, str]
    unresolved_slot: AmbiguitySlot | None
    clarifying_question: str | None
    node_ids: tuple[str, ...]


DEFAULT_AMBIGUITY_SLOTS: tuple[AmbiguitySlot, ...] = (
    AmbiguitySlot(
        key="framework",
        question="Which web framework should be used (e.g. FastAPI, Flask, Django, Express)?",
        options=("fastapi", "flask", "django", "express", "nextjs", "actix", "axum", "gin"),
        context_tokens=("api", "backend", "server", "webapp", "service", "endpoint"),
    ),
    AmbiguitySlot(
        key="database",
        question="Which database should be used (e.g. PostgreSQL, SQLite, MySQL, MongoDB)?",
        options=("postgres", "postgresql", "sqlite", "mysql", "mongodb", "redis", "duckdb"),
        context_tokens=("database", "db", "storage", "persist", "schema", "migration", "table"),
    ),
    AmbiguitySlot(
        key="currency",
        question="Which currency should be used (e.g. USD, EUR, GBP, BRL)?",
        options=("usd", "eur", "gbp", "jpy", "brl", "cad", "aud"),
        context_tokens=("price", "billing", "invoice", "payment", "checkout", "subscription", "cost"),
    ),
    AmbiguitySlot(
        key="target_branch",
        question="Which target branch should be used (e.g. main, develop, staging)?",
        options=("main", "master", "develop", "staging", "release"),
        context_tokens=("merge", "branch", "pr", "pull_request", "deploy", "release"),
    ),
)


class AmbiguityGate:
    """Detects underspecified choices and remembers user resolutions."""

    def __init__(
        self,
        profile: UserProfileStore,
        slots: Sequence[AmbiguitySlot] = DEFAULT_AMBIGUITY_SLOTS,
    ) -> None:
        self.profile = profile
        self.slots: dict[str, AmbiguitySlot] = {s.key: s for s in slots}

    @staticmethod
    def _profile_key(slot_key: str) -> str:
        return f"ambiguity:{slot_key.strip().lower()}"

    def check(
        self,
        request_text: str,
        graph: TurnGraph,
        *,
        required_slots: Sequence[str] | None = None,
        for_node: str = "",
    ) -> AmbiguityCheckResult:
        """Check ``request_text`` for underspecified slots.

        Resolves from the request text first, then silently from
        ``UserProfileStore``. If a required slot remains unresolved, commits an
        ``ambiguity`` node to ``TurnGraph`` and returns a single crisp
        clarifying question.
        """
        tokens = set(_tokenize(request_text))
        if required_slots is not None:
            candidates = [self.slots[k] for k in required_slots if k in self.slots]
        else:
            candidates = [
                slot
                for slot in self.slots.values()
                if any(ct in tokens for ct in slot.context_tokens)
            ]

        resolved: dict[str, str] = {}
        resolved_from_profile: dict[str, str] = {}
        node_ids: list[str] = []

        for slot in candidates:
            in_request = next((opt for opt in slot.options if opt in tokens), None)
            if in_request is not None:
                resolved[slot.key] = in_request
                continue

            saved = self.profile.prefs.get(self._profile_key(slot.key))
            if saved is not None and saved.active and saved.value.strip():
                val = saved.value.strip()
                resolved[slot.key] = val
                resolved_from_profile[slot.key] = val
                nid = graph.add(
                    "evidence",
                    {
                        "kind": "ambiguity_resolved_from_profile",
                        "slot": slot.key,
                        "value": val,
                    },
                    move="ambiguity_gate",
                    for_=for_node,
                    reason=f"resolved {slot.key} silently from user profile",
                )
                node_ids.append(nid)
                continue

            nid = graph.add(
                "miss",
                {
                    "kind": "ambiguity",
                    "slot": slot.key,
                    "question": slot.question,
                    "options": list(slot.options),
                },
                move="ambiguity_gate",
                for_=for_node,
                reason=f"underspecified slot: {slot.key}",
            )
            node_ids.append(nid)
            return AmbiguityCheckResult(
                resolved=resolved,
                resolved_from_profile=resolved_from_profile,
                unresolved_slot=slot,
                clarifying_question=slot.question,
                node_ids=tuple(node_ids),
            )

        return AmbiguityCheckResult(
            resolved=resolved,
            resolved_from_profile=resolved_from_profile,
            unresolved_slot=None,
            clarifying_question=None,
            node_ids=tuple(node_ids),
        )

    def resolve_and_remember(
        self,
        slot_key: str,
        answer: str,
        graph: TurnGraph,
        *,
        for_node: str = "",
    ) -> str:
        """Persist an ambiguity answer to ``UserProfileStore`` and commit to ``TurnGraph``."""
        clean_key = slot_key.strip().lower()
        clean_answer = answer.strip()
        if not clean_key:
            raise ValueError("slot_key must not be empty")
        if not clean_answer:
            raise ValueError("answer must not be empty")

        self.profile.remember(
            self._profile_key(clean_key),
            clean_answer,
            role_tokens=["ambiguity", clean_key],
            kind="ambiguity_resolution",
            context=clean_key,
            weight=1.5,
        )
        return graph.add(
            "evidence",
            {
                "kind": "ambiguity_resolved",
                "slot": clean_key,
                "value": clean_answer,
            },
            move="ambiguity_gate",
            for_=for_node,
            reason=f"remembered ambiguity resolution for {clean_key}",
        )
