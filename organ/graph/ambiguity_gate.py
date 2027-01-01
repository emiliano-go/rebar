# Proven in proofs/RebarWriter.lean
"""General, language-agnostic AmbiguityGate driven by MCP schemas, TurnGraph collisions, and JEPA margins.

Zero hardcoded English keyword lists. Ambiguity is detected purely from structured
signals:
1. Missing required parameters in an MCP tool's JSON schema.
2. Competing live candidate nodes in ``TurnGraph`` for the same entity/slot.
3. Near-tied move scores (margin below threshold) from ``SharedJEPAOrgans``.

Before asking the user, checks ``UserProfileStore`` so previously answered
choices resolve silently. Once answered, ``resolve_and_remember`` persists the
choice so the same ambiguity is never asked twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


@dataclass(frozen=True)
class AmbiguityItem:
    """One structured ambiguity detected from schema, graph, or scorer margin."""

    key: str
    kind: str  # "missing_schema_param" | "graph_collision" | "low_score_margin"
    question: str
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class AmbiguityCheckResult:
    """Outcome of structured ambiguity detection."""

    resolved_from_profile: dict[str, str]
    unresolved: tuple[AmbiguityItem, ...]
    clarifying_question: str | None
    node_ids: tuple[str, ...]

    @property
    def is_ambiguous(self) -> bool:
        return len(self.unresolved) > 0


class AmbiguityGate:
    """Language-agnostic ambiguity detector backed by ``UserProfileStore`` and ``TurnGraph``."""

    def __init__(self, profile: UserProfileStore) -> None:
        self.profile = profile

    @staticmethod
    def _profile_key(ambiguity_key: str) -> str:
        return f"ambiguity:{ambiguity_key.strip().lower()}"

    def _lookup_profile(self, ambiguity_key: str) -> str | None:
        pref = self.profile.prefs.get(self._profile_key(ambiguity_key))
        if pref and pref.active and pref.value.strip():
            return pref.value.strip()
        return None

    def check_mcp_schema(
        self,
        tool_name: str,
        schema: Mapping[str, Any],
        provided_args: Mapping[str, Any],
        graph: TurnGraph,
        *,
        for_: str = "",
        move: str = "ambiguity_gate",
    ) -> AmbiguityCheckResult:
        """Detect missing required parameters in any MCP tool's JSON schema."""
        required = list(schema.get("required") or ())
        props = schema.get("properties") or {}
        resolved_from_profile: dict[str, str] = {}
        unresolved: list[AmbiguityItem] = []
        node_ids: list[str] = []

        for param in required:
            val = provided_args.get(param)
            if val is not None and str(val).strip() != "":
                continue
            amb_key = f"mcp:{tool_name}:{param}"
            saved = self._lookup_profile(amb_key)
            if saved is not None:
                resolved_from_profile[param] = saved
                node_ids.append(
                    graph.add(
                        "evidence",
                        {
                            "subtype": "ambiguity_resolved_from_profile",
                            "key": amb_key,
                            "param": param,
                            "value": saved,
                        },
                        move=move,
                        for_=for_,
                    )
                )
                continue

            prop_spec = props.get(param) or {}
            enum_opts = tuple(str(x) for x in (prop_spec.get("enum") or ()))
            desc = str(prop_spec.get("description") or "").strip()
            opts_hint = f" ({', '.join(enum_opts)})" if enum_opts else ""
            desc_hint = f": {desc}" if desc else ""
            question = f"Missing required parameter '{param}' for tool '{tool_name}'{opts_hint}{desc_hint}."
            item = AmbiguityItem(
                key=amb_key,
                kind="missing_schema_param",
                question=question,
                candidates=enum_opts,
            )
            unresolved.append(item)
            node_ids.append(
                graph.add(
                    "miss",
                    {
                        "subtype": "ambiguity",
                        "kind": item.kind,
                        "key": item.key,
                        "param": param,
                        "tool": tool_name,
                        "candidates": list(enum_opts),
                        "question": question,
                    },
                    move=move,
                    for_=for_,
                )
            )

        return AmbiguityCheckResult(
            resolved_from_profile=resolved_from_profile,
            unresolved=tuple(unresolved),
            clarifying_question=unresolved[0].question if unresolved else None,
            node_ids=tuple(node_ids),
        )

    def check_graph_collision(
        self,
        slot_key: str,
        candidates: Sequence[str],
        graph: TurnGraph,
        *,
        for_: str = "",
        move: str = "ambiguity_gate",
    ) -> AmbiguityCheckResult:
        """Detect competing live candidates in ``TurnGraph`` for the same entity/slot."""
        unique = tuple(dict.fromkeys(str(c).strip() for c in candidates if str(c).strip()))
        if len(unique) <= 1:
            return AmbiguityCheckResult({}, (), None, ())

        amb_key = f"collision:{slot_key.strip().lower()}"
        saved = self._lookup_profile(amb_key)
        if saved is not None and saved in unique:
            nid = graph.add(
                "evidence",
                {
                    "subtype": "ambiguity_resolved_from_profile",
                    "key": amb_key,
                    "value": saved,
                },
                move=move,
                for_=for_,
            )
            return AmbiguityCheckResult({slot_key: saved}, (), None, (nid,))

        question = f"Multiple candidates match '{slot_key}': {', '.join(unique)}. Which one?"
        item = AmbiguityItem(
            key=amb_key,
            kind="graph_collision",
            question=question,
            candidates=unique,
        )
        nid = graph.add(
            "miss",
            {
                "subtype": "ambiguity",
                "kind": item.kind,
                "key": item.key,
                "candidates": list(unique),
                "question": question,
            },
            move=move,
            for_=for_,
        )
        return AmbiguityCheckResult({}, (item,), question, (nid,))

    def check_score_margin(
        self,
        decision_key: str,
        scores: Mapping[str, float],
        graph: TurnGraph,
        *,
        min_margin: float = 0.15,
        for_: str = "",
        move: str = "ambiguity_gate",
    ) -> AmbiguityCheckResult:
        """Detect near-tied top-2 scores from ``SharedJEPAOrgans`` or any scorer."""
        if len(scores) < 2:
            return AmbiguityCheckResult({}, (), None, ())
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top1_name, top1_val = ranked[0]
        top2_name, top2_val = ranked[1]
        if (top1_val - top2_val) >= min_margin:
            return AmbiguityCheckResult({}, (), None, ())

        amb_key = f"margin:{decision_key.strip().lower()}"
        saved = self._lookup_profile(amb_key)
        if saved is not None and saved in (top1_name, top2_name):
            nid = graph.add(
                "evidence",
                {
                    "subtype": "ambiguity_resolved_from_profile",
                    "key": amb_key,
                    "value": saved,
                },
                move=move,
                for_=for_,
            )
            return AmbiguityCheckResult({decision_key: saved}, (), None, (nid,))

        question = f"Close choice for '{decision_key}': '{top1_name}' vs '{top2_name}'. Which should be used?"
        item = AmbiguityItem(
            key=amb_key,
            kind="low_score_margin",
            question=question,
            candidates=(top1_name, top2_name),
        )
        nid = graph.add(
            "miss",
            {
                "subtype": "ambiguity",
                "kind": item.kind,
                "key": item.key,
                "candidates": [top1_name, top2_name],
                "margin": round(top1_val - top2_val, 4),
                "question": question,
            },
            move=move,
            for_=for_,
        )
        return AmbiguityCheckResult({}, (item,), question, (nid,))

    def resolve_and_remember(
        self,
        ambiguity_key: str,
        value: str,
        graph: TurnGraph,
        *,
        for_: str = "",
        move: str = "ambiguity_gate",
    ) -> str:
        """Persist a user resolution to ``UserProfileStore`` and commit to ``TurnGraph``."""
        clean_val = value.strip()
        self.profile.remember(
            self._profile_key(ambiguity_key),
            clean_val,
            role_tokens=["ambiguity", ambiguity_key.strip().lower()],
            kind="constraint",
            context=ambiguity_key.strip().lower(),
            weight=2.0,
        )
        return graph.add(
            "evidence",
            {
                "subtype": "ambiguity_resolved",
                "key": ambiguity_key,
                "value": clean_val,
            },
            move=move,
            for_=for_,
        )
