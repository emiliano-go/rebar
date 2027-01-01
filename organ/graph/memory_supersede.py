"""Temporal memory superseding, 2-hop alias expansion, and deterministic KV store.

# Proven in proofs/RebarWriter.lean

All live/reverted state transitions are backed by append-only ``TurnGraph``
commits so that superseded facts and deleted KV entries are reverted
(``live = false``) and can never be emitted by the graph-bound writer
(``reverted_never_allowed`` in ``proofs/RebarWriter.lean``).
"""
from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from typing import Any

from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


def _norm_key(text: str) -> str:
    return text.strip().lower()


def _contains_term(text_lower: str, term_lower: str) -> bool:
    """Return True if ``term_lower`` appears in ``text_lower`` at word boundaries."""
    if not term_lower:
        return False
    start = 0
    n = len(text_lower)
    m = len(term_lower)
    while True:
        idx = text_lower.find(term_lower, start)
        if idx == -1:
            return False
        left_ok = idx == 0 or not text_lower[idx - 1].isalnum()
        right_pos = idx + m
        right_ok = right_pos == n or not text_lower[right_pos].isalnum()
        if left_ok and right_ok:
            return True
        start = idx + 1


class TemporalMemoryStore:
    """TurnGraph-backed temporal fact store with strict superseding.

    Every ``upsert_fact`` appends a live ``evidence`` node to ``TurnGraph`` and
    reverts any prior live node for the same ``(entity, attribute)`` so that
    only the latest fact remains live (aligned with ``reverted_never_allowed``
    in ``proofs/RebarWriter.lean``).
    """

    def __init__(self, graph: TurnGraph | None = None) -> None:
        self._graph: TurnGraph | None = graph

    @property
    def graph(self) -> TurnGraph | None:
        return self._graph

    def upsert_fact(
        self,
        entity: str,
        attribute: str,
        value: Any,
        graph: TurnGraph,
        *,
        ts: float | int | str | None = None,
        for_: str = "",
        move: str = "memory_supersede",
    ) -> str:
        """Record a live fact in ``graph`` and supersede any prior live node for ``(entity, attribute)``."""
        self._graph = graph
        entity_clean = entity.strip()
        attr_clean = attribute.strip()
        entity_key = _norm_key(entity_clean)
        attr_key = _norm_key(attr_clean)
        ts_val = time.time() if ts is None else ts

        prior_ids: list[str] = []
        for nid, node in list(graph.nodes(live_only=True).items()):
            if node["kind"] != "evidence":
                continue
            data = node["data"]
            if data.get("subtype") != "temporal_fact":
                continue
            if data.get("entity_key") == entity_key and data.get("attribute_key") == attr_key:
                prior_ids.append(nid)

        for old_nid in prior_ids:
            graph.revert(
                old_nid,
                reason=f"superseded {entity_key}.{attr_key}",
                move=move,
            )

        return graph.add(
            "evidence",
            {
                "subtype": "temporal_fact",
                "status": "done",
                "entity": entity_clean,
                "entity_key": entity_key,
                "attribute": attr_clean,
                "attribute_key": attr_key,
                "value": value,
                "ts": ts_val,
                "supersedes": prior_ids,
                "surface": f"{entity_clean}.{attr_clean} = {value}",
                "move": move,
            },
            move=move,
            for_=for_,
        )

    def query_live_facts(
        self,
        entity: str = "",
        attribute: str = "",
        *,
        graph: TurnGraph | None = None,
    ) -> list[dict[str, Any]]:
        """Return only currently live (non-superseded) facts matching optional filters."""
        target_graph = graph if graph is not None else self._graph
        if target_graph is None:
            return []

        entity_key = _norm_key(entity) if entity else ""
        attr_key = _norm_key(attribute) if attribute else ""

        results: list[dict[str, Any]] = []
        for nid, node in target_graph.nodes(live_only=True).items():
            if node["kind"] != "evidence":
                continue
            data = node["data"]
            if data.get("subtype") != "temporal_fact":
                continue
            if entity_key and data.get("entity_key") != entity_key:
                continue
            if attr_key and data.get("attribute_key") != attr_key:
                continue
            results.append(
                {
                    "node_id": nid,
                    "entity": data["entity"],
                    "attribute": data["attribute"],
                    "value": data["value"],
                    "ts": data.get("ts"),
                    "supersedes": list(data.get("supersedes", ())),
                }
            )
        return results


def _extract_alias_pairs(
    profile: UserProfileStore | None,
    alias_map: Mapping[str, str] | Iterable[tuple[str, str]] | TurnGraph | None,
) -> dict[str, tuple[str, str]]:
    """Collect normalized ``alias_lower -> (display_alias, target)`` pairs."""
    pairs: dict[str, tuple[str, str]] = {}

    if profile is not None:
        for pref in profile.prefs.values():
            if not pref.active or pref.kind != "alias":
                continue
            if "=" in pref.value:
                lhs, rhs = pref.value.split("=", 1)
                lhs_s, rhs_s = lhs.strip(), rhs.strip()
                if lhs_s and rhs_s:
                    pairs[_norm_key(lhs_s)] = (lhs_s, rhs_s)

    if alias_map is None:
        return pairs

    if isinstance(alias_map, TurnGraph):
        for node in alias_map.nodes(live_only=True).values():
            if node["kind"] != "evidence":
                continue
            data = node["data"]
            subtype = data.get("subtype")
            if subtype == "profile" and data.get("profile_kind") == "alias":
                surface = str(data.get("surface", ""))
                if "=" in surface:
                    lhs, rhs = surface.split("=", 1)
                    lhs_s, rhs_s = lhs.strip(), rhs.strip()
                    if lhs_s and rhs_s:
                        pairs[_norm_key(lhs_s)] = (lhs_s, rhs_s)
            elif subtype == "temporal_fact" and data.get("attribute_key") == "alias":
                lhs_s = str(data.get("entity", "")).strip()
                rhs_s = str(data.get("value", "")).strip()
                if lhs_s and rhs_s:
                    pairs[_norm_key(lhs_s)] = (lhs_s, rhs_s)
    elif isinstance(alias_map, Mapping):
        for k, v in alias_map.items():
            lhs_s, rhs_s = str(k).strip(), str(v).strip()
            if lhs_s and rhs_s:
                pairs[_norm_key(lhs_s)] = (lhs_s, rhs_s)
    else:
        for k, v in alias_map:
            lhs_s, rhs_s = str(k).strip(), str(v).strip()
            if lhs_s and rhs_s:
                pairs[_norm_key(lhs_s)] = (lhs_s, rhs_s)

    return pairs


def expand_query_aliases(
    query: str,
    profile: UserProfileStore | None,
    alias_map: Mapping[str, str] | Iterable[tuple[str, str]] | TurnGraph | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Perform 2-hop alias/entity expansion on ``query``.

    Uses active ``kind="alias"`` entries from ``UserProfileStore`` and optional
    ``alias_map`` (a dict, iterable of ``(alias, target)`` pairs, or live
    ``TurnGraph``) so indirect queries (e.g. ``"sister's birthday"`` when
    ``"sister = Lau"``) resolve before retrieval.

    Returns ``(expanded_query, applied_pairs)``.
    """
    pairs = _extract_alias_pairs(profile, alias_map)
    if not pairs or not query.strip():
        return query, []

    # Sort longest alias first to prefer specific multi-word aliases.
    ordered_keys = sorted(pairs.keys(), key=len, reverse=True)

    applied: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    hop1_targets: list[str] = []

    query_lower = query.lower()
    for alias_key in ordered_keys:
        if _contains_term(query_lower, alias_key):
            disp_alias, target = pairs[alias_key]
            applied.append((disp_alias, target))
            seen_keys.add(alias_key)
            hop1_targets.append(target)

    # Hop 2: expand any targets introduced in hop 1.
    for target in hop1_targets:
        target_lower = target.lower()
        for alias_key in ordered_keys:
            if alias_key in seen_keys:
                continue
            if _contains_term(target_lower, alias_key):
                disp_alias, hop2_target = pairs[alias_key]
                applied.append((disp_alias, hop2_target))
                seen_keys.add(alias_key)

    if not applied:
        return query, []

    resolved_targets: list[str] = []
    for _, target in applied:
        if target not in resolved_targets:
            resolved_targets.append(target)

    expanded = f"{query} ({', '.join(resolved_targets)})"
    return expanded, applied


class DeterministicKVStore:
    """Deterministic key-value store backed by append-only ``TurnGraph`` commits."""

    def __init__(self, graph: TurnGraph | None = None) -> None:
        self.graph: TurnGraph = graph if graph is not None else TurnGraph()

    def _live_nodes_for_key(self, key: str) -> list[tuple[str, dict[str, Any]]]:
        matches: list[tuple[str, dict[str, Any]]] = []
        for nid, node in self.graph.nodes(live_only=True).items():
            if node["kind"] != "evidence":
                continue
            data = node["data"]
            if data.get("subtype") == "kv_entry" and data.get("key") == key:
                matches.append((nid, node))
        return matches

    def kv_put(
        self,
        key: str,
        value: Any,
        *,
        for_: str = "",
        move: str = "kv_put",
    ) -> str:
        """Store ``value`` under ``key``, reverting any prior live entry for ``key``."""
        for old_nid, _ in self._live_nodes_for_key(key):
            self.graph.revert(old_nid, reason=f"kv_put overwrite {key}", move=move)

        return self.graph.add(
            "evidence",
            {
                "subtype": "kv_entry",
                "status": "done",
                "key": key,
                "value": value,
                "surface": f"{key} = {value}",
                "move": move,
            },
            move=move,
            for_=for_,
        )

    def kv_get(self, key: str, default: Any = None) -> Any:
        """Return the live value for ``key``, or ``default`` if absent/deleted."""
        matches = self._live_nodes_for_key(key)
        if not matches:
            return default
        return matches[-1][1]["data"]["value"]

    def kv_delete(self, key: str, *, move: str = "kv_delete") -> bool:
        """Mark all live entries for ``key`` as reverted (non-live). Returns True if any existed."""
        matches = self._live_nodes_for_key(key)
        if not matches:
            return False
        for nid, _ in matches:
            self.graph.revert(nid, reason=f"kv_delete {key}", move=move)
        return True

    def kv_list(self, prefix: str = "") -> dict[str, Any]:
        """Return a dict of all currently live key-value pairs matching ``prefix``."""
        out: dict[str, Any] = {}
        for node in self.graph.nodes(live_only=True).values():
            if node["kind"] != "evidence":
                continue
            data = node["data"]
            if data.get("subtype") != "kv_entry":
                continue
            k = data["key"]
            if prefix and not k.startswith(prefix):
                continue
            out[k] = data["value"]
        return out
