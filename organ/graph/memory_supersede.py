"""Temporal memory superseding, 2-hop alias expansion, and deterministic KV store.

# Proven in proofs/RebarWriter.lean

All live/reverted state transitions are backed by append-only ``TurnGraph``
commits so that superseded facts and deleted KV entries are reverted
(``live = false``) and can never be emitted by the graph-bound writer
(``reverted_never_allowed`` in ``proofs/RebarWriter.lean``).
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from typing import Any

from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore

_ANCHOR_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d %B, %Y",
    "%d %B %Y",
    "%B %d, %Y",
    "%B %d %Y",
    "%d %b, %Y",
    "%d %b %Y",
    "%b %d, %Y",
    "%b %d %Y",
    "%Y/%m/%d",
    "%m/%d/%Y",
)

_RELATIVE_DAY_OFFSETS = {
    "yesterday": -1,
    "today": 0,
    "tomorrow": 1,
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _parse_anchor_date(anchor_date: str) -> datetime | None:
    raw = anchor_date.strip()
    if not raw:
        return None
    for fmt in _ANCHOR_DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def _format_resolved_date(dt: datetime) -> str:
    return f"{dt.day} {dt.strftime('%B %Y')}"


def _split_word_segments(text: str) -> list[str]:
    """Split text into alternating alphanumeric word and non-word segments."""
    segments: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        is_alnum = text[i].isalnum()
        start = i
        i += 1
        while i < n and text[i].isalnum() == is_alnum:
            i += 1
        segments.append(text[start:i])
    return segments


def resolve_relative_dates(text: str, anchor_date: str) -> str:
    """Deterministically resolve relative date expressions against ``anchor_date``.

    Resolves ``yesterday``, ``tomorrow``, ``today``, and ``N days ago`` into
    exact dates formatted as ``"D Month YYYY"`` (e.g. ``"7 May 2023"``).
    """
    if not text:
        return text
    anchor = _parse_anchor_date(anchor_date)
    if anchor is None:
        return text

    segs = _split_word_segments(text)
    out: list[str] = []
    i = 0
    n = len(segs)
    while i < n:
        seg = segs[i]
        seg_lower = seg.lower()
        if (
            seg.isdigit()
            and i + 4 < n
            and segs[i + 1].isspace()
            and segs[i + 2].lower() in ("day", "days")
            and segs[i + 3].isspace()
            and segs[i + 4].lower() == "ago"
        ):
            out.append(_format_resolved_date(anchor - timedelta(days=int(seg))))
            i += 5
            continue
        if seg_lower in _RELATIVE_DAY_OFFSETS:
            offset = _RELATIVE_DAY_OFFSETS[seg_lower]
            out.append(_format_resolved_date(anchor + timedelta(days=offset)))
            i += 1
            continue
        out.append(seg)
        i += 1
    return "".join(out)


def _char_ngrams(text: str, min_n: int = 3, max_n: int = 8) -> set[str]:
    if not text:
        return set()
    grams: set[str] = set()
    upper = min(max_n, len(text))
    lower = min(min_n, len(text))
    for n in range(lower, upper + 1):
        for i in range(len(text) - n + 1):
            grams.add(text[i : i + n])
    return grams


def _lexical_overlap_score(query: str, candidate: str) -> float:
    q_norm = " ".join(_TOKEN_RE.findall(query.lower()))
    c_norm = " ".join(_TOKEN_RE.findall(candidate.lower()))
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 1.0

    q_toks = set(q_norm.split())
    c_toks = set(c_norm.split())
    union = q_toks | c_toks
    tok_jaccard = len(q_toks & c_toks) / len(union) if union else 0.0
    tok_recall = len(q_toks & c_toks) / len(q_toks) if q_toks else 0.0
    tok_score = 0.5 * tok_jaccard + 0.5 * tok_recall

    q_grams = _char_ngrams(q_norm, min_n=3, max_n=8)
    c_grams = _char_ngrams(c_norm, min_n=3, max_n=8)
    denom = len(q_grams) + len(c_grams)
    ngram_dice = (2.0 * len(q_grams & c_grams) / denom) if denom else 0.0

    return round(0.5 * tok_score + 0.5 * ngram_dice, 6)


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

    def query_ranked_facts(
        self,
        query: str,
        *,
        top_k: int = 5,
        rerank_fn: Callable[[str, str], float] | None = None,
        graph: TurnGraph | None = None,
    ) -> list[dict[str, Any]]:
        """Return live facts ranked by normalized token/8-gram overlap + optional rerank_fn."""
        if top_k <= 0:
            return []
        facts = self.query_live_facts(graph=graph)
        if not facts:
            return []

        scored: list[dict[str, Any]] = []
        for fact in facts:
            fact_text = f"{fact['entity']} {fact['attribute']} {fact['value']}"
            lex_score = _lexical_overlap_score(query, fact_text)
            if rerank_fn is not None:
                sem_score = float(rerank_fn(query, fact_text))
                total_score = round(0.5 * lex_score + 0.5 * sem_score, 6)
            else:
                total_score = lex_score
            entry = dict(fact)
            entry["score"] = total_score
            scored.append(entry)

        scored.sort(key=lambda item: (-item["score"], item["node_id"]))
        return scored[:top_k]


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
