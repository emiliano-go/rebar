# Proven in proofs/RebarAttest.lean
# Proven in proofs/RebarWriter.lean
"""Deterministic report attestation and cross-organ contradiction gates over TurnGraph."""
from __future__ import annotations

import re
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from typing import Any

from organ.graph.turn_graph import TurnGraph

_CURRENCY_SYMBOLS = frozenset("$€£¥₹")
_ATTESTING_KINDS = frozenset({"evidence", "value", "change", "request", "call"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CONTENT_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "was",
        "are",
        "with",
        "that",
        "this",
        "from",
        "have",
        "has",
        "had",
        "were",
        "been",
        "will",
        "not",
        "but",
        "its",
        "our",
        "per",
        "is",
        "in",
        "on",
        "at",
        "to",
        "of",
        "by",
        "as",
        "or",
        "an",
        "be",
        "it",
    }
)


def _parse_decimal(raw_digits: str) -> Decimal | None:
    cleaned = raw_digits.replace(",", "")
    if not cleaned or cleaned in ("+", "-", ".", "+.", "-."):
        return None
    try:
        return Decimal(cleaned).normalize()
    except InvalidOperation:
        return None


def extract_figures(text: str) -> list[dict[str, Any]]:
    """Deterministically scan `text` for numbers, percentages, and currency figures."""
    figures: list[dict[str, Any]] = []
    if not text:
        return figures

    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        prev = text[i - 1] if i > 0 else ""

        # Skip digits embedded inside alphanumeric identifiers (e.g. "v2", "n1", "sha256").
        if prev.isalnum() or prev == "_":
            i += 1
            continue

        start = i
        sign = ""
        currency = ""

        # Optional leading sign before currency or digits: -$10, +5.2%, -3
        if ch in "+-" and i + 1 < n and (text[i + 1].isdigit() or text[i + 1] in _CURRENCY_SYMBOLS):
            sign = ch
            i += 1
            ch = text[i]

        # Optional currency symbol: $1,234.50, €50
        if ch in _CURRENCY_SYMBOLS and i + 1 < n and (
            text[i + 1].isdigit() or (text[i + 1] in "+-" and i + 2 < n and text[i + 2].isdigit())
        ):
            currency = ch
            i += 1
            ch = text[i]
            if not sign and ch in "+-":
                sign = ch
                i += 1
                ch = text[i]

        if not ch.isdigit():
            i = start + 1
            continue

        # Consume integer part with optional comma grouping.
        num_start = i
        while i < n and (
            text[i].isdigit()
            or (text[i] == "," and i + 1 < n and text[i + 1].isdigit())
        ):
            i += 1

        # Optional decimal part.
        if i < n and text[i] == "." and i + 1 < n and text[i + 1].isdigit():
            i += 1
            while i < n and text[i].isdigit():
                i += 1

        num_str = text[num_start:i]

        # Optional trailing percent sign.
        is_percent = False
        if i < n and text[i] == "%":
            is_percent = True
            i += 1

        raw = text[start:i]
        dec = _parse_decimal(sign + num_str)
        if dec is not None:
            if currency:
                kind = "currency"
            elif is_percent:
                kind = "percentage"
            else:
                kind = "number"
            figures.append(
                {
                    "raw": raw,
                    "value": dec,
                    "kind": kind,
                    "currency": currency,
                    "is_percent": is_percent,
                }
            )

    return figures


def _collect_attested_values(obj: Any, out: set[Decimal]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, int):
        out.add(Decimal(obj).normalize())
        return
    if isinstance(obj, float):
        dec = _parse_decimal(repr(obj))
        if dec is not None:
            out.add(dec)
        return
    if isinstance(obj, str):
        for fig in extract_figures(obj):
            out.add(fig["value"])
        return
    if isinstance(obj, dict):
        for val in obj.values():
            _collect_attested_values(val, out)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_attested_values(item, out)


def _live_attested_values(graph: TurnGraph) -> set[Decimal]:
    attested: set[Decimal] = set()
    for node in graph.nodes(live_only=True).values():
        if node.get("kind") not in _ATTESTING_KINDS:
            continue
        _collect_attested_values(node.get("data"), attested)
    return attested


def _figure_is_attested(fig: dict[str, Any], attested: set[Decimal]) -> bool:
    val: Decimal = fig["value"]
    if val in attested:
        return True
    if val > 0 and (-val) in attested:
        return True
    if fig["is_percent"]:
        ratio = (val / Decimal(100)).normalize()
        if ratio in attested:
            return True
        if ratio > 0 and (-ratio) in attested:
            return True
    return False


def _extract_content_tokens(text: str) -> set[str]:
    return {tok for tok in _CONTENT_TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _collect_text_fragments(obj: Any, out: list[str]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.append(str(obj))
        return
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj.strip())
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k not in ("status", "subtype", "move"):
                out.append(k)
            _collect_text_fragments(v, out)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_text_fragments(item, out)


def _live_attesting_node_records(graph: TurnGraph) -> list[tuple[set[Decimal], set[str], str]]:
    records: list[tuple[set[Decimal], set[str], str]] = []
    for node in graph.nodes(live_only=True).values():
        if node.get("kind") not in _ATTESTING_KINDS:
            continue
        data = node.get("data")
        vals: set[Decimal] = set()
        _collect_attested_values(data, vals)
        fragments: list[str] = []
        _collect_text_fragments(data, fragments)
        node_text = " ".join(fragments)
        tokens = _extract_content_tokens(node_text)
        records.append((vals, tokens, node_text))
    return records


def _split_claim_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text.strip()) if seg.strip()]


def _extract_contradiction_prob(result: Any) -> float:
    if isinstance(result, dict):
        return float(result.get("contradiction", 0.0))
    return float(result)


def make_sentence_nli_checker(
    score_fn: Callable[[str, str], dict[str, Any] | float],
    *,
    max_contradiction: float = 0.5,
) -> Callable[[str, str], bool]:
    """Build a sentence-level NLI checker for `verify_report_attestation(..., nli_fn=...)`.

    Splits `evidence_text` into sentences, selects the top-3 highest token-overlap
    premise sentences for `claim`, evaluates `score_fn(premise, claim)` (returning
    a dict with `"contradiction"` or a float contradiction probability), and
    returns `True` iff `max_contradiction_seen < max_contradiction`.
    """

    def _check(claim: str, evidence_text: str) -> bool:
        if not claim or not claim.strip():
            return True
        premises = _split_claim_sentences(evidence_text)
        if not premises:
            return False
        claim_tokens = _extract_content_tokens(claim)
        scored = [
            (len(claim_tokens & _extract_content_tokens(sent)), -idx, sent)
            for idx, sent in enumerate(premises)
        ]
        scored.sort(reverse=True)
        top_premises = [sent for _, _, sent in scored[:3]]
        max_seen = max(_extract_contradiction_prob(score_fn(premise, claim)) for premise in top_premises)
        return max_seen < max_contradiction

    return _check


def verify_report_attestation(
    report_text: str,
    graph: TurnGraph,
    *,
    nli_fn: Callable[[str, str], bool] | None = None,
    require_entity_binding: bool = False,
    for_: str = "",
    move: str = "report_verifier",
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify every number/percentage/currency figure in `report_text` exists in live `TurnGraph` nodes.

    When ``require_entity_binding=True``, each figure must appear in a live ``TurnGraph`` node
    sharing at least one entity/content token with the claim sentence.
    When ``nli_fn`` is provided, runs ``nli_fn(claim, evidence_text) -> bool`` on claim sentences
    (including non-numeric claims) so text/entity hallucinations are caught.

    Commits a `miss` (`subtype="unattested_figure"` or `"unattested_claim"`) for each violation
    and blocks emission, or commits an `evidence` (`status="done"`) node when 100% attested.
    """
    node_records = _live_attesting_node_records(graph)
    attested_values: set[Decimal] = set()
    for vals, _, _ in node_records:
        attested_values.update(vals)

    sentences = _split_claim_sentences(report_text)
    figures: list[dict[str, Any]] = []
    attested_raws: list[str] = []
    unattested: list[dict[str, Any]] = []

    if require_entity_binding:
        for sentence in sentences:
            sent_tokens = _extract_content_tokens(sentence)
            for fig in extract_figures(sentence):
                figures.append(fig)
                bound = False
                for vals, node_tokens, _ in node_records:
                    if not _figure_is_attested(fig, vals):
                        continue
                    if not sent_tokens or (sent_tokens & node_tokens):
                        bound = True
                        break
                if bound:
                    attested_raws.append(fig["raw"])
                else:
                    unattested.append(fig)
    else:
        figures = extract_figures(report_text)
        for fig in figures:
            if _figure_is_attested(fig, attested_values):
                attested_raws.append(fig["raw"])
            else:
                unattested.append(fig)

    unattested_claims: list[str] = []
    if nli_fn is not None:
        evidence_text = "\n".join(text for _, _, text in node_records if text)
        for sentence in sentences:
            if not bool(nli_fn(sentence, evidence_text)):
                unattested_claims.append(sentence)

    if unattested or unattested_claims:
        miss_ids: list[str] = []
        for fig in unattested:
            mid = graph.add(
                "miss",
                {
                    "subtype": "unattested_figure",
                    "figure": fig["raw"],
                    "normalized": str(fig["value"]),
                    "kind": fig["kind"],
                },
                move=move,
                for_=for_,
                reason=f"unattested figure in report: {fig['raw']}",
            )
            miss_ids.append(mid)
        for claim in unattested_claims:
            mid = graph.add(
                "miss",
                {
                    "subtype": "unattested_claim",
                    "claim": claim,
                },
                move=move,
                for_=for_,
                reason=f"unattested claim in report: {claim}",
            )
            miss_ids.append(mid)
        summary: dict[str, Any] = {
            "status": "blocked",
            "total_figures": len(figures),
            "attested_count": len(attested_raws),
            "unattested_count": len(unattested),
            "attested_figures": attested_raws,
            "unattested_figures": [fig["raw"] for fig in unattested],
            "unattested_claims": unattested_claims,
        }
        return False, miss_ids, summary

    eid = graph.add(
        "evidence",
        {
            "status": "done",
            "subtype": "report_attested",
            "total_figures": len(figures),
            "attested_figures": attested_raws,
        },
        move=move,
        for_=for_,
        reason="all report figures attested in live TurnGraph",
    )
    summary = {
        "status": "attested",
        "total_figures": len(figures),
        "attested_count": len(attested_raws),
        "unattested_count": 0,
        "attested_figures": attested_raws,
        "unattested_figures": [],
        "unattested_claims": [],
    }
    return True, [eid], summary


def _normalize_claim_value(value: Any) -> Any:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("num", Decimal(value).normalize())
    if isinstance(value, float):
        dec = _parse_decimal(repr(value))
        return ("num", dec) if dec is not None else ("str", repr(value))
    if isinstance(value, str):
        stripped = value.strip()
        dec = _parse_decimal(stripped)
        if dec is not None:
            return ("num", dec)
        return ("str", stripped.lower())
    return ("other", repr(value))


def _extract_claims_from_node(node_id: str, node: dict[str, Any]) -> list[dict[str, Any]]:
    data = node.get("data")
    if not isinstance(data, dict):
        return []
    organ = str(data.get("organ") or data.get("source") or node_id)
    claims: list[dict[str, Any]] = []

    if "entity" in data and "attribute" in data and ("value" in data or "val" in data):
        val = data["value"] if "value" in data else data["val"]
        claims.append(
            {
                "entity": str(data["entity"]),
                "attribute": str(data["attribute"]),
                "value": val,
                "organ": organ,
                "node_id": node_id,
            }
        )

    for list_key in ("facts", "claims"):
        items = data.get(list_key)
        if isinstance(items, list):
            for item in items:
                if (
                    isinstance(item, dict)
                    and "entity" in item
                    and "attribute" in item
                    and ("value" in item or "val" in item)
                ):
                    val = item["value"] if "value" in item else item["val"]
                    claims.append(
                        {
                            "entity": str(item["entity"]),
                            "attribute": str(item["attribute"]),
                            "value": val,
                            "organ": str(item.get("organ") or item.get("source") or organ),
                            "node_id": node_id,
                        }
                    )

    return claims


def detect_cross_organ_contradictions(
    graph: TurnGraph,
    *,
    for_: str = "",
    move: str = "report_verifier",
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Scan live `TurnGraph` evidence/value nodes sharing `(entity, attribute)` keys.

    If two live organs report conflicting values, commits a `miss` node
    (`subtype="cross_organ_contradiction"`) and returns `(False, miss_ids, conflicts)`.
    """
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for node_id, node in graph.nodes(live_only=True).items():
        if node.get("kind") not in ("evidence", "value"):
            continue
        for claim in _extract_claims_from_node(node_id, node):
            key = (claim["entity"].strip().lower(), claim["attribute"].strip().lower())
            grouped.setdefault(key, []).append(claim)

    miss_ids: list[str] = []
    conflicts: list[dict[str, Any]] = []

    for (_ekey, _akey), records in grouped.items():
        if len(records) < 2:
            continue
        distinct_values = {_normalize_claim_value(r["value"]) for r in records}
        if len(distinct_values) <= 1:
            continue

        entity_display = records[0]["entity"]
        attr_display = records[0]["attribute"]
        entries = [
            {
                "node_id": r["node_id"],
                "organ": r["organ"],
                "value": r["value"],
            }
            for r in records
        ]
        conflict = {
            "entity": entity_display,
            "attribute": attr_display,
            "values": entries,
        }
        conflicts.append(conflict)

        mid = graph.add(
            "miss",
            {
                "subtype": "cross_organ_contradiction",
                "entity": entity_display,
                "attribute": attr_display,
                "values": entries,
            },
            move=move,
            for_=for_,
            reason=f"cross-organ contradiction on ({entity_display}, {attr_display})",
        )
        miss_ids.append(mid)

    if conflicts:
        return False, miss_ids, conflicts
    return True, [], []
