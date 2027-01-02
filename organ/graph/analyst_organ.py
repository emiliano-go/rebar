# Proven in proofs/RebarWriter.lean
"""Analyst Organ: deterministic cross-file schema reconciliation and
footnote-constrained formula composition wired into TurnGraph.

Solves two core failure modes in quantitative analysis (AA-AnalystAgent pass^5):
1. Cross-file schema reconciliation with explicit ambiguity detection (commits
   `schema_alignment` evidence nodes and `schema_join_ambiguity` miss nodes).
2. Footnote-constrained formula composition with auditable constraint tracking
   (commits `formula_constraint_applied` evidence nodes and
   `formula_constraint_dropped` miss nodes so no constraint is silently lost).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from organ.graph.turn_graph import TurnGraph

VALID_CONSTRAINT_KINDS = frozenset({"exclude", "add", "subtract", "scale", "filter_eq"})
VALID_OPERATIONS = frozenset({"sum", "mean", "min", "max", "diff", "ratio", "pct_change"})

_CURRENCY_UNIT_TOKENS = frozenset(
    {
        "usd",
        "eur",
        "gbp",
        "jpy",
        "cad",
        "aud",
        "chf",
        "cny",
        "rmb",
        "inr",
        "pct",
        "percent",
        "amt",
        "amount",
    }
)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_FY_SHORT_RE = re.compile(r"^fy(\d{2})$")
_FY_LONG_RE = re.compile(r"^fy(\d{4})$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_SPAN_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SPAN_STOPWORDS = frozenset(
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
        "what",
        "which",
        "who",
        "whom",
        "when",
        "where",
        "why",
        "how",
        "does",
        "did",
        "do",
        "a",
    }
)


def normalize_column_name(name: str) -> tuple[str, tuple[str, ...]]:
    """Normalize a column header into a canonical string and token tuple.

    - Splits camelCase/PascalCase and punctuation/underscores.
    - Lowercases and strips currency/unit symbols and standalone currency codes.
    - Normalizes fiscal year tokens (e.g. `FY26` -> `2026`, `FY2026` -> `2026`).
    """
    spaced = _CAMEL_BOUNDARY_RE.sub(" ", name.strip())
    raw_tokens = [tok for tok in _NON_ALNUM_RE.split(spaced.lower()) if tok]
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _CURRENCY_UNIT_TOKENS:
            continue
        m_short = _FY_SHORT_RE.match(tok)
        if m_short:
            tokens.append("20" + m_short.group(1))
            continue
        m_long = _FY_LONG_RE.match(tok)
        if m_long:
            tokens.append(m_long.group(1))
            continue
        tokens.append(tok)
    canonical = " ".join(tokens)
    return canonical, tuple(tokens)


def _char_ngrams(text: str, min_n: int = 3, max_n: int = 8) -> set[str]:
    """Return character n-grams for lengths in [min_n, max_n]."""
    if not text:
        return set()
    grams: set[str] = set()
    upper = min(max_n, len(text))
    lower = min(min_n, len(text))
    for n in range(lower, upper + 1):
        for i in range(len(text) - n + 1):
            grams.add(text[i : i + n])
    return grams


def column_similarity(left: str, right: str) -> float:
    """Deterministic pairwise token + character 8-gram similarity in [0.0, 1.0]."""
    left_norm, left_toks = normalize_column_name(left)
    right_norm, right_toks = normalize_column_name(right)
    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0

    left_set = set(left_toks)
    right_set = set(right_toks)
    union = left_set | right_set
    token_jaccard = len(left_set & right_set) / len(union) if union else 0.0

    left_grams = _char_ngrams(left_norm, min_n=3, max_n=8)
    right_grams = _char_ngrams(right_norm, min_n=3, max_n=8)
    denom = len(left_grams) + len(right_grams)
    ngram_dice = (2.0 * len(left_grams & right_grams) / denom) if denom else 0.0

    return round(0.5 * token_jaccard + 0.5 * ngram_dice, 6)


def reconcile_table_schemas(
    left_cols: Sequence[str],
    right_cols: Sequence[str],
    graph: TurnGraph,
    *,
    min_similarity: float = 0.35,
    min_margin: float = 0.10,
    for_: str = "",
    move: str = "analyst_organ",
) -> dict[str, Any]:
    """Deterministically reconcile `left_cols` against `right_cols` and record into `TurnGraph`.

    Commits:
    - `evidence` node (`subtype="schema_alignment"`) for each unambiguous match.
    - `miss` node (`subtype="schema_join_ambiguity"`) for any near-tied ambiguous match.
    """
    alignments: dict[str, str] = {}
    ambiguous: list[dict[str, Any]] = []
    unmatched: list[str] = []
    scores_by_left: dict[str, list[dict[str, Any]]] = {}
    node_ids: list[str] = []

    for left_col in left_cols:
        left_norm, _ = normalize_column_name(left_col)
        scored = [
            {
                "right_col": right_col,
                "normalized_right": normalize_column_name(right_col)[0],
                "similarity": column_similarity(left_col, right_col),
            }
            for right_col in right_cols
        ]
        scored.sort(key=lambda item: (-item["similarity"], item["right_col"]))
        scores_by_left[left_col] = scored

        if not scored or scored[0]["similarity"] < min_similarity:
            unmatched.append(left_col)
            continue

        top = scored[0]
        second = scored[1] if len(scored) > 1 else None
        margin = (
            round(top["similarity"] - second["similarity"], 6)
            if second is not None
            else round(top["similarity"], 6)
        )

        if second is not None and margin < min_margin:
            amb_entry = {
                "left_col": left_col,
                "normalized_left": left_norm,
                "candidates": [top, second],
                "margin": margin,
                "min_margin": min_margin,
            }
            ambiguous.append(amb_entry)
            node_id = graph.add(
                "miss",
                {
                    "subtype": "schema_join_ambiguity",
                    **amb_entry,
                },
                move=move,
                for_=for_,
                reason=f"ambiguous schema alignment for {left_col!r} (margin={margin})",
            )
            node_ids.append(node_id)
            continue

        alignments[left_col] = top["right_col"]
        node_id = graph.add(
            "evidence",
            {
                "subtype": "schema_alignment",
                "left_col": left_col,
                "right_col": top["right_col"],
                "normalized_left": left_norm,
                "normalized_right": top["normalized_right"],
                "similarity": top["similarity"],
                "margin": margin,
            },
            move=move,
            for_=for_,
        )
        node_ids.append(node_id)

    return {
        "alignments": alignments,
        "ambiguous": ambiguous,
        "unmatched": unmatched,
        "scores": scores_by_left,
        "node_ids": node_ids,
    }


@dataclass(frozen=True)
class FormulaConstraint:
    """A single footnote or business-rule constraint on a quantitative formula."""

    constraint_id: str
    kind: str
    target: str
    value: float | str = 0.0
    description: str = ""


def _record_matches(record: dict[str, Any], target: str) -> bool:
    """Return True if `record` matches `target` (`key=val` or any value equality)."""
    if "=" in target:
        key, expected = target.split("=", 1)
        return key in record and str(record[key]) == expected
    return any(str(v) == target for v in record.values())


def compose_constrained_formula(
    records: Sequence[dict[str, Any]],
    value_key: str,
    constraints: Sequence[FormulaConstraint],
    graph: TurnGraph,
    *,
    operation: str = "sum",
    for_: str = "",
    move: str = "analyst_organ",
) -> dict[str, Any]:
    """Apply every constraint deterministically in order, audit in `TurnGraph`, and compute exact result.

    Commits:
    - `evidence` node (`subtype="formula_constraint_applied"`) for each applied constraint.
    - `miss` node (`subtype="formula_constraint_dropped"`) if a constraint has an unknown kind
      or matched zero records.
    """
    if operation not in VALID_OPERATIONS:
        raise ValueError(f"unsupported operation: {operation!r}")

    working: list[dict[str, Any]] = [dict(rec) for rec in records]
    aggregate_ops: list[tuple[str, float]] = []
    applied: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    node_ids: list[str] = []

    for constraint in constraints:
        if constraint.kind not in VALID_CONSTRAINT_KINDS:
            drop_entry = {
                "constraint_id": constraint.constraint_id,
                "kind": constraint.kind,
                "target": constraint.target,
                "reason": "unknown_constraint_kind",
            }
            dropped.append(drop_entry)
            node_id = graph.add(
                "miss",
                {"subtype": "formula_constraint_dropped", **drop_entry},
                move=move,
                for_=for_,
                reason=f"unknown constraint kind {constraint.kind!r}",
            )
            node_ids.append(node_id)
            continue

        matched_count = 0
        is_aggregate_target = constraint.target in ("", "*", "total")

        if constraint.kind == "exclude":
            kept: list[dict[str, Any]] = []
            for rec in working:
                if _record_matches(rec, constraint.target):
                    matched_count += 1
                else:
                    kept.append(rec)
            working = kept

        elif constraint.kind == "filter_eq":
            kept = []
            for rec in working:
                if constraint.target in rec and str(rec[constraint.target]) == str(constraint.value):
                    matched_count += 1
                    kept.append(rec)
            working = kept

        elif constraint.kind in ("add", "subtract", "scale"):
            numeric_val = float(constraint.value)
            if is_aggregate_target:
                aggregate_ops.append((constraint.kind, numeric_val))
                matched_count = 1
            else:
                for rec in working:
                    if _record_matches(rec, constraint.target):
                        cur = float(rec[value_key])
                        if constraint.kind == "add":
                            rec[value_key] = cur + numeric_val
                        elif constraint.kind == "subtract":
                            rec[value_key] = cur - numeric_val
                        else:
                            rec[value_key] = cur * numeric_val
                        matched_count += 1

        if matched_count == 0:
            drop_entry = {
                "constraint_id": constraint.constraint_id,
                "kind": constraint.kind,
                "target": constraint.target,
                "reason": "no_matching_records",
            }
            dropped.append(drop_entry)
            node_id = graph.add(
                "miss",
                {"subtype": "formula_constraint_dropped", **drop_entry},
                move=move,
                for_=for_,
                reason=f"constraint {constraint.constraint_id!r} matched zero records",
            )
            node_ids.append(node_id)
            continue

        applied_entry = {
            "constraint_id": constraint.constraint_id,
            "kind": constraint.kind,
            "target": constraint.target,
            "value": constraint.value,
            "description": constraint.description,
            "matched_count": matched_count,
        }
        applied.append(applied_entry)
        node_id = graph.add(
            "evidence",
            {"subtype": "formula_constraint_applied", **applied_entry},
            move=move,
            for_=for_,
        )
        node_ids.append(node_id)

    values = [float(rec[value_key]) for rec in working]
    if operation in ("diff", "ratio", "pct_change"):
        if len(values) < 2:
            raise ValueError(f"{operation!r} requires at least 2 values, got {len(values)}")
        a, b = values[0], values[1]
        if operation == "diff":
            result = b - a
        elif operation == "ratio":
            if b == 0.0:
                raise ZeroDivisionError("ratio division by zero")
            result = a / b
        else:
            if a == 0.0:
                raise ZeroDivisionError("pct_change division by zero")
            result = ((b - a) / a) * 100.0
    elif not values:
        result = 0.0
    elif operation == "sum":
        result = sum(values)
    elif operation == "mean":
        result = sum(values) / len(values)
    elif operation == "min":
        result = min(values)
    else:
        result = max(values)

    for op_kind, numeric_val in aggregate_ops:
        if op_kind == "add":
            result += numeric_val
        elif op_kind == "subtract":
            result -= numeric_val
        elif op_kind == "scale":
            result *= numeric_val

    return {
        "result": float(result),
        "applied": applied,
        "dropped": dropped,
        "node_ids": node_ids,
    }


def select_table_cells(
    query: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Select the top-k `(row_label, col_header, value)` cells matching `query`.

    Uses `column_similarity` across row labels, column headers, and their
    combination so hybrid table queries bind specific cells deterministically.
    """
    if not query or not query.strip() or not headers or not rows or top_k <= 0:
        return []

    start_col = 1 if len(headers) > 1 else 0
    col_scores = [column_similarity(query, str(h)) for h in headers]
    candidates: list[dict[str, Any]] = []

    for r_idx, row in enumerate(rows):
        if not row:
            continue
        row_label = str(row[0]).strip()
        row_score = column_similarity(query, row_label)
        limit = min(len(headers), len(row))
        for c_idx in range(start_col, limit):
            col_header = str(headers[c_idx]).strip()
            col_score = col_scores[c_idx]
            combined = column_similarity(query, f"{row_label} {col_header}")
            score = round(0.4 * row_score + 0.4 * col_score + 0.2 * combined, 6)
            if score <= 0.0:
                continue
            candidates.append(
                {
                    "row_label": row_label,
                    "col_header": col_header,
                    "value": row[c_idx],
                    "row_index": r_idx,
                    "col_index": c_idx,
                    "score": score,
                }
            )

    candidates.sort(key=lambda item: (-item["score"], item["row_index"], item["col_index"]))
    return candidates[:top_k]


def _span_content_tokens(text: str) -> set[str]:
    return {tok for tok in _SPAN_TOKEN_RE.findall(text.lower()) if tok not in _SPAN_STOPWORDS}


def extract_grounded_span(query: str, paragraphs: Sequence[str]) -> str:
    """Return the highest token-overlap sentence from `paragraphs` for `query`."""
    if not query or not query.strip() or not paragraphs:
        return ""

    query_tokens = _span_content_tokens(query)
    if not query_tokens:
        return ""

    best_sentence = ""
    best_key: tuple[int, float, int] = (0, 0.0, 0)
    sent_idx = 0

    for para in paragraphs:
        if not para or not para.strip():
            continue
        for seg in _SENTENCE_SPLIT_RE.split(para.strip()):
            sent = seg.strip()
            if not sent:
                continue
            sent_tokens = _span_content_tokens(sent)
            overlap = len(query_tokens & sent_tokens)
            if overlap > 0:
                union = query_tokens | sent_tokens
                jaccard = overlap / len(union) if union else 0.0
                key = (overlap, jaccard, -sent_idx)
                if key > best_key:
                    best_key = key
                    best_sentence = sent
            sent_idx += 1

    return best_sentence
