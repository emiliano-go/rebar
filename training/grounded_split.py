"""Split hygiene for grounded open-data train/calibration/final splits.

The final eval must be question-family-disjoint from train and calibration,
not merely document- or domain-disjoint.  Question families are derived from
the normalized question shape only; the domain name is never part of the
family identity.
"""
from __future__ import annotations

import hashlib
import re

_STOP_WORDS = frozenset({
    "what", "which", "who", "where", "when", "how", "many", "much",
    "the", "a", "an", "is", "are", "was", "were", "do", "does", "did",
    "of", "to", "in", "on", "for", "at", "by", "with", "and", "or",
    "from", "this", "that",
})


def normalize_question(question: str) -> str:
    return " ".join(str(question or "").lower().split())


def question_family(question: str) -> str:
    skeleton = re.sub(r"\b\d[\d,.]*\b", "<num>", str(question or "").lower())
    skeleton = re.sub(r"[^a-z<>]+", " ", skeleton)
    words = [w for w in skeleton.split() if w not in _STOP_WORDS]
    return " ".join(words[:8])


def question_hash(question: str) -> str:
    return hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()


def context_hash(context: str) -> str:
    return hashlib.sha256(str(context or "").encode("utf-8")).hexdigest()


def _signatures(rows: list[dict]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {
        "question": set(), "family": set(), "document": set(), "context": set(),
    }
    for row in rows:
        question = str(row.get("question") or "")
        if question:
            out["question"].add(normalize_question(question))
            out["family"].add(question_family(question))
        document = row.get("document_id")
        if document:
            out["document"].add(str(document))
        context = row.get("context")
        if context is not None:
            out["context"].add(context_hash(str(context)))
    return out


def split_hygiene_errors(rows: list[dict], final_split: str = "final",
                         reference_splits: tuple[str, ...] = ("train", "calib")) -> list[str]:
    """Return overlap errors between final and reference splits."""
    reference = [r for r in rows if r.get("split") in reference_splits]
    final = [r for r in rows if r.get("split") == final_split]
    ref = _signatures(reference)
    got = _signatures(final)
    errors = []
    for field in ("question", "family", "document", "context"):
        overlap = ref[field] & got[field]
        if overlap:
            errors.append(
                f"final overlaps {'/'.join(reference_splits)} on {field}: "
                f"{len(overlap)} value(s), e.g. {sorted(overlap)[:2]}")
    return errors


def filter_final_rows(final_rows: list[dict],
                      reference_rows: list[dict]) -> list[dict]:
    """Drop final rows whose question or family is already in reference splits."""
    ref = _signatures(reference_rows)
    kept = []
    for row in final_rows:
        question = str(row.get("question") or "")
        if (normalize_question(question) in ref["question"]
                or question_family(question) in ref["family"]):
            continue
        kept.append(row)
    return kept
