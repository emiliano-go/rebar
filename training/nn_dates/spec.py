"""Shared label set, span resolution and checks for the date/time/number/unit tagger.

A record is {"text": str, "spans": [{"text": str, "label": LABEL}], "asked_unit": UNIT}.
A span is given by its surface text; it is resolved to the first exact occurrence in `text`.
Spans may not overlap. Arithmetic and date resolution are NOT done here: the head only tags.
"""

from __future__ import annotations

import json

LABELS = ("DATE", "TIME", "NUM", "UNIT")
UNITS = ("none", "second", "minute", "hour", "day", "week", "month", "year", "other")
TAGS = ["O"] + [f"{p}-{lab}" for lab in LABELS for p in ("B", "I")]
TAG_INDEX = {t: i for i, t in enumerate(TAGS)}
UNIT_INDEX = {u: i for i, u in enumerate(UNITS)}


class SpecError(ValueError):
    pass


def resolve_spans(text: str, spans: list[dict]) -> list[tuple[int, int, str]]:
    """Return sorted (start, end, label). Fails loudly if a span is missing or overlaps."""
    out = []
    for sp in spans:
        if sp.get("label") not in LABELS:
            raise SpecError(f"bad label {sp.get('label')!r}")
        surface = sp.get("text", "")
        if not surface:
            raise SpecError("empty span")
        start = text.find(surface)
        if start < 0:
            raise SpecError(f"span {surface!r} not in text {text!r}")
        out.append((start, start + len(surface), sp["label"]))
    out.sort()
    for (_, e1, _), (s2, _, _) in zip(out, out[1:]):
        if s2 < e1:
            raise SpecError(f"overlapping spans in {text!r}")
    return out


def check_record(rec: dict) -> dict:
    """Validate one record; returns it unchanged or raises SpecError."""
    if not isinstance(rec.get("text"), str) or not rec["text"].strip():
        raise SpecError("missing text")
    if rec.get("asked_unit") not in UNITS:
        raise SpecError(f"bad asked_unit {rec.get('asked_unit')!r}")
    resolve_spans(rec["text"], rec.get("spans", []))
    return rec


def char_tags(text: str, spans: list[tuple[int, int, str]]) -> list[str]:
    """Per-character BIO tag list (used to project onto subword tokens)."""
    tags = ["O"] * len(text)
    for s, e, lab in spans:
        tags[s] = f"B-{lab}"
        for i in range(s + 1, e):
            tags[i] = f"I-{lab}"
    return tags


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(check_record(json.loads(line)))
                except (ValueError, SpecError) as exc:
                    raise SpecError(f"{path}:{n}: {exc}") from exc
    return rows
