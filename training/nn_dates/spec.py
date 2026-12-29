"""Shared label set, span resolution and checks for the date/time/number/unit tagger.

A record is {"text": str, "spans": [{"text": str, "label": LABEL}], "asked_unit": UNIT}.
A span is given by its surface text; it is resolved to the first exact occurrence in `text`.
Spans may not overlap. Arithmetic and date resolution are NOT done here: the head only tags.
"""

from __future__ import annotations

import json
import re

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
        # not cut out of a longer word or number ("day" in "Friday", "5" in "15"); "5" in "5yr" is fine
        def guard(c, behind):
            cls = r"[0-9]" if c.isdigit() else r"[A-Za-z]" if c.isalpha() else None
            return "" if cls is None else ("(?<!%s)" if behind else "(?!%s)") % cls
        left, right = guard(surface[0], True), guard(surface[-1], False)
        found = [m.start() for m in re.finditer(left + re.escape(surface) + right, text)]
        if not found:
            raise SpecError(f"span {surface!r} not a whole word in {text!r}")
        # every occurrence is the same kind of thing: leaving one untagged teaches "not a date"
        out += [(i, i + len(surface), sp["label"]) for i in found]
    # a span wholly inside a longer one is the longer one's part ("day" in "the day before yesterday")
    out = sorted(set(out), key=lambda x: x[0] - x[1])
    out = [x for i, x in enumerate(out) if not any(a <= x[0] and x[1] <= b and b - a > x[1] - x[0] for a, b, _ in out[:i])]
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
