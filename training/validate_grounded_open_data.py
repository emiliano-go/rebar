"""Independent checks for allowed open grounded-data labels.

Validates open_data_v2.jsonl and the derived hard_chooser_features.jsonl
without using Bible/SQuAD data and without importing the data generator.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

try:
    from training.grounded_split import normalize_question, question_family
except ImportError:
    from grounded_split import normalize_question, question_family

OPEN = Path("/data/agent-work/grounded_training/open_data_v2.jsonl")
HARD = Path("/data/agent-work/grounded_training/hard_chooser_features.jsonl")
ALLOWED_SOURCES = {"synthetic", "dory", "dory_open"}
ALLOWED_NEGATIVES = {
    "gold", "none", "existing_unanswerable", "missing_fact", "near_miss",
    "dory_unanswerable", "dory_contradiction", "dory_missing_fact",
    "cross_context_fact_key",
}


def validate_open(path: Path) -> dict:
    counts = collections.Counter()
    errors = []
    for line_no, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        source = row.get("source")
        counts["rows"] += 1
        if source not in ALLOWED_SOURCES:
            errors.append(f"line {line_no}: source {source!r} not in allowlist")
        spans = row.get("gold_spans") or []
        context = row.get("context") or ""
        if spans:
            counts["answerable"] += 1
            for span in spans:
                text = span.get("text", "")
                start, end = span.get("start"), span.get("end")
                if not text or text not in context:
                    errors.append(f"line {line_no}: gold span text not in context")
                if isinstance(start, int) and isinstance(end, int):
                    if context[start:end] != text:
                        errors.append(f"line {line_no}: gold span offsets do not match")
        else:
            counts["unanswerable"] += 1
        if not context.strip() or not row.get("question"):
            errors.append(f"line {line_no}: empty question/context")
    return {"counts": dict(counts), "errors": errors[:20], "error_count": len(errors)}


def validate_hard(path: Path) -> dict:
    groups = collections.defaultdict(list)
    for line_no, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("source") not in ALLOWED_SOURCES:
            groups[("__error__", line_no)].append(row)
        groups[(row.get("split"), row["row_id"])].append(row)
    counts = collections.Counter()
    errors = []
    for (split, row_id), items in groups.items():
        if split == "__error__":
            errors.append(f"row {row_id}: source not in allowlist")
            continue
        counts[split] += 1
        kind = items[0].get("row_kind")
        labels = [int(item.get("label", 0)) for item in items]
        if kind == "answerable" and not any(labels):
            errors.append(f"{split}/{row_id}: answerable row has no positive sentence")
        if kind == "unanswerable" and any(labels):
            errors.append(f"{split}/{row_id}: unanswerable row has positive sentence")
        negative = items[0].get("negative")
        if kind == "unanswerable" and negative not in ALLOWED_NEGATIVES:
            errors.append(f"{split}/{row_id}: unknown negative kind {negative!r}")
        if len(items) == 0:
            errors.append(f"{split}/{row_id}: empty row")
    return {"counts": dict(counts), "errors": errors[:20], "error_count": len(errors)}


def validate_open_v3(path: Path) -> dict:
    """Validate structured fact keys, cross-context negatives, and disjoint splits."""
    counts = collections.Counter()
    errors = []
    splits: dict[str, dict[str, set]] = {}
    for line_no, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        split = row.get("split")
        source = row.get("source")
        counts["rows"] += 1
        counts[f"split:{split}"] += 1
        if split not in {"train", "calib", "final"}:
            errors.append(f"line {line_no}: invalid split {split!r}")
        if source not in ALLOWED_SOURCES:
            errors.append(f"line {line_no}: source {source!r} not in allowlist")
        context = str(row.get("context") or "")
        question = str(row.get("question") or "")
        if not context.strip() or not question.strip():
            errors.append(f"line {line_no}: empty question/context")
        doc = row.get("document_id")
        family = row.get("template_family")
        domain = row.get("domain")
        if not doc or not family or not domain:
            errors.append(f"line {line_no}: missing document/domain/template metadata")
        elif split in {"train", "calib", "final"}:
            bucket = splits.setdefault(split, {
                "doc": set(), "domain": set(), "family": set(),
                "question": set(), "context": set(),
            })
            bucket["doc"].add(doc)
            bucket["domain"].add(domain)
            canonical = question_family(question)
            if family != canonical:
                errors.append(
                    f"line {line_no}: template_family {family!r} is not the "
                    f"canonical question family {canonical!r}")
            bucket["family"].add(canonical)
            bucket["question"].add(normalize_question(question))
            bucket["context"].add(hashlib.sha256(context.encode("utf-8")).hexdigest())
        spans = row.get("gold_spans") or []
        if spans:
            counts["answerable"] += 1
            gold = " ".join(str(s.get("text", "")) for s in spans).strip()
            if not row.get("fact_key"):
                errors.append(f"line {line_no}: answerable row lacks fact_key")
            req = row.get("required_fact") or {}
            if req.get("fact_key") != row.get("fact_key"):
                errors.append(f"line {line_no}: required_fact fact_key mismatch")
            if req.get("gold") != gold:
                errors.append(f"line {line_no}: required_fact gold mismatch")
            for span in spans:
                text = str(span.get("text", ""))
                start, end = span.get("start"), span.get("end")
                if not text or text not in context:
                    errors.append(f"line {line_no}: gold span text not in context")
                if isinstance(start, int) and isinstance(end, int):
                    if context[start:end] != text:
                        errors.append(f"line {line_no}: gold span offsets do not match")
        else:
            counts["unanswerable"] += 1
            negative = row.get("negative")
            if negative not in ALLOWED_NEGATIVES:
                errors.append(f"line {line_no}: unknown negative kind {negative!r}")
            if negative == "cross_context_fact_key":
                req = row.get("required_fact") or {}
                ctx_keys = row.get("context_fact_keys") or []
                if not req.get("fact_key") or not ctx_keys:
                    errors.append(f"line {line_no}: cross-context negative lacks fact keys")
                if req.get("fact_key") in ctx_keys:
                    errors.append(f"line {line_no}: cross-context negative fact key collides")
                if req.get("document_id") == doc:
                    errors.append(f"line {line_no}: cross-context negative is same document")
                gold = str(req.get("gold") or "")
                if gold and gold.lower() in context.lower():
                    errors.append(f"line {line_no}: cross-context negative contains required gold")
                evidence = row.get("negative_evidence") or {}
                if evidence.get("gold_absent") is not True:
                    errors.append(f"line {line_no}: missing gold_absent evidence")
    split_names = sorted(splits)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1:]:
            for field in ("doc", "domain", "family", "question", "context"):
                if (field in {"family", "question", "context"}
                        and "final" not in {left, right}):
                    continue
                overlap = splits[left][field] & splits[right][field]
                if overlap:
                    errors.append(
                        f"split overlap {left}/{right} {field}: {sorted(overlap)[:3]}")
    return {"counts": dict(counts), "errors": errors[:20], "error_count": len(errors)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", type=Path, default=OPEN)
    parser.add_argument("--hard", type=Path, default=HARD)
    parser.add_argument("--v3", type=Path, default=None)
    args = parser.parse_args()
    open_result = validate_open(args.open)
    hard_result = validate_hard(args.hard)
    payload = {"open_data_v2": open_result, "hard_chooser_features": hard_result}
    if args.v3 is not None:
        payload["open_data_v3"] = validate_open_v3(args.v3)
    print(json.dumps(payload,
                     indent=2, sort_keys=True))
    if (open_result["error_count"] or hard_result["error_count"]
            or (args.v3 is not None and payload["open_data_v3"]["error_count"])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
