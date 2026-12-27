"""Load and audit the frozen MT generalization split.

The manifest lives in ``training/mt_generalization_split.json``.  Training
row checks are intentionally strict: a row claiming to be training data must
use a train domain, a train query-template family, and a train state pattern.
Eval rows use the complementary held-out sets.  The checker also exposes
tool-name and n-gram overlap helpers for leakage audits.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

DEFAULT_MANIFEST = Path(__file__).with_name("mt_generalization_split.json")


def load_manifest(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_MANIFEST).read_text())


def validate_manifest(manifest: dict) -> list[str]:
    errors: list[str] = []
    docs = manifest.get("schema_docs") or {}
    all_domains = set(docs.get("all_domains") or [])
    train = set(docs.get("train_domains") or [])
    held = set(docs.get("held_out_domains") or [])
    if not all_domains:
        errors.append("all_domains is empty")
    if train & held:
        errors.append("train and held-out domains overlap: %s"
                      % sorted(train & held))
    if train | held != all_domains:
        errors.append("train/held-out domains do not partition all_domains")

    templates = manifest.get("query_templates") or {}
    families = templates.get("families") or {}
    tf_train = set(templates.get("train_families") or [])
    tf_held = set(templates.get("held_out_families") or [])
    if tf_train & tf_held:
        errors.append("train and held-out template families overlap")
    unknown_f = (tf_train | tf_held) - set(families)
    if unknown_f:
        errors.append("unknown template families: %s" % sorted(unknown_f))
    if not tf_held:
        errors.append("no held-out template family")

    state = manifest.get("state_patterns") or {}
    sp_train = set(state.get("train") or [])
    sp_held = set(state.get("held_out") or [])
    if sp_train & sp_held:
        errors.append("train and held-out state patterns overlap")
    if not sp_held:
        errors.append("no held-out state pattern")

    probe = manifest.get("benchmark_probe") or {}
    if not probe.get("tuning_allowed") is False:
        errors.append("benchmark probe must have tuning_allowed=false")
    if not probe.get("generation_allowed") is False:
        errors.append("benchmark probe must have generation_allowed=false")
    return errors


def _domain_from_row(row: dict) -> str:
    if row.get("domain"):
        return str(row["domain"])
    source = str(row.get("source") or "")
    # Existing schema synth source shape:
    # synthetic-schema-open:<domain>:<kind>
    parts = source.split(":")
    if len(parts) >= 3 and parts[0] == "synthetic-schema-open":
        return parts[1]
    return ""


def audit_rows(rows: Iterable[dict], manifest: dict, split: str) -> dict:
    if split not in ("train", "eval"):
        raise ValueError("split must be 'train' or 'eval'")
    docs = manifest.get("schema_docs") or {}
    templates = manifest.get("query_templates") or {}
    state = manifest.get("state_patterns") or {}
    if split == "train":
        domains = set(docs.get("train_domains") or [])
        families = set(templates.get("train_families") or [])
        patterns = set(state.get("train") or [])
    else:
        domains = set(docs.get("held_out_domains") or [])
        families = set(templates.get("held_out_families") or [])
        patterns = set(state.get("held_out") or [])
    control_patterns = set(state.get("control") or [])
    counts = {"rows": 0, "missing_metadata": 0, "domain_violations": 0,
              "template_violations": 0, "pattern_violations": 0}
    examples: list[str] = []
    for index, row in enumerate(rows):
        counts["rows"] += 1
        domain = _domain_from_row(row)
        family = str(row.get("template_family") or "")
        pattern = str(row.get("state_pattern") or "")
        allowed_patterns = patterns
        if split == "eval" and row.get("kind") == "eval_terse_single":
            allowed_patterns = patterns | control_patterns
        if not domain or not family or not pattern:
            counts["missing_metadata"] += 1
            if len(examples) < 5:
                examples.append("row %d: missing domain/template/state metadata"
                                % index)
        if domain and domain not in domains:
            counts["domain_violations"] += 1
            if len(examples) < 5:
                examples.append("row %d: forbidden domain %s" % (index, domain))
        if family and family not in families:
            counts["template_violations"] += 1
            if len(examples) < 5:
                examples.append("row %d: forbidden template family %s"
                                % (index, family))
        if pattern and pattern not in allowed_patterns:
            counts["pattern_violations"] += 1
            if len(examples) < 5:
                examples.append("row %d: forbidden state pattern %s"
                                % (index, pattern))
    counts["examples"] = examples
    counts["ok"] = not any(counts[key] for key in (
        "missing_metadata", "domain_violations", "template_violations",
        "pattern_violations"))
    return counts


def tool_names(rows: Iterable[dict]) -> set[str]:
    names = set()
    for row in rows:
        for fn in row.get("functions") or []:
            if isinstance(fn, dict) and fn.get("name"):
                names.add(str(fn["name"]))
    return names


def query_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", str(text or "").lower())
    return {tuple(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


def eval_ngram_overlap(train_rows: Iterable[dict], eval_rows: Iterable[dict],
                       n: int = 5) -> float:
    train = set()
    for row in train_rows:
        train.update(query_ngrams(row.get("query", ""), n=n))
    if not train:
        return 0.0
    total = 0
    hit = 0
    for row in eval_rows:
        grams = query_ngrams(row.get("query", ""), n=n)
        total += len(grams)
        hit += len(grams & train)
    return hit / total if total else 0.0


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--rows", help="Optional JSONL to audit.")
    ap.add_argument("--split", choices=("train", "eval"), default="train")
    args = ap.parse_args(list(argv) if argv is not None else None)
    manifest = load_manifest(args.manifest)
    errors = validate_manifest(manifest)
    result = {"manifest_errors": errors}
    if args.rows:
        rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines()
                if line.strip()]
        result["audit"] = audit_rows(rows, manifest, args.split)
    print(json.dumps(result, indent=2))
    return 1 if errors or not result.get("audit", {}).get("ok", True) else 0


if __name__ == "__main__":
    raise SystemExit(main())
