#!/usr/bin/env python3
"""Freeze a stratified >=900 row final open suite and candidate artifact hashes."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

try:
    from training.grounded_split import question_family, question_hash, split_hygiene_errors
except ImportError:
    from grounded_split import question_family, question_hash, split_hygiene_errors

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/data/agent-work/grounded_training/open_data_v3.jsonl")
CAND = Path("/data/agent-work/grounded_training/candidate_a")
SUBSET = Path("/data/agent-work/grounded_training/open_v3_final_eval.jsonl")
FREEZE = ROOT / "organ" / "grounded" / "artifacts" / "candidate_a_freeze.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--subset", type=Path, default=SUBSET)
    ap.add_argument("--candidate", type=Path, default=CAND)
    ap.add_argument("--freeze", type=Path, default=FREEZE)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    hygiene = split_hygiene_errors(rows)
    assert not hygiene, hygiene
    final = [r for r in rows if r.get("split") == "final"]
    unans = [r for r in final if not r.get("gold_spans")]
    answerable = [r for r in final if r.get("gold_spans")]
    rng = random.Random(20261230)
    rng.shuffle(answerable)
    # deterministic quota by domain for answerables
    domains = sorted({r["domain"] for r in answerable})
    picked = []
    target_answerable = max(300, 900 - len(unans))
    quota = target_answerable // max(1, len(domains))
    by_domain = collections.defaultdict(list)
    for row in answerable:
        by_domain[row["domain"]].append(row)
    for domain in domains:
        picked.extend(by_domain[domain][:quota])
    rest = [r for r in answerable if r not in picked]
    picked.extend(rest[:max(0, target_answerable - len(picked))])
    subset = unans + picked
    rng.shuffle(subset)
    assert len(subset) >= 900
    assert len({r["domain"] for r in subset}) >= 6
    assert len({question_family(r["question"]) for r in subset}) >= 12
    assert sum(1 for r in subset if not r.get("gold_spans")) >= 150
    assert sum(1 for r in subset if r.get("negative") == "cross_context_fact_key") >= 150
    args.subset.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset))
    freeze = {
        "candidate": "A-head-only-pass2",
        "status": "frozen-before-final-eval",
        "metric_schema_version": 2,
        "data_sha256": _sha(args.data),
        "final_subset": str(args.subset),
        "final_subset_sha256": _sha(args.subset),
        "final_rows": len(subset),
        "final_domains": sorted({r["domain"] for r in subset}),
        "final_template_families": len({question_family(r["question"]) for r in subset}),
        "final_question_hashes": sorted({question_hash(r["question"]) for r in subset}),
        "split_hygiene": {
            "reference_splits": ["train", "calib"],
            "question_overlap": 0,
            "family_overlap": 0,
            "document_overlap": 0,
            "context_overlap": 0,
        },
        "final_answerable": sum(1 for r in subset if r.get("gold_spans")),
        "final_unanswerable": sum(1 for r in subset if not r.get("gold_spans")),
        "final_cross_context_negatives": sum(
            1 for r in subset if r.get("negative") == "cross_context_fact_key"),
        "candidate_manifest": str(args.candidate / "manifest.json"),
        "candidate_manifest_sha256": _sha(args.candidate / "manifest.json"),
        "heads": {
            name: _sha(args.candidate / rel / "head.safetensors")
            for name, rel in (
                ("reader", "models/rust/reader"),
                ("ranker", "models/rust/ranker"),
                ("verifier", "models_rust_new/verifier"),
            )
        },
        "selector_artifact": str(ROOT / "organ/grounded/artifacts/answerability/v2_open_v3.json"),
        "selector_sha256": _sha(ROOT / "organ/grounded/artifacts/answerability/v2_open_v3.json"),
        "baseline": "frozen original models + answerability/v1.json",
        "gate": {
            "min_right_delta": 3,
            "max_wrong_delta": 0,
            "max_unanswerable_false_delta": 0,
            "citation_validity": 1.0,
            "citation_coverage": 0.5,
            "silent_truncation": 0,
            "metric_schema_version": 2,
        },
    }
    args.freeze.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    print(json.dumps(freeze, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
