#!/usr/bin/env python3
"""Freeze the fresh Candidate C final subset and candidate hashes."""
from __future__ import annotations

import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/data/agent-work/grounded_training/open_v3_final_c.jsonl")
SUBSET = Path("/data/agent-work/grounded_training/open_v3_final_c_eval.jsonl")
CAND = Path("/data/agent-work/grounded_training/candidate_b_trained")
FREEZE = ROOT / "organ/grounded/artifacts/candidate_c_freeze.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    rows = [
        json.loads(line) for line in DATA.read_text().splitlines() if line.strip()
    ]
    unans = [r for r in rows if not r.get("gold_spans")]
    answerable = [r for r in rows if r.get("gold_spans")]
    rng = random.Random(20270208)
    rng.shuffle(answerable)
    domains = sorted({r["domain"] for r in answerable})
    by_domain = collections.defaultdict(list)
    for row in answerable:
        by_domain[row["domain"]].append(row)
    quota = 350 // max(1, len(domains))
    picked = []
    for domain in domains:
        picked.extend(by_domain[domain][:quota])
    rest = [row for row in answerable if row not in picked]
    picked.extend(rest[:max(0, 350 - len(picked))])
    subset = unans + picked
    rng.shuffle(subset)
    SUBSET.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset)
    )
    freeze = {
        "candidate": "C-B-heads-zero-wrong-selector",
        "status": "frozen-before-final-eval",
        "data_sha256": _sha(DATA),
        "final_subset": str(SUBSET),
        "final_subset_sha256": _sha(SUBSET),
        "final_rows": len(subset),
        "final_domains": sorted({r["domain"] for r in subset}),
        "final_template_families": len({r["template_family"] for r in subset}),
        "final_answerable": sum(1 for r in subset if r.get("gold_spans")),
        "final_unanswerable": sum(1 for r in subset if not r.get("gold_spans")),
        "final_cross_context_negatives": sum(
            1 for r in subset if r.get("negative") == "cross_context_fact_key"
        ),
        "candidate_manifest": str(CAND / "manifest.json"),
        "candidate_manifest_sha256": _sha(CAND / "manifest.json"),
        "heads": {
            name: _sha(CAND / rel / "head.safetensors")
            for name, rel in (
                ("reader", "models/rust/reader"),
                ("ranker", "models/rust/ranker"),
                ("verifier", "models_rust_new/verifier"),
            )
        },
        "selector_artifact": str(
            ROOT / "organ/grounded/artifacts/answerability/candidate_b_selector.json"
        ),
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
    FREEZE.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    print(json.dumps(freeze, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
