#!/usr/bin/env python3
"""Re-decide stored NLI rows under alternative OOD priors, without the model.

`run_nli.py` writes every per-item probability to a ``.rows.jsonl`` sidecar.
This script joins those rows back to the prepared slices and replays the
decision layers (prior -> deterministic override -> abstain guard) for any
number of candidate parameter sets. That keeps prior selection off the
reported slices: fit on dev, then evaluate candidates here instead of
rerunning the 75-minute benchmark for each one.

Example:
    python bench/multibench/reanalyze_nli.py \\
        --params '{"w_ent": 2.0}' \\
        --params-file bench/multibench/nli_calibration.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from nli_scoring import (apply_prior, binary_metrics, decide, pair_support,  # noqa: E402
                         pairwise_assignments, three_class_metrics)
from organ.non_generative_pipeline import (  # noqa: E402
    verify_nli_deterministic_override)

SLICE_FILES = {
    "fever": "fever_1k.json",
    "anli_r3": "anli_r3_1k.json",
    "halueval_qa": "halueval_qa_500.json",
    "halueval_summarization": "halueval_sum_500.json",
}
THREE_CLASS = ("fever", "anli_r3")
HALUEVAL = ("halueval_qa", "halueval_summarization")


def load_rows(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def text_lookup(prepared_dir):
    """Map (slice, id) -> (evidence, claim) from the prepared slices."""
    out = {}
    for key in THREE_CLASS:
        with open(os.path.join(prepared_dir, SLICE_FILES[key]), encoding="utf-8") as fh:
            data = json.load(fh)
        out[key] = {r["id"]: (r["premise"], r["hypothesis"]) for r in data["rows"]}
    for key, fields in (("halueval_qa", ("evidence", "correct", "hallucinated")),
                        ("halueval_summarization", ("evidence", "correct", "hallucinated"))):
        with open(os.path.join(prepared_dir, SLICE_FILES[key]), encoding="utf-8") as fh:
            data = json.load(fh)
        lookup = {}
        for r in data["rows"]:
            lookup[(r["id"], 0)] = (r[fields[0]], r[fields[1]])
            lookup[(r["id"], 1)] = (r[fields[0]], r[fields[2]])
        out[key] = lookup
    return out


def _decide(evidence, claim, probs, params):
    calibrated = apply_prior(probs, params)
    ent, con, ins, _reason = verify_nli_deterministic_override(
        evidence, claim, *calibrated)
    return decide((ent, con, ins), params)[0], calibrated


def evaluate(rows, texts, params):
    per_slice = {}
    for key in THREE_CLASS:
        gold, pred = [], []
        for r in rows:
            if r["slice"] != key:
                continue
            evidence, claim = texts[key][r["id"]]
            label, _ = _decide(evidence, claim, r["probs_raw"], params)
            gold.append(r["gold"])
            pred.append(label)
        per_slice[key] = three_class_metrics(gold, pred)
    for key in HALUEVAL:
        out_rows = []
        for r in rows:
            if r["slice"] != key:
                continue
            evidence, claim = texts[key][(r["pair_id"], r["gold_hallucinated"])]
            _label, calibrated = _decide(evidence, claim, r["probs_raw"], params)
            out_rows.append({
                "pair_id": r["pair_id"],
                "gold_hallucinated": r["gold_hallucinated"],
                "support": pair_support(calibrated, r["containment"], r["short"]),
            })
        assigned = pairwise_assignments(out_rows, "support")
        for r in out_rows:
            r["pred"] = assigned.get((r["pair_id"], r["gold_hallucinated"]), 0)
        per_slice[key] = binary_metrics(out_rows, "pred")
    return per_slice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="/data/agent-work/tmp/multibench-results/nli.rows.jsonl")
    ap.add_argument("--prepared", default="/data/agent-work/tmp/multibench-prepared")
    ap.add_argument("--params", action="append", default=[],
                    help="JSON object, repeatable")
    ap.add_argument("--params-file", action="append", default=[],
                    help="calibration JSON with a 'params' key, repeatable")
    args = ap.parse_args()

    rows = load_rows(args.rows)
    texts = text_lookup(args.prepared)
    candidates = [("identity", {})]
    for raw in args.params:
        candidates.append((raw, json.loads(raw)))
    for path in args.params_file:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        candidates.append((os.path.basename(path), payload.get("params", payload)))

    for name, params in candidates:
        res = evaluate(rows, texts, params)
        print("==", name, json.dumps(params, sort_keys=True))
        for key in SLICE_FILES:
            m = res[key]
            if key in THREE_CLASS:
                print("  %-20s acc=%.4f mF1=%.4f FE=%.4f ent=%d" % (
                    key, m["accuracy"], m["macro_f1"],
                    m["false_entailment_rate"], m["entailment_predictions"]))
            else:
                print("  %-20s pairAcc=%.4f FPR=%.4f recall=%.4f F1=%.4f" % (
                    key, m["accuracy"], m["false_positive_rate"],
                    m["hallucination_recall"], m["hallucination_f1"]))


if __name__ == "__main__":
    main()
