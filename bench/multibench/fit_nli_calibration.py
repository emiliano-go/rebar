#!/usr/bin/env python3
"""Fit the NLI OOD prior / abstain guard on ANLI R1+R2 dev.

The reported slices (FEVER dev, ANLI R3 test, HaluEval) are never used for
fitting. The prior is a log-space class reweighting plus an entailment-margin
abstain guard; the grid search maximizes dev macro-F1 subject to a
false-entailment cap. Output: ``nli_calibration.json`` next to this script.

The dev-optimal prior can still break the same false-entailment cap on a
shifted domain. ``--override-params`` records a shipped safety backoff while
keeping the dev optimum in the artifact as provenance; ``--reuse-dev-rows``
reuses the saved dev probabilities so a backoff costs no model time.
"""
from __future__ import annotations

import argparse
import json
import os

from common import configure_env, load_prepared, write_json
from nli_scoring import eval_params, fit_prior
from run_nli import get_backend

HERE = os.path.dirname(os.path.abspath(__file__))
DEV_ROWS_OUT = "/data/agent-work/tmp/multibench-results/nli_calibration_dev.json"


def _dev_rows(args):
    if args.reuse_dev_rows and os.path.exists(args.reuse_dev_rows):
        with open(args.reuse_dev_rows, encoding="utf-8") as fh:
            return json.load(fh)["rows"]
    backend = get_backend()
    data = load_prepared("anli_dev_1k.json")
    items = data["rows"][: args.limit] if args.limit else data["rows"]
    rows = []
    for item in items:
        probs = backend.verify_nli(item["premise"], item["hypothesis"])
        rows.append({"id": item["id"], "round": item.get("round"),
                     "gold": item["label"], "probs": [float(x) for x in probs]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "nli_calibration.json"))
    ap.add_argument("--dev-rows-out", default=DEV_ROWS_OUT)
    ap.add_argument("--reuse-dev-rows", default=None,
                    help="read saved dev probabilities instead of running the model")
    ap.add_argument("--override-params", default=None,
                    help="JSON prior to ship instead of the dev optimum")
    ap.add_argument("--selection-note", default=None,
                    help="why the shipped prior differs from the dev optimum")
    ap.add_argument("--max-false-entailment", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    configure_env()
    rows = _dev_rows(args)
    dev_params, dev_metrics = fit_prior(
        rows, max_false_entailment=args.max_false_entailment)
    shipped = json.loads(args.override_params) if args.override_params else dev_params
    shipped_metrics = eval_params(rows, shipped) if shipped != dev_params else dev_metrics

    payload = {
        "params": shipped,
        "dev_metrics": shipped_metrics,
        "dev_optimal_params": dev_params,
        "dev_optimal_metrics": dev_metrics,
        "provenance": {
            "dev_split": "facebook/anli R1+R2 dev (calibration only)",
            "dev_rows": len(rows),
            "max_false_entailment": args.max_false_entailment,
            "objective": "max dev macro_f1 under false-entailment cap",
            "selection_note": args.selection_note,
        },
    }
    if args.dev_rows_out:
        with open(args.dev_rows_out, "w", encoding="utf-8") as fh:
            json.dump({"rows": rows, "params": shipped,
                       "dev_metrics": shipped_metrics,
                       "dev_optimal_params": dev_params,
                       "dev_optimal_metrics": dev_metrics}, fh)
        print("wrote %s (%d dev rows)" % (args.dev_rows_out, len(rows)))
    write_json(args.out, payload)
    print("shipped:", shipped)
    print("dev:", {k: shipped_metrics[k] for k in (
        "n", "accuracy", "macro_f1", "false_entailment_rate",
        "entailment_predictions")})
    print("dev-optimal:", dev_params,
          {k: dev_metrics[k] for k in ("macro_f1", "false_entailment_rate")})


if __name__ == "__main__":
    main()
