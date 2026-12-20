#!/usr/bin/env python3
"""Re-score the 120-case independent-judge sample after a TCEA run.

The independent judge is an LLM (session model) that judged the baseline 120
blinded batches; re-running it needs a model server, which this CPU-only
session does not have.  This script therefore reuses the baseline label for
every row whose prediction did not change (the judge sees the same
question/gold/response, so its label cannot change), and marks changed rows
as PENDING: they are printed with the official prompt text so they can be
judged by hand and filled in.

Usage:
  python3 rescore_independent.py --before tcea_off.json --after tcea_full.json \
      --labels labels_pass1.tsv --out rescore_full.json
"""
import argparse
import json
import re

# Official per-type prompt heads (tool_system/lme_judge.py ports them
# verbatim); only enough to print a changed case for a blinded hand judge.
PROMPT_GENERIC = (
    "Question: {q}\n\nCorrect Answer: {g}\n\nModel Response: {r}\n\n"
    "Is the model response correct? Answer yes or no only.")


def load_rows(path):
    d = json.load(open(path))
    return {r["base_qid"]: r for r in d.get("rows") or []
            if r.get("variant") in (None, "baseline")}


def load_labels(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] in ("yes", "no"):
                out[parts[0]] = parts[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    before = load_rows(args.before)
    after = load_rows(args.after)
    labels = load_labels(args.labels)
    common = [q for q in before if q in after and q in labels]
    changed = [q for q in common if before[q].get("pred") != after[q].get("pred")]
    judged = {"yes": 0, "no": 0}
    for q in common:
        if q not in changed:
            judged[labels[q]] += 1
    rows = []
    for q in changed:
        r = after[q]
        rows.append({"qid": q, "type": r.get("type"), "abst": r.get("abst"),
                     "question": r.get("question"), "gold": r.get("gold"),
                     "before": before[q].get("pred"),
                     "after": r.get("pred"), "baseline_judge": labels.get(q),
                     "prompt": PROMPT_GENERIC.format(
                         q=r.get("question"), g=r.get("gold"),
                         r=r.get("pred"))})
    out = {
        "n": len(common),
        "answerable": sum(1 for q in common if not after[q].get("abst")),
        "unchanged_judged": judged,
        "changed": rows,
        "changed_n": len(rows),
        "note": ("changed rows are PENDING a blinded hand judge; the reused "
                 "labels are the baseline independent-judge pass-1 labels"),
    }
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "answerable", "changed_n",
                                         "unchanged_judged")}, indent=1))
    for r in rows:
        print("\n=== %s (%s)\n%s" % (r["qid"], r["type"], r["prompt"]))


if __name__ == "__main__":
    main()
