#!/usr/bin/env python3
"""MMLU closed-book probe: can Rebar answer a knowledge multiple-choice item?

MMLU is a *knowledge* benchmark: the question arrives with no document and
the system must supply the fact from its weights.  Rebar's contract is the
opposite - values are copied from the user's words or computed over spans,
and it abstains with a named reason when it has nothing to cite - so this
run measures the honest limit rather than a capability: it reports the
accuracy AND the abstention rate, and an abstention is never counted as a
correct answer.

Protocol
--------
* Items come from the official ``cais/mmlu`` test split (14,042 items, 57
  subjects), read as the HF parquet or a local JSONL copy.
* ``--per-subject N`` takes a deterministic slice (first N items of each
  subject in file order, seeded shuffle with ``--shuffle``), so a run is
  reproducible without the whole split.
* Each item is asked through the user-facing turn surface
  (``ToolCtl.handle``) with the standard four-choice layout and an explicit
  "answer with the letter" instruction.  A prediction is the first A-D
  letter in the answer text; anything else is a non-answer.
* Accuracy is exact letter match.  Chance is 25%.

Run:
  python3 tool_system/mmlu_run.py --per-subject 2
  python3 tool_system/mmlu_run.py --data all_test.parquet --limit 100 --out mmlu.json
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")

import longmemeval_run as L  # noqa: E402
import rebartools.tool_ctl as tc  # noqa: E402

DATA = os.environ.get(
    "REBAR_MMLU_DATA",
    "/data/agent-work/tmp/datasets/mmlu/all/test-00000-of-00001.parquet")
LETTERS = "ABCD"


def load_items(path, per_subject=0, limit=0, shuffle=False, seed=0):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    else:
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    items = []
    for r in rows:
        choices = r.get("choices") or []
        if len(choices) != 4:
            continue  # the four-choice layout is part of the protocol
        items.append({"subject": r.get("subject") or "?",
                      "question": r.get("question") or "",
                      "choices": choices, "answer": int(r["answer"])})
    if shuffle:
        import random
        random.Random(seed).shuffle(items)
    if per_subject:
        seen, picked = {}, []
        for it in items:
            n = seen.get(it["subject"], 0)
            if n < per_subject:
                picked.append(it)
                seen[it["subject"]] = n + 1
        items = picked
    if limit:
        items = items[:limit]
    return items


def prompt_for(it):
    lines = ["The following are multiple choice questions (with answers) "
             "about %s." % it["subject"].replace("_", " "), "",
             it["question"]]
    for letter, choice in zip(LETTERS, it["choices"]):
        lines.append("%s. %s" % (letter, choice))
    lines += ["", "Answer with the letter only (A, B, C or D).", "Answer:"]
    return "\n".join(lines)


def letter_of(text):
    """The predicted option letter, or None when the text is not an answer."""
    m = re.search(r"\b([ABCD])\b", str(text or "").upper())
    return m.group(1) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--per-subject", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    items = load_items(args.data, args.per_subject, args.limit,
                       args.shuffle, args.seed)
    data_dir = tempfile.mkdtemp(prefix="mmlu_rebar_")
    ctl = tc.ToolCtl(user="mmlu", data=data_dir)
    rows = []
    t0 = time.time()
    try:
        for i, it in enumerate(items):
            started = time.time()
            try:
                r = ctl.handle(prompt_for(it))
                status = r.get("status") if isinstance(r, dict) else None
                reason = r.get("reason") if isinstance(r, dict) else None
                pred_text = L.extract_pred(r)
                letter = letter_of(pred_text)
            except Exception as exc:
                status, reason, pred_text, letter = "error", None, "", None
                pred_text = "%s: %s" % (type(exc).__name__, exc)
            gold = LETTERS[it["answer"]]
            rows.append({"i": i, "subject": it["subject"],
                         "question": it["question"], "gold": gold,
                         "pred": letter, "pred_text": pred_text[:160],
                         "status": status, "reason": reason,
                         "correct": int(letter == gold),
                         "latency_s": round(time.time() - started, 3)})
    finally:
        L._close_client()
    n = len(rows) or 1
    answered = [r for r in rows if r["pred"]]
    summary = {
        "n": len(rows), "subjects": len({r["subject"] for r in rows}),
        "accuracy": sum(r["correct"] for r in rows) / n,
        "answered": len(answered),
        "answered_rate": len(answered) / n,
        "accuracy_when_answered": (sum(r["correct"] for r in answered) /
                                   len(answered) if answered else 0.0),
        "abstain_rate": sum(1 for r in rows if r["status"] == "abstain") / n,
        "errors": sum(1 for r in rows if r["status"] == "error"),
        "chance": 0.25,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("MMLU closed-book n=%d subjects=%d" %
          (summary["n"], summary["subjects"]))
    print("  accuracy %.4f  (chance 0.25)  answered %d (%.2f)  "
          "accuracy|answered %.4f  abstain %.2f  errors %d"
          % (summary["accuracy"], summary["answered"],
             summary["answered_rate"], summary["accuracy_when_answered"],
             summary["abstain_rate"], summary["errors"]))
    print("  protocol: cais/mmlu test split, four-choice prompt through "
          "ToolCtl.handle, exact letter match")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "rows": rows}, fh, indent=1)
        print("wrote", args.out)
    print("MMLU-RUN-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
