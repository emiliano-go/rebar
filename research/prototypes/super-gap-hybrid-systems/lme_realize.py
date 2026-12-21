#!/usr/bin/env python3
"""Gold-free answer realisation on the saved LongMemEval rows.

The question names the kind of value it wants; the reader returns a phrase
that contains that value plus framing ("yeah, the GPS", "stay on Oahu",
"2 months" for a count in months).  This prototype applies type-directed
realisation only - no gold, no answer lookup, no training - and measures the
EM/F1 change on all 500 saved rows and on the 120 independent-judge rows.

Rules (pre-registered, applied in order, idempotent):
  R0  strip a leading interjection ("yeah, ", "oh, ", "well, ")
  R1  count/duration question -> the first quantity (number + unit)
  R2  place question -> drop a leading verb/preposition frame
  R3  date question -> the first date-like expression
  R4  strip surrounding quotes and a trailing clause after ';'
  R5  never empty an answer that was non-empty
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import longmemeval_run as L  # noqa: E402

REPORT = os.path.join(ROOT, "research", "lme_llm_judge",
                      "qa_bench_main_full_local.json")
LABELS = os.path.join(ROOT, "research", "lme_llm_judge", "results_pass1.json")

INTERJECT = re.compile(r"^(?:yeah|oh|well|so|ok|okay|hmm|sure)[,!\s]+", re.I)
QUANTITY = re.compile(
    r"-?\$?\d[\d,]*(?:\.\d+)?\s*(?:%|percent|days?|weeks?|months?|years?|hours?|"
    r"minutes?|seconds?|dollars?|USD|km|miles?|kg|pounds?|times?)?", re.I)
DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|"
    r"August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?"
    r"(?:,?\s*\d{4})?|\d{1,2}/\d{1,2}/\d{2,4}|last\s+\w+|yesterday|today)\b",
    re.I)
FRAME = re.compile(r"^(?:stay(?:ing)?\s+(?:on|in|at)|live[sd]?\s+in|located\s+in|"
                   r"based\s+in|went\s+to|moved\s+to|from|in|at|on)\s+", re.I)
TRAIL = re.compile(r"\s*;\s*.*$")


def realise(question: str, pred: str) -> tuple[str, list[str]]:
    if not isinstance(pred, str) or not pred.strip():
        return pred, []
    out = pred.strip()
    ops = []
    m = INTERJECT.match(out)
    if m:
        out = out[m.end():].strip()
        ops.append("R0")
    q = question.lower()
    if re.search(r"\bhow (?:many|much|long)\b", q):
        m = QUANTITY.search(out)
        if m:
            out = m.group(0).strip()
            ops.append("R1")
    elif q.startswith("where") or " where " in q:
        m = FRAME.match(out)
        if m:
            out = out[m.end():].strip()
            ops.append("R2")
    elif q.startswith("when") or "what date" in q or "which day" in q:
        m = DATE.search(out)
        if m:
            out = m.group(0).strip()
            ops.append("R3")
    t = TRAIL.sub("", out)
    if t != out:
        out = t.strip()
        ops.append("R4")
    if len(out) >= 2 and out[0] == out[-1] and out[0] in "\"'":
        out = out[1:-1].strip()
        ops.append("R4q")
    if not out:
        return pred, []
    return out, ops


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "lme_realize_results.json"))
    args = ap.parse_args()
    rep = json.load(open(REPORT))
    rows = rep["rows"]
    labels = {}
    if os.path.exists(LABELS):
        lab = json.load(open(LABELS))
        for item in (lab if isinstance(lab, list) else lab.get("labels") or ()):
            if isinstance(item, dict) and "qid" in item:
                labels[str(item["qid"])] = bool(item.get("label"))
    agg = {"before": {"em": 0, "f1": 0.0, "n": 0},
           "after": {"em": 0, "f1": 0.0, "n": 0}}
    changed = []
    by_type = {}
    judge_sub = {"before": {"em": 0, "n": 0}, "after": {"em": 0, "n": 0}}
    for row in rows:
        if row.get("abst") or str(row.get("gold", "")).lower().startswith(
                "the information provided is not enough"):
            continue
        golds = L.gold_refs(row["gold"])
        em0, f10 = L.em_f1(row.get("pred") or "", golds)
        new, ops = realise(row["question"], row.get("pred") or "")
        em1, f11 = L.em_f1(new, golds)
        for k, em, f1 in (("before", em0, f10), ("after", em1, f11)):
            agg[k]["em"] += em
            agg[k]["f1"] += f1
            agg[k]["n"] += 1
        t = by_type.setdefault(row["type"], {"n": 0, "em0": 0, "em1": 0})
        t["n"] += 1
        t["em0"] += em0
        t["em1"] += em1
        if row["qid"] in labels:
            for k, em in (("before", em0), ("after", em1)):
                judge_sub[k]["em"] += em
                judge_sub[k]["n"] += 1
        if em1 != em0:
            changed.append({"qid": row["qid"], "type": row["type"],
                            "question": row["question"], "pred": row["pred"],
                            "new": new, "gold": row["gold"], "ops": ops,
                            "em0": em0, "em1": em1, "judge": labels.get(row["qid"])})
    print("answerable rows:", agg["before"]["n"])
    for k in ("before", "after"):
        a = agg[k]
        print(f"  {k:6s} EM {a['em']/a['n']:.4f}  F1 {a['f1']/a['n']:.4f}")
    print("\nper type (EM before -> after):")
    for t, a in sorted(by_type.items()):
        print(f"  {t:26s} {a['n']:3d}  {a['em0']/a['n']:.3f} -> {a['em1']/a['n']:.3f}")
    print("\nchanged rows:", len(changed),
          " gains:", sum(1 for c in changed if c["em1"] > c["em0"]),
          " losses:", sum(1 for c in changed if c["em1"] < c["em0"]))
    for c in changed[:25]:
        print(f"  {c['qid']:18s} {c['type'][:18]:18s} {c['pred'][:32]!r} -> "
              f"{c['new'][:32]!r} (gold {c['gold'][:28]!r}) {c['ops']} "
              f"EM {c['em0']}->{c['em1']} judge={c['judge']}")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump({"aggregate": agg, "by_type": by_type,
                   "judge_subset": judge_sub, "changed": changed}, fh, indent=1)
    print("\nwrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
