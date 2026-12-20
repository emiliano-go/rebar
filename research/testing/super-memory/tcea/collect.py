#!/usr/bin/env python3
"""Collect compact TCEA run artifacts from the scratch root into the results dir.

The full qa_bench reports are megabytes of per-row payloads; what a reader
needs to check the report is the summary, the per-type table and the TCEA
decision counts.  This script writes:

``run_summaries.json``  one entry per run: n, EM, F1, judge, per type
``trace_decisions.json`` state-layer decisions per trace: calls, distinct
                        questions, aspect of the selected mention, consumer
                        clock drops

Usage: python3 collect.py [--root /data/agent-work/tcea-work] [--out .]
"""
import argparse
import glob
import json
import os


def summary_of(path):
    try:
        d = json.load(open(path))
    except Exception:
        return None
    s = d.get("summary")
    if not isinstance(s, dict):
        return None
    j = s.get("judge") or {}
    ans = j.get("answerable") or {}
    return {
        "n": s.get("n"),
        "n_answerable": s.get("n_answerable"),
        "em": s.get("em"),
        "f1": s.get("f1"),
        "em_alt": s.get("em_alt"),
        "f1_alt": s.get("f1_alt"),
        "contains_gold": s.get("contains_gold"),
        "local_judge": {k: ans.get(k) for k in ("n", "correct", "accuracy")},
        "per_type": {
            t: {"n": v.get("n"), "em": v.get("em"), "f1": v.get("f1"),
                "judge": ((j.get("per_type") or {}).get(t) or {}).get("correct"),
                "judge_n": ((j.get("per_type") or {}).get(t) or {}).get("n")}
            for t, v in sorted((s.get("per_type") or {}).items())},
        "variants": s.get("variants"),
        "split": s.get("split"),
        "errors": s.get("errors"),
        "ingest_ok": s.get("ingest_ok"),
        "abstain_ok": s.get("abstain_ok"),
    }


def trace_of(path):
    calls = 0
    qs = set()
    aspects = {}
    drops = 0
    try:
        fh = open(path)
    except OSError:
        return None
    for line in fh:
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("stage") != "state_key":
            continue
        calls += 1
        qs.add(d.get("q"))
        a = d.get("aspect") or "absent"
        aspects[a] = aspects.get(a, 0) + 1
        if (d.get("admitted") or 0) < (d.get("chain") or 0):
            drops += 1
    return {"calls": calls, "distinct_questions": len(qs),
            "selected_aspect": aspects, "consumer_clock_drops": drops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/agent-work/tcea-work")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    runs = {}
    for path in sorted(glob.glob(os.path.join(args.root, "*.json"))):
        name = os.path.basename(path)[:-5]
        if name.startswith("annot") or name == "probe":
            continue
        got = summary_of(path)
        if got:
            runs[name] = got
    traces = {}
    for path in sorted(glob.glob(os.path.join(args.root, "trace_*.jsonl"))):
        name = os.path.basename(path)[6:-6]
        got = trace_of(path)
        if got:
            traces[name] = got
    json.dump(runs, open(os.path.join(args.out, "run_summaries.json"), "w"),
              indent=1, sort_keys=True)
    json.dump(traces, open(os.path.join(args.out, "trace_decisions.json"), "w"),
              indent=1, sort_keys=True)
    print("runs:", ", ".join(sorted(runs)))
    print("traces:", ", ".join(sorted(traces)))


if __name__ == "__main__":
    main()
