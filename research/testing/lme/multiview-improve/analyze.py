#!/usr/bin/env python3
"""Per-view attribution for a multi-view LME run.

Joins a qa_bench report (rows with gold/EM) to the REBAR_MULTIVIEW_TRACE
JSONL by question text.  The trace holds one record per answer-path
invocation, including the teaching statements the harness sends through the
same consumer, so records are first reduced to the LAST record per graded
question.  Reports, per view:

  n        questions where the view produced at least one candidate
  ok       candidates the admission predicate accepted
  pool     questions where a candidate of the view equalled the gold answer
  chosen   times the view supplied the final answer
  c-ok     those that were correct
  gain     chosen and correct while the base answer was wrong
  loss     chosen and wrong while the base answer was right
  wet      chosen and wrong while the base answer was wrong too

Plus the pool's gold recall (any view) and the abstention split: answerable
questions that stayed refused, and _abs questions that lost their refusal.

Usage: analyze.py REPORT.json TRACE.jsonl [--dump-qid QID]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
import longmemeval_run as L  # noqa: E402


def correct(pred, gold):
    if not pred or gold is None:
        return False
    em, _f1 = L.em_f1(str(pred), [gold])
    return em == 1


def load_report(path):
    d = json.load(open(path, encoding="utf-8"))
    rows = [r for r in d["rows"] if r.get("variant", "baseline") == "baseline"]
    return d, rows


def load_trace(path, rows):
    by_q = {}
    for r in rows:
        by_q.setdefault(r["question"], []).append(r)
    last = {}
    teaches = 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # torn line from a concurrent writer
        q = rec.get("q")
        if q not in by_q:
            teaches += 1
            continue
        last[q] = rec
    return last, teaches


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("trace")
    ap.add_argument("--dump-qid", action="append", default=None)
    ap.add_argument("--by-type", action="store_true")
    args = ap.parse_args(argv)
    data, rows = load_report(args.report)
    by_qid = {}
    for r in rows:
        by_qid.setdefault(r["qid"], r)
    last, teaches = load_trace(args.trace, rows)
    stats = {}
    joined = 0
    base_ok = base_bad = 0
    final_ok = 0
    pool_gold = 0
    by_type = {}
    abs_total = abs_kept = 0
    ans_abst = ans_filled = 0
    for q, rec in last.items():
        row = by_qid.get(next((r["qid"] for r in rows if r["question"] == q), None))
        if row is None:
            continue
        joined += 1
        gold = row["gold"]
        base = rec.get("base") or ""
        b_ok = correct(base, gold)
        f_ok = bool(row["em"])
        base_ok += b_ok
        base_bad += not b_ok
        final_ok += f_ok
        cands = rec.get("candidates") or []
        any_gold = any(correct(c.get("value"), gold) for c in cands)
        pool_gold += any_gold
        t = by_type.setdefault(row["type"], {
            "n": 0, "base": 0, "final": 0, "pool": 0})
        t["n"] += 1
        t["base"] += b_ok
        t["final"] += f_ok
        t["pool"] += any_gold
        if row["abst"]:
            abs_total += 1
            abs_kept += bool(row["ok"])
        else:
            ans_abst += rec.get("base_status") in ("abstain", "error")
            ans_filled += (rec.get("base_status") in ("abstain", "error")
                           and bool(row["pred"]) and not row["abst"])
        chosen = rec.get("chosen") or {}
        c_view = chosen.get("view") if chosen else None
        c_val = chosen.get("value") if chosen else None
        c_ok = correct(c_val, gold) if c_val else False
        for cand in cands:
            view = cand.get("view")
            st = stats.setdefault(view, {
                "n": 0, "ok": 0, "pool": 0, "chosen": 0, "gain": 0,
                "loss": 0, "wet": 0, "chosen_ok": 0})
            st["n"] += 1
            st["ok"] += bool(cand.get("ok"))
            if correct(cand.get("value"), gold):
                st["pool"] += 1
            if view == c_view and cand.get("value") == c_val:
                st["chosen"] += 1
                st["chosen_ok"] += c_ok
                if c_ok and not b_ok:
                    st["gain"] += 1
                elif not c_ok and b_ok:
                    st["loss"] += 1
                elif not c_ok:
                    st["wet"] += 1
        if args.dump_qid and row["qid"] in args.dump_qid:
            print(json.dumps({"qid": row["qid"], "gold": gold, "base": base,
                              "final": row["pred"], "chosen": chosen,
                              "reason": rec.get("reason"),
                              "candidates": cands}, indent=1)[:12000])
    print("rows %d joined %d (teach-path records %d skipped)"
          % (len(rows), joined, teaches))
    print("base correct %d wrong %d; final correct %d; pool has gold %d (%.4f)"
          % (base_ok, base_bad, final_ok, pool_gold,
             pool_gold / joined if joined else 0))
    print("abstention cases kept refusal %d/%d; answerable base abstentions %d "
          "filled %d" % (abs_kept, abs_total, ans_abst, ans_filled))
    if args.by_type:
        print("%-26s %4s %6s %6s %6s" % ("type", "n", "base", "final", "pool"))
        for t, d in sorted(by_type.items()):
            print("%-26s %4d %6d %6d %6d"
                  % (t, d["n"], d["base"], d["final"], d["pool"]))
    print("%-10s %5s %5s %5s %6s %6s %6s %5s %6s"
          % ("view", "n", "ok", "pool", "chosen", "c-ok", "gain", "loss",
             "wet"))
    for view, st in sorted(stats.items(), key=lambda kv: -kv[1]["chosen"]):
        print("%-10s %5d %5d %5d %6d %6d %6d %5d %6d"
              % (view, st["n"], st["ok"], st["pool"], st["chosen"],
                 st["chosen_ok"], st["gain"], st["loss"], st["wet"]))


if __name__ == "__main__":
    main()
