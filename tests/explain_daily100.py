#!/usr/bin/env python3
"""Daily-100 explanation run for ``organ.explain``, scored by the real bench.

The Daily-100 harness scores the product engine. This runs the same twenty
explanation cases through the explanation engine directly - same dataset,
same per-case workspace, same replayed web fixtures, same grounding and
usefulness scorer - so the module's contribution is measured without
changing the product path or the benchmark.

    python3 tests/explain_daily100.py            # replay, table
    python3 tests/explain_daily100.py --json out.json -v
    python3 tests/explain_daily100.py --baseline /path/to/report.json

``--baseline`` prints the useful-rate delta against an earlier report (the
engine's own report from ``daily100_bench.py -k explanation --json`` is a
valid baseline: both files carry per-category rates and per-case rows).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _path in (ROOT, os.path.join(ROOT, "tool_system")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import daily100_bench as bench  # noqa: E402
from organ import explain  # noqa: E402


class ExplainSUT:
    """The explanation engine behind the bench's SUT seam."""

    def __init__(self, workspace_root):
        self.workspace_root = workspace_root

    def respond(self, text, session):
        card = explain.answer(text, workspace_root=self.workspace_root)
        out = {
            "status": "abstain" if card.abstained else "done",
            "value": card.render(),
            "reason": card.reason or None,
        }
        if card.sources:
            # structured source list: tool output, so the grounding check can
            # see the same provenance the card cites
            out["sources"] = [src.listing() for src in card.sources]
        return out


def run_case(case, fixture_dir, offline=True):
    workspace = bench.Workspace(case, fixture_dir)
    try:
        web = bench.load_web_fixture(case, fixture_dir)
        before = workspace.snapshot()
        turns = [workspace.turn_text(t) for t in case["turns"]]
        evidence = bench.case_evidence(case, workspace, web, turns)
        sut = ExplainSUT(workspace.path)
        responses, started = [], time.perf_counter()
        with bench.replay_web(web, offline=offline):
            for text in turns:
                responses.append(sut.respond(text, case["session"]))
        elapsed = (time.perf_counter() - started) * 1000.0
        after = workspace.snapshot()
        return bench.score_case(case, responses, elapsed, workspace, before,
                                after, evidence)
    finally:
        workspace.close()


def run(dataset, fixture_dir, only="", verbose=False):
    cases = [c for c in bench.load_cases(dataset)
             if c["category"] == "explanation"]
    if only:
        cases = [c for c in cases if only.lower() in c["id"].lower()
                 or only.lower() in c["subcategory"].lower()]
    rows = []
    for i, case in enumerate(cases, 1):
        row = run_case(case, fixture_dir)
        rows.append(row)
        if verbose:
            print("[%2d/%2d] %-12s %-22s %-4s %7.1fms %s" % (
                i, len(cases), row["subcategory"], row["id"],
                "PASS" if row["passed"] else "fail", row["elapsed_ms"],
                row["note"][:70]), file=sys.stderr)
    report = bench.summarize(rows)
    report["rows"] = rows
    report["sut"] = "explain"
    report["mode"] = "replay"
    return report


def format_table(report):
    lines = []
    head = ("%-16s %4s %7s %7s %7s %8s" %
            ("subcategory", "n", "useful", "ground", "abstain", "p95ms"))
    lines += [head, "-" * len(head)]
    groups = [("overall", report["overall"])]
    by_sub = {}
    for row in report["rows"]:
        by_sub.setdefault(row["subcategory"], []).append(row)
    for name in sorted(by_sub):
        groups.append((name, bench.summarize(by_sub[name])["overall"]))

    def fmt(value):
        return "-" if value is None else "%.1f" % value

    for name, block in groups:
        lines.append("%-16s %4d %6s%% %6s%% %6s%% %8s" % (
            name, block["n"], fmt(block["useful_answer_rate"]),
            fmt(block["grounding_integrity"]),
            fmt(block["abstention_precision"]), fmt(block["local_p95_ms"])))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=bench.DEFAULT_DATASET)
    ap.add_argument("--fixtures", default=bench.FIXTURE_DIR)
    ap.add_argument("--json", metavar="PATH")
    ap.add_argument("--baseline", metavar="PATH",
                    help="an earlier report to print the useful-rate delta against")
    ap.add_argument("-k", "--only", default="")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    report = run(args.dataset, args.fixtures, args.only, args.verbose)
    print(format_table(report))
    if args.baseline:
        with open(args.baseline, encoding="utf-8") as fh:
            base = json.load(fh)
        base_rate = (base.get("by_category", {}).get("explanation", {})
                     or base.get("overall", {})).get("useful_answer_rate")
        now = report["overall"]["useful_answer_rate"]
        if base_rate is not None:
            print("\nuseful delta vs baseline: %+.1f points (%s -> %s)" % (
                now - base_rate, base_rate, now))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, sort_keys=True)
            fh.write("\n")
        print("\nreport written to %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
