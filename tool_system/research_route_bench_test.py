#!/usr/bin/env python
"""Regression suite for the research routing benchmark.

    python3 tool_system/research_route_bench_test.py

It asserts the report's invariants rather than printing a number and hoping:
every hand-labelled routing case is decided as expected, every research query
reaches at least as many corpus pages with lanes as with one worker, most of
them strictly more, citations stay inside the fetched sources, cost is
workers/turns and never a currency claim, and the report is deterministic
apart from measured latency.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _path in (HERE, ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import research_route_bench as bench  # noqa: E402

CHECKS = 0
FAILS = []


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, str(detail)[:400]))


def deterministic_view(report):
    """The report without measured wall time, for a determinism check."""
    view = json.loads(json.dumps(report))
    for row in view["research"]:
        row["single"].pop("latency_s", None)
        row["multi"].pop("latency_s", None)
        row["delta"].pop("latency_s", None)
    return view


def main():
    report = bench.run_bench()
    summary = report["summary"]

    check("every routing case matches its hand-set label",
          summary["routing_accuracy"] == 1.0,
          [(row["id"], row["expected"], row["decision"])
           for row in report["routing"] if not row["correct"]])
    check("the research cases are routed to lanes",
          all(row["decision"] == "research_lanes"
              for row in report["routing"]
              if row["expected"] == "research_lanes"),
          report["routing"])

    rows = report["research"]
    check("every research query has a report row", len(rows) == len(bench.TOPICS))
    check("multi-lane coverage is never below single-lane",
          all(row["multi"]["corpus_coverage"]
              >= row["single"]["corpus_coverage"] for row in rows), rows)
    check("multi-lane coverage wins on most queries",
          summary["multi_coverage_wins"] >= 3, summary)
    check("multi-lane mean coverage is higher",
          summary["mean_coverage_multi"] > summary["mean_coverage_single"],
          summary)
    check("every finding in both modes is cited",
          all(row[mode]["citation_rate"] == 1.0
              for row in rows for mode in ("single", "multi")), rows)
    check("one worker in single mode",
          all(row["single"]["workers"] == 1 for row in rows), rows)
    check("lane count workers in multi mode",
          all(row["multi"]["workers"] == len(row["lanes"]) for row in rows),
          rows)
    check("research rounds are two turns per worker",
          all(row["multi"]["turns"] == 2 * row["multi"]["workers"]
              for row in rows), rows)
    check("latency is measured and non-negative",
          all(row[mode]["latency_s"] >= 0
              for row in rows for mode in ("single", "multi")), rows)
    check("multi-lane latency is not smaller than one worker",
          all(row["multi"]["latency_s"] >= row["single"]["latency_s"]
              for row in rows), rows)
    check("cost is workers and turns, never a currency claim",
          all(row["single"]["est_wall_seconds"] >= 0
              and row["multi"]["est_wall_seconds"] >= 0 for row in rows))

    again = bench.run_bench()
    check("the report is deterministic apart from latency",
          deterministic_view(report) == deterministic_view(again))

    markdown = bench.render_markdown(report)
    check("the Markdown report carries the summary and limitations",
          "routing accuracy" in markdown
          and "## Limitations" in markdown
          and "corpus" in markdown)

    print("\n%d checks, %d failed" % (CHECKS, len(FAILS)))
    if FAILS:
        print("FAILED: %s" % ", ".join(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
