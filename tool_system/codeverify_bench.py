#!/usr/bin/env python3
"""codeverify bench: what the code-verification layer buys, measured.

For every synthetic task in codeverify_cases.py:

  baseline L5      what the current engine's verify_tests does with the
                   tree alone (no tests) and with the task's hidden tests
                   handed to it - it is exactly as good as its tests.
  generated        tests synthesized from the code alone: do they pass on
                   the correct implementation, do they catch the buggy
                   variant, what do they cover, how many mutants die.
  patch verdict    buggy -> correct accepted, correct -> buggy rejected,
                   under the hidden tests.
  latency          wall time per phase.

    python3 tool_system/codeverify_bench.py            # table + JSON
    python3 tool_system/codeverify_bench.py --gate     # nonzero if weak

No benchmark answer is copied here: the tasks and hidden tests are the
synthetic ones written for this repository.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

import codeverify as cv  # noqa: E402
import codeverify_cases as cases  # noqa: E402
import rebar_code  # noqa: E402


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100.0) *
                                           (len(ordered) - 1))))
    return ordered[index]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", action="store_true",
                    help="exit 1 when a headline metric is weak")
    ap.add_argument("--mutation", type=int, default=3,
                    help="mutants per task (default 3)")
    args = ap.parse_args()

    rows, latencies = [], {"generate": [], "run": [], "coverage": [],
                           "mutation": [], "patch": []}
    for task in cases.TASKS:
        files = {task["module"]: task["correct"]}
        buggy = {task["module"]: task["buggy"]}
        hidden = {"test_hidden.py": task["hidden"]}
        row = {"id": task["id"]}

        # baseline: the engine's L5 with no tests, then with the hidden tests
        base_none = rebar_code.verify_tests(files)
        base_hidden = rebar_code.verify_tests({**files, **hidden})
        base_hidden_buggy = rebar_code.verify_tests({**buggy, **hidden})
        row["baseline_no_tests"] = ("na" if base_none == "na"
                                    else base_none.get("ok"))
        row["baseline_hidden_ok"] = bool(
            isinstance(base_hidden, dict) and base_hidden.get("ok"))
        row["baseline_hidden_catches_bug"] = bool(
            isinstance(base_hidden_buggy, dict)
            and not base_hidden_buggy.get("ok"))

        # generated from the code alone
        t0 = time.perf_counter()
        gen = cv.generate_tests(files, seed=7)
        latencies["generate"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        run = cv.run_tests(files, gen["tests"])
        latencies["run"].append((time.perf_counter() - t0) * 1000)
        buggy_run = cv.run_tests(buggy, gen["tests"])
        t0 = time.perf_counter()
        coverage = cv.measure_coverage(files, gen["tests"])
        latencies["coverage"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        mutation = cv.mutation_testing(files, gen["tests"],
                                       limit=args.mutation)
        latencies["mutation"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        accept = cv.verify_patch(buggy, files, hidden_tests=hidden)
        reject = cv.verify_patch(files, buggy, hidden_tests=hidden)
        latencies["patch"].append((time.perf_counter() - t0) * 1000)
        regress = cv.regression_tests(buggy, files)

        row.update({
            "cases": gen["counts"]["cases"],
            "pinned": gen["counts"]["pinned"],
            "raises": gen["counts"]["raises"],
            "doctest": gen["counts"]["doctest"],
            "correct_pass": bool(run.get("ok")),
            "buggy_detected": not buggy_run.get("ok"),
            "coverage": coverage.get("percent"),
            "mutation": mutation.get("score"),
            "accept": accept.get("verdict"),
            "reject": reject.get("verdict"),
            "regression_kept": len(regress.get("kept") or []),
        })
        rows.append(row)

    n = len(rows)
    summary = {
        "tasks": n,
        "baseline_no_tests_verified": sum(
            1 for r in rows if r["baseline_no_tests"] != "na"),
        "baseline_hidden_correct": sum(
            1 for r in rows if r["baseline_hidden_ok"]),
        "baseline_hidden_catches_bug": sum(
            1 for r in rows if r["baseline_hidden_catches_bug"]),
        "generated_correct_pass": sum(
            1 for r in rows if r["correct_pass"]),
        "generated_buggy_detected": sum(
            1 for r in rows if r["buggy_detected"]),
        "mean_coverage": round(sum(r["coverage"] for r in rows
                                   if r["coverage"] is not None)
                               / max(1, len([r for r in rows
                                             if r["coverage"] is not None])),
                               1),
        "mean_mutation": round(sum(r["mutation"] for r in rows
                                   if r["mutation"] is not None)
                               / max(1, len([r for r in rows
                                             if r["mutation"] is not None])),
                               3),
        "patch_accept": sum(1 for r in rows if r["accept"] == "accept"),
        "patch_reject": sum(1 for r in rows if r["reject"] == "reject"),
        "regression_tests": sum(r["regression_kept"] for r in rows),
        "latency_ms": {k: {"p50": round(_percentile(v, 50), 1),
                           "p95": round(_percentile(v, 95), 1)}
                       for k, v in latencies.items()},
    }

    print("== codeverify bench ==")
    print("%-12s %5s %7s %6s %6s %6s %7s %7s" % (
        "task", "cases", "correct", "buggy", "cover", "mut", "accept",
        "reject"))
    for r in rows:
        print("%-12s %5d %7s %6s %6s %6s %7s %7s" % (
            r["id"], r["cases"], r["correct_pass"], r["buggy_detected"],
            r["coverage"], r["mutation"], r["accept"], r["reject"]))
    print("\nbaseline L5 (no tests) verified: %d/%d" % (
        summary["baseline_no_tests_verified"], n))
    print("baseline L5 (hidden tests given): correct %d/%d, catches bug "
          "%d/%d" % (summary["baseline_hidden_correct"],
                     n, summary["baseline_hidden_catches_bug"], n))
    print("generated from code alone: correct pass %d/%d, buggy detected "
          "%d/%d" % (summary["generated_correct_pass"], n,
                     summary["generated_buggy_detected"], n))
    print("mean coverage %.1f%%, mean mutation %.3f, patch accept %d/%d, "
          "reject %d/%d, regression tests %d" % (
              summary["mean_coverage"], summary["mean_mutation"],
              summary["patch_accept"], n, summary["patch_reject"], n,
              summary["regression_tests"]))
    print("latency ms: " + ", ".join(
        "%s p50 %s / p95 %s" % (k, v["p50"], v["p95"])
        for k, v in summary["latency_ms"].items()))
    print("\nJSON " + json.dumps({"summary": summary, "rows": rows},
                                sort_keys=True))

    if args.gate:
        weak = [
            ("correct pass", summary["generated_correct_pass"] == n),
            ("buggy detection", summary["generated_buggy_detected"] >= n - 1),
            ("patch accept", summary["patch_accept"] == n),
            ("patch reject", summary["patch_reject"] == n),
            ("coverage", summary["mean_coverage"] >= 60),
        ]
        bad = [name for name, ok in weak if not ok]
        if bad:
            print("\nBENCH-WEAK: " + ", ".join(bad))
            return 1
    print("\nBENCH-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
