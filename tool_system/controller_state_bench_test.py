#!/usr/bin/env python3
"""Gates for the explicit controller-state/verifier benchmark."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _path in (ROOT, HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import controller_state_bench as B  # noqa: E402

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-60s %s %s" % (name, "ok" if ok else "FAIL",
                          detail if not ok else ""))


def by_task(report, template):
    return {r["arm"]: r for r in report["results"]
            if r["template"] == template}


def main():
    tasks = B.make_tasks([0])
    gate("one seed produces all five task templates",
         sorted(t["template"] for t in tasks) == sorted(B.TEMPLATES))
    gate("task ids are unique and every task has a goal",
         len({t["id"] for t in tasks}) == len(tasks)
         and all(t["goal"] for t in tasks))
    gate("faulted templates are marked as faults",
         all(t["fault"] == (t["template"] != "clean_edit_delete")
             for t in tasks))
    gate("plan_commands diff is deterministic",
         B.plan_commands(tasks[0]["initial"], tasks[0]["goal"])
         == B.plan_commands(tasks[0]["initial"], tasks[0]["goal"]))

    report = B.run_benchmark([0])
    a = report["aggregate"]["guarded"]
    c = report["aggregate"]["stateless"]
    gate("guarded arm solves every smoke task",
         a["exact"] == a["tasks"] and a["fabricated"] == 0,
         a)
    gate("stateless arm is fooled by faulty proposals",
         c["exact"] < c["tasks"] and c["fabricated"] > 0, c)
    clean = by_task(report, "clean_edit_delete")
    gate("clean task passes in both arms with no fabrication",
         clean["guarded"]["exact"] and clean["stateless"]["exact"]
         and not clean["stateless"]["fabricated"], clean)
    stale = by_task(report, "stale_edit")
    gate("stale edit: guard repairs, control fabricates success",
         stale["guarded"]["exact"] and not stale["stateless"]["exact"]
         and stale["stateless"]["fabricated"], stale)
    wrong = by_task(report, "wrong_delete")
    gate("wrong delete: guard keeps the goal record, control loses it",
         wrong["guarded"]["exact"] and not wrong["stateless"]["exact"]
         and wrong["stateless"]["constraint_violations"] > 0, wrong)
    dup = by_task(report, "duplicate_create")
    gate("duplicate create: guard keeps the goal, control applies both",
         dup["guarded"]["exact"] and not dup["stateless"]["exact"]
         and dup["stateless"]["fabricated"], dup)
    missing = by_task(report, "nonexistent_edit")
    gate("nonexistent edit: guard avoids the tool error",
         missing["guarded"]["exact"] and missing["guarded"]["tool_errors"] == 0
         and missing["stateless"]["tool_errors"] > 0
         and not missing["stateless"]["fabricated"], missing)
    gate("recovery counts only guarded faults",
         a["faulty_recovered"] == 4 and c["faulty_recovered"] == 1,
         (a["faulty_recovered"], c["faulty_recovered"]))
    again = B.run_benchmark([0])
    gate("same seed gives an identical report",
         again["aggregate"] == report["aggregate"]
         and again["results"] == report["results"])
    gate("constraint valuation counts missing and extra records",
         B.diff_count([("a", "1")], [("a", "2"), ("b", "3")]) == 3)

    print("controller_state_bench_test: %s"
          % ("FAIL " + ", ".join(FAILS) if FAILS else "all gates ok"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
