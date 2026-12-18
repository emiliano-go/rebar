#!/usr/bin/env python3
"""Reasoning suite gate: the checked plan policy must beat the baseline.

The A/B is the argument. This file only asserts the outcome that was
measured, so a later change that quietly gives the gain back fails here:

  * the checked arm solves strictly more cases than the baseline arm;
  * it produces no false answers (a completed plan with the answer missing);
  * it loses no case the baseline solved, except the named trade-off
    (a search that honestly finds nothing is retried and then questioned);
  * it stays above a floor, so one lucky case cannot hide a regression.

Run: python3 tool_system/reasoning_bench_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")

import reasoning_bench as B  # noqa: E402

GATES = []


def gate(name, ok, detail=""):
    GATES.append(bool(ok))
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                      "" if ok else " - " + str(detail)[:300]))


def main():
    results = B.run()
    base = {r["id"]: r for r in results["baseline"]}
    check = {r["id"]: r for r in results["checked"]}
    sb = B.summarise(results["baseline"])
    sc = B.summarise(results["checked"])
    print(B.table(results))
    gate("checked solve rate beats baseline",
         sc["solve_rate"] > sb["solve_rate"],
         "%s vs %s" % (sc["solve_rate"], sb["solve_rate"]))
    gate("checked produces no false answers", sc["false_answers"] == 0,
         [r["id"] for r in results["checked"] if r["false_answer"]])
    regressions = {cid for cid in base
                   if base[cid]["solved"] and not check[cid]["solved"]}
    allowed = {c["id"] for c in B.CASES if c.get("tradeoff")}
    gate("no unexpected regression", regressions <= allowed,
         sorted(regressions - allowed))
    gate("checked solve floor", sc["solved"] >= 10,
         "%d solved" % sc["solved"])
    gate("every category has a case",
         {c["category"] for c in B.CASES}
         >= {"math", "logic", "planning", "coding", "business", "tool_use",
             "ambiguous"},
         sorted({c["category"] for c in B.CASES}))
    passed = sum(GATES)
    print("REASONING-BENCH-DONE %d pass, %d fail"
          % (passed, len(GATES) - passed))
    return 0 if all(GATES) else 1


if __name__ == "__main__":
    sys.exit(main())
