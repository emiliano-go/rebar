#!/usr/bin/env python3
"""codeverify suite: generation, running, coverage, mutation, patching.

Every gate is a claim the verifier makes about itself, checked on the
synthetic tasks in codeverify_cases.py (written here, no benchmark answer
is copied). The suite also prints the measurements the feature is judged
by: correct-code pass rate, buggy-variant detection, mean coverage,
mutation adequacy, patch accept/reject and latency.

Run: python3 tool_system/codeverify_test.py
Exit 0 = all gates pass.
"""
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

import codeverify as cv  # noqa: E402
import codeverify_cases as cases  # noqa: E402
import rebar_code  # noqa: E402

FAILS = []


def gate(name, cond, detail=None):
    print("  %-58s %s%s" % (
        name, "PASS" if cond else "FAIL",
        "" if cond or detail is None else " | " + str(detail)[:200]))
    if not cond:
        FAILS.append(name)


started = time.perf_counter()
print("== codeverify: test generation and verification ==")

# ---------- G1: units are found with their signatures ----------
slug_code = cases.TASKS[0]["correct"]
units = cv.discover_units(slug_code)
slug_unit = next((u for u in units if u["name"] == "slugify"), None)
gate("G1 unit discovered with param, doctest and docstring",
     slug_unit is not None and len(slug_unit["params"]) == 1
     and slug_unit["doctests"] == 1 and "slug" in slug_unit["doc"].lower(),
     slug_unit)

# ---------- G2: generation is grounded and bounded ----------
gen = cv.generate_tests({cases.TASKS[0]["module"]: slug_code}, seed=7)
src = (gen.get("tests") or {}).get("test_codeverify_generated.py", "")
gate("G2 generated a pytest file with asserted cases",
     gen["module"] == "slugify" and gen["counts"]["cases"] >= 2
     and gen["counts"]["doctest"] == 1 and "def test_" in src, gen["counts"])
gate("G2b every generated test body asserts something",
     all(("assert " in chunk)
         for chunk in src.split("\n\ndef test_")[1:]
         if chunk.strip()), src[:200])
names_a = sorted(re.findall(r"^def (test_\w+)", src, re.M))
gen_again = cv.generate_tests({cases.TASKS[0]["module"]: slug_code}, seed=7)
src_again = (gen_again.get("tests") or {}).get(
    "test_codeverify_generated.py", "")
names_b = sorted(re.findall(r"^def (test_\w+)", src_again, re.M))
gate("G2c same seed -> same test set", names_a == names_b,
     (names_a, names_b))

# ---------- G3-G6: the task battery ----------
rows = {}
for task in cases.TASKS:
    files = {task["module"]: task["correct"]}
    buggy = {task["module"]: task["buggy"]}
    t0 = time.perf_counter()
    generated = cv.generate_tests(files, seed=7)
    gen_ms = int((time.perf_counter() - t0) * 1000)
    ok_run = cv.run_tests(files, generated["tests"])
    bad_run = cv.run_tests(buggy, generated["tests"])
    coverage = cv.measure_coverage(files, generated["tests"])
    rows[task["id"]] = {
        "gen": generated, "correct": ok_run,
        "buggy_detected": not bad_run.get("ok"),
        "coverage": coverage.get("percent"), "gen_ms": gen_ms,
    }

pass_n = sum(1 for r in rows.values() if r["correct"].get("ok"))
detect_n = sum(1 for r in rows.values() if r["buggy_detected"])
covs = [r["coverage"] for r in rows.values()
        if r["coverage"] is not None]
mean_cov = round(sum(covs) / len(covs), 1) if covs else None

gate("G3 generated tests pass on every correct implementation",
     pass_n == len(rows), "%d/%d" % (pass_n, len(rows)))
gate("G4 generated tests detect the buggy variants (>= 5 of 6)",
     detect_n >= 5, "%d/%d" % (detect_n, len(rows)))
gate("G5 mean line coverage >= 60%%", mean_cov is not None
     and mean_cov >= 60, mean_cov)

# the current engine's L5 gate on the same trees: no tests -> nothing ran
baseline_na = sum(
    1 for task in cases.TASKS
    if rebar_code.verify_tests({task["module"]: task["correct"]}) == "na")
gate("G6 current L5 verifies nothing on test-less trees (baseline)",
     baseline_na == len(cases.TASKS), "%d/%d na" % (baseline_na,
                                                   len(cases.TASKS)))

# ---------- G7: mutation adequacy ----------
mut_task = next(t for t in cases.TASKS if t["id"] == "median")
mut = cv.mutation_testing({mut_task["module"]: mut_task["correct"]},
                          rows["median"]["gen"]["tests"], limit=3)
gate("G7 mutation testing kills mutants and reports a score",
     mut.get("status") == "ok" and mut.get("score") is not None
     and mut.get("killed", 0) >= 1
     and isinstance(mut.get("surviving"), list), mut)

# ---------- G8-G10: patch verification and regression tests ----------
patch_rows = {}
for tid in ("median", "bank"):
    task = next(t for t in cases.TASKS if t["id"] == tid)
    files = {task["module"]: task["correct"]}
    buggy = {task["module"]: task["buggy"]}
    hidden = {"test_hidden.py": task["hidden"]}
    patch_rows[tid] = {
        "accept": cv.verify_patch(buggy, files, hidden_tests=hidden),
        "reject": cv.verify_patch(files, buggy, hidden_tests=hidden),
        "regress": cv.regression_tests(buggy, files),
    }
acc_n = sum(1 for r in patch_rows.values()
            if r["accept"].get("verdict") == "accept")
rej_n = sum(1 for r in patch_rows.values()
            if r["reject"].get("verdict") == "reject")
gate("G8 buggy -> correct patch is accepted under hidden tests",
     acc_n == len(patch_rows), "%d/%d" % (acc_n, len(patch_rows)))
gate("G9 correct -> buggy patch is rejected under hidden tests",
     rej_n == len(patch_rows), "%d/%d" % (rej_n, len(patch_rows)))
kept_n = sum(len(r["regress"].get("kept") or [])
             for r in patch_rows.values())
gate("G10 regression tests fail on old code and pass on new",
     kept_n >= 1, kept_n)

# ---------- G11: nondeterminism is never pinned ----------
flaky_gen = cv.generate_tests({"mod.py": cases.EXTRA["flaky"]}, seed=1)
flaky_run = cv.run_tests({"mod.py": cases.EXTRA["flaky"]},
                         flaky_gen["tests"])
gate("G11 random function: no value pinned, repro test instead",
     flaky_gen["counts"]["repro"] >= 1
     and flaky_gen["counts"]["pinned"] == 0
     and bool(flaky_gen["flaky"]) and flaky_run.get("ok"),
     flaky_gen["counts"])

# ---------- G12: external calls are mocked ----------
ext_gen = cv.generate_tests({"mod.py": cases.EXTRA["external"]}, seed=1)
ext_src = (ext_gen.get("tests") or {}).get("test_codeverify_generated.py", "")
ext_run = cv.run_tests({"mod.py": cases.EXTRA["external"]},
                       ext_gen["tests"])
gate("G12 time.sleep is patched, not slept in the generated test",
     "mock.patch('time.sleep'" in ext_src and ext_run.get("ok"),
     ext_src[:200])

# ---------- G13: an unbounded call is bounded ----------
t0 = time.perf_counter()
to_gen = cv.generate_tests({"mod.py": cases.EXTRA["timeout"]}, seed=1)
to_s = time.perf_counter() - t0
gate("G13 infinite loop: probe is bounded and the call is not pinned",
     to_s < 20 and any("timed out" in (s.get("reason") or "")
                      for s in to_gen["skipped"]),
     "%d skipped, %.1fs" % (len(to_gen["skipped"]), to_s))

# ---------- G14: a missing dependency degrades honestly ----------
dep_gen = cv.generate_tests({"mod.py": cases.EXTRA["missing_dep"]}, seed=1)
gate("G14 missing dependency: import stub, nothing pinned, reason kept",
     any("stable literal" in (s.get("reason") or "")
         for s in dep_gen["skipped"]), dep_gen["skipped"])

# ---------- G15: paths cannot escape the scratch root ----------
escaped = False
try:
    cv._norm_files({"../outside.py": "x = 1\n"})
except cv.VerifyError:
    escaped = True
gate("G15 path traversal is refused before writing", escaped)

# ---------- G16: failures are interpreted, not just counted ----------
bad = cv.run_tests({mut_task["module"]: mut_task["buggy"]},
                   rows["median"]["gen"]["tests"])
diag = cv.classify(bad)
gate("G16 failure diagnosis names kind, test and hint",
     bool(diag) and diag[0].get("kind") in
     ("assertion", "exception", "no_raise")
     and diag[0].get("test") and diag[0].get("hint"), diag[:1])

# ---------- G17: explicit spec cases are emitted and checked ----------
spec = {"slugify": [{"args": ["Mixed Case"], "expect": "mixed-case"},
                    {"call": "slugify('a  b')", "expect": "a-b"}]}
spec_gen = cv.generate_tests({cases.TASKS[0]["module"]: slug_code},
                             spec=spec, seed=1)
spec_ok = cv.run_tests({cases.TASKS[0]["module"]: slug_code},
                       spec_gen["tests"])
spec_bad = cv.run_tests({cases.TASKS[0]["module"]:
                         cases.TASKS[0]["buggy"]}, spec_gen["tests"])
gate("G17 spec cases pass on correct code and fail on buggy code",
     spec_gen["counts"]["spec"] == 2 and spec_ok.get("ok")
     and not spec_bad.get("ok"), spec_gen["counts"])

# ---------- G18: the tool-layer integration returns a gate verdict ----------
gen_gate = rebar_code.verify_generated_tests(
    {cases.TASKS[1]["module"]: cases.TASKS[1]["correct"]})
gate("G18 rebar_code.verify_generated_tests returns a measured gate",
     isinstance(gen_gate, dict) and gen_gate.get("ok") is True
     and gen_gate.get("generated", {}).get("cases", 0) >= 1
     and gen_gate.get("coverage") is not None, gen_gate)

# ---------- G19: nothing to test is 'na', not a pass ----------
na_out = cv.verify_code({"notes.txt": "no python here\n"}, coverage=False)
gate("G19 no module -> verdict na with a reason",
     na_out.get("verdict") == "na" and bool(na_out.get("detail")), na_out)

# ---------- metrics ----------
elapsed = time.perf_counter() - started
print("\n== measurements ==")
print("  tasks                       %d" % len(rows))
print("  correct-code pass           %d/%d" % (pass_n, len(rows)))
print("  buggy-variant detection     %d/%d" % (detect_n, len(rows)))
print("  mean line coverage          %s%%" % mean_cov)
print("  mutation score (median)     %s (%d killed, %d survived)" % (
    mut.get("score"), mut.get("killed", 0), mut.get("survived", 0)))
print("  patch accept / reject       %d/%d, %d/%d" % (
    acc_n, len(patch_rows), rej_n, len(patch_rows)))
print("  regression tests kept       %d" % kept_n)
print("  generation latency (mean)   %d ms" % (
    sum(r["gen_ms"] for r in rows.values()) // max(1, len(rows))))
print("  suite wall time             %.1f s" % elapsed)

print("\nCODEVERIFY-%s" % ("DONE" if not FAILS else
                          "FAIL(%d)" % len(FAILS)))
sys.exit(0 if not FAILS else 1)
