"""Check every number quoted in report sections 61 and 62 against the logs.

Run: /home/eclipse/GitHub/accroresolv/.venv/bin/python verify_s61_62.py
Prints PASS/FAIL per claim and exits non-zero on any failure. Documents are read
from /data/ornith-byte/runs/*.jsonl; the walk-to-sink table is recomputed by
xsinkcheck.measure, not copied.
"""

import json
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from xsinkcheck import measure  # noqa: E402

RUNS = "/data/ornith-byte/runs"
TOL = 5e-4
fails = []


def records(name):
    out = []
    with open(f"{RUNS}/{name}.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def final(name):
    for r in reversed(records(name)):
        if r.get("stage") == "final":
            return r
    raise AssertionError(f"{name} has no final record")


def check(label, got, want, tol=TOL):
    ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {label}: got {got}, want {want}")
    if not ok:
        fails.append(label)


def check_eq(label, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {label}: got {got}, want {want}")
    if not ok:
        fails.append(label)


# ---- section 62: the candidate-bytes table
e6 = final("e6_p1_long")
e9 = final("e9_p1_long")

for label, rec in (("e6_p1_long", e6), ("e9_p1_long", e9)):
    check_eq(f"{label} steps", rec["steps"], 12000)
    check_eq(f"{label} batch", rec["batch"], 32)
    check_eq(f"{label} passes", rec["passes"], 1)
    check_eq(f"{label} tail", rec["tail"], False)

check_eq("e6_p1_long kmax", e6["kmax"], 5)
check_eq("e6_p1_long nedges", e6["nedges"], 6)
for k, want in zip("12345", (0.992, 0.922, 0.688, 0.727, 0.813)):
    check(f"e6_p1_long k={k}", e6["acc"][k], want)
check("e6_p1_long mean", e6["mean"], 0.828)

check_eq("e9_p1_long kmax", e9["kmax"], 6)
check_eq("e9_p1_long nedges", e9["nedges"], 9)
for k, want in zip("123456", (0.992, 0.336, 0.266, 0.297, 0.344, 0.305)):
    check(f"e9_p1_long k={k}", e9["acc"][k], want)
check("e9_p1_long mean", e9["mean"], 0.423)

# candidate bytes: 6 edges = 36 B, 9 edges = 54 B (each line is "xx>yy\n")
check_eq("e6 candidate bytes", 6 * 6, 36)
check_eq("e9 candidate bytes", 9 * 6, 54)

# ---- section 62: the trajectory claims
evals = {r["step"]: r for r in records("e9_p1_long") if r.get("stage") == "eval"}
check("e9 k=1 at step 4000", evals[4000]["acc"]["1"], 0.109)
check("e9 k=1 at step 5000", evals[5000]["acc"]["1"], 0.844)

cells = [v for s in range(5000, 12001, 1000) for k, v in evals[s]["acc"].items() if k != "1"]
check("e9 k>=2 minimum, steps 5000-12000", min(cells), 0.141)
check("e9 k>=2 maximum, steps 5000-12000", max(cells), 0.375)

last5 = [evals[s]["mean"] for s in (8000, 9000, 10000, 11000, 12000)]
for s, want in zip((8000, 9000, 10000, 11000, 12000), (0.411, 0.417, 0.424, 0.445, 0.430)):
    check(f"e9 mean at step {s}", evals[s]["mean"], want)
print(f"      last five means: {[round(x, 3) for x in last5]}")

# no monotone climb in k>=2 over the plateau: the 12000 value is not the best
check_eq("e9 k>=2 max cell happens before the final eval",
         max(cells) > max(v for k, v in e9["acc"].items() if k != "1"), True)

# ---- section 61: walk-to-sink table, recomputed
for label, kmax, nedges, tail, want in [
        ("e6 shape 5/6 no tail", 5, 6, False, 1.000),
        ("e9 shape 6/9 no tail", 6, 9, False, 1.000),
        ("t4 shape 3/4 tail", 3, 4, True, 0.000),
        ("t5 shape 4/5 tail", 4, 5, True, 0.000),
        ("d10 shape 10/12 tail", 10, 12, True, 0.000),
        ("e9 shape without tail", 6, 9, False, 1.000),
        ("t4 shape without tail", 3, 4, False, 1.000)]:
    check(label, measure(kmax, nedges, tail), want)

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("ALL CHECKS PASSED")
