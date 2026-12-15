"""Checks for the slow clock capacity claim. Each can fail.

  C1 floor      small load must be perfect (d=256, 0.5d facts, 1 level)
  C2 ceiling    capacity is finite: 4x d facts on ONE level must degrade
  C3 levels     four levels must store clearly more than one at the same d
  C4 rebinding  frequent rewrites of the same key must be shown to destroy recall, not assumed
  C5 safety     false-answer rate must stay low, or the memory answers everything confidently
"""
import numpy as np
from slowpath_capacity import run

fails = 0
def check(name, ok, detail=""):
    global fails
    if not ok:
        fails += 1
    print("%-13s %-56s %s" % (name, detail, "ok" if ok else "FAIL"), flush=True)

rng = np.random.default_rng(7)
r1, f1 = run(256, 128, "random", "none", 1, rng)
check("C1 floor", r1 >= 0.95, "1 level, 0.5d facts -> recall %.2f" % r1)

r2, _ = run(256, 1024, "random", "none", 1, rng)
check("C2 ceiling", r2 < 0.90, "1 level, 4d facts -> recall %.2f (capacity is finite)" % r2)

r3a, _ = run(1024, 2048, "orthogonal", "none", 1, rng)
r3b, _ = run(1024, 4096, "orthogonal", "none", 4, rng)
check("C3 levels", r3b >= 0.95 and r3b > r3a,
      "4 levels hold 4d=4096 at %.2f vs 1 level at 2d=%.2f" % (r3b, r3a))

r4a, _ = run(1024, 1024, "random", "none", 4, rng)
r4b, _ = run(1024, 1024, "random", "frequent", 4, rng)
check("C4 rebinding", r4a >= 0.95 and r4b < 0.20,
      "no rebind %.2f -> frequent rebind %.2f" % (r4a, r4b))

worst = max(run(256, 64, "correlated", "none", 4, np.random.default_rng(s))[1] for s in range(3))
check("C5 safety", worst <= 0.30, "worst false-answer rate %.2f" % worst)

print("\n5 checks, %d failed" % fails, flush=True)
raise SystemExit(1 if fails else 0)
