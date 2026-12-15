"""Run every check that backs a claim made about the reviewed work, and report one table.

This exists so that "the review has been implemented" is a checkable statement rather than a summary.
Each entry maps a review item to the script that can fail.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python"
sys.path.insert(0, HERE)

CHECKS = [
    ("P1/P8 controller: provenance, abstention, determinism, ambiguity, exactness, adjacency, footprint",
     "verify_system.py", HERE),
    ("P0 tile index: shapes, recall, fetch, separation, footprint, latency, determinism",
     "verify_tile.py", HERE),
    ("P3a slow-clock capacity: floor, ceiling, levels, rebinding, false answers",
     "verify_slowpath.py", HERE),
    ("P3b recall training: harness valid, learning, measured contrast",
     "verify_recall.py", HERE),
    ("Lexical index: bm25 column semantics, expansion, tfidf parity",
     "verify_lexical.py", HERE),
]

rows = []
for label, script, cwd in CHECKS:
    path = os.path.join(cwd, script)
    if not os.path.exists(path):
        rows.append((label, "MISSING", ""))
        continue
    r = subprocess.run([PY, "-u", script], cwd=cwd, capture_output=True, text=True, timeout=3600,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    tail = [l_ for l_ in r.stdout.strip().splitlines() if "checks" in l_.lower()]
    rows.append((label, "PASS" if r.returncode == 0 else "FAIL", tail[-1] if tail else ""))

print("%-4s %-74s %s" % ("", "review item", "result"))
print("-" * 108)
fails = 0
for label, status, detail in rows:
    if status != "PASS":
        fails += 1
    print("%-4s %-74s %s" % (status[:4], label[:74], detail[:28]))
print("-" * 108)
print("%d suites, %d failed" % (len(rows), fails), flush=True)
raise SystemExit(1 if fails else 0)
