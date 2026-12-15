"""Shared benchmark arithmetic: intervals, conditional rungs, provenance."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_metrics as M  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


gate("empty ratio is None", M.ratio(0, 0) is None)
gate("ratio is exact", abs(M.ratio(3, 4) - 0.75) < 1e-12)
gate("empty interval is None", M.wilson(0, 0) == (None, None))
lo, hi = M.wilson(5, 10)
gate("Wilson interval is ordered and contains the rate",
     0.0 <= lo < 0.5 < hi <= 1.0, (lo, hi))
lo, hi = M.wilson(10, 10)
gate("Wilson bounds clamp to [0, 1]", 0.0 <= lo < 1.0 and hi == 1.0, (lo, hi))

L = M.ladder(50, 25, 10, 100, 90, 100)
gate("ladder conditionals use their reaching rung",
     abs(L["conditional"]["action_given_route"] - 0.5) < 1e-12
     and abs(L["conditional"]["args_given_action"] - 0.4) < 1e-12
     and abs(L["conditional"]["args_given_route"] - 0.2) < 1e-12,
     L["conditional"])
gate("ladder carries Wilson intervals", len(L["route"]["wilson"]) == 2)
gate("ladder includes irrelevance when supplied",
     L["irrelevance"]["hits"] == 90)

counts = M.make_provenance()
M.add_provenance(counts, {"provenance": {
    "route": "doorman", "action": "declared",
    "fields": "extractor", "gate": "none"}})
M.add_provenance(counts, {"provenance": {
    "route": "doorman", "action": "rules",
    "fields": "extractor", "gate": "confirm"}})
M.add_provenance(counts, {"status": "done"})
summary = M.provenance_summary(counts)
gate("provenance counts route/action/gate sources",
     summary["route"] == {"doorman": 2}
     and summary["action"] == {"declared": 1, "rules": 1}
     and summary["gate"] == {"none": 1, "confirm": 1}, summary)

print("BENCH-METRICS-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
