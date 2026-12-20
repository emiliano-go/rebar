#!/usr/bin/env python3
"""Gates for organ/depth_state.py (the depth-split memory representation)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import depth_state as ds  # noqa: E402

FAILS = []


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name,
                       "" if ok else detail))
    if not ok:
        FAILS.append(name)


class Src:
    def __init__(self, doc, date=""):
        self.doc, self.date = doc, date

    def to_obj(self):
        return {"doc": self.doc, "date": self.date}

    def label(self):
        return "%s@%s" % (self.doc, self.date)


class Rec:
    def __init__(self, rid, key, value, date="", text="", doc="s0.md"):
        self.rid, self.kind = rid, "fact"
        self.key, self.value, self.date = key, value, date
        self.text = text or "%s = %s" % (key, value)
        self.source = Src(doc, date)


RECS = [
    Rec("a", "employer", "Acme", "2022-01-01"),
    Rec("b", "employer", "Beta", "2023-05-04"),
    Rec("c", "city", "Lisbon", "2023-05-04"),
    Rec("d", "employer", "Gamma", "2024-02-02"),
]

# -- levels -----------------------------------------------------------------
exact = ds.DepthState.build(RECS, "exact")
typed = ds.DepthState.build(RECS, "typed", boundary=2)
summary = ds.DepthState.build(RECS, "summary", boundary=0)

gate("exact keeps every record", len(exact.exact) == 4 and exact.dropped == 0)
gate("exact retention is one", exact.stats()["exact_retention"] == 1.0)
gate("typed keeps the boundary", len(typed.exact) == 2 and typed.dropped == 2)
gate("typed retention is the boundary fraction",
     abs(typed.stats()["exact_retention"] - 0.5) < 1e-9)
gate("summary keeps none verbatim",
     len(summary.exact) == 0 and summary.stats()["exact_retention"] == 0.0)
gate("bytes fall with depth",
     exact.bytes() > typed.bytes() > summary.bytes(),
     (exact.bytes(), typed.bytes(), summary.bytes()))

# -- the aggregate tier ----------------------------------------------------
agg = summary.aggregates
gate("one entry per key", sorted(agg) == ["city", "employer"])
gate("count counts records", agg["employer"]["count"] == 3)
gate("latest is the newest dated value",
     agg["employer"]["latest"] == ["2024-02-02", "Gamma"])
gate("earliest is the oldest dated value",
     agg["employer"]["earliest"] == ["2022-01-01", "Acme"])
gate("values are de-duplicated and sorted",
     agg["employer"]["values"] == ["Acme", "Beta", "Gamma"])

# -- read policy -----------------------------------------------------------
gate("read returns the exact value first",
     typed.read("employer")[0] == "Gamma", typed.read("employer"))
gate("read falls back to the summary",
     "Acme" in typed.read("employer"), typed.read("employer"))
gate("an unknown key reads empty", typed.read("nope") == [])
gate("the summary lines name the key",
     any("~employer" in line for line in summary.lines()),
     summary.lines())

# -- determinism and purity ------------------------------------------------
shuffled = [RECS[2], RECS[0], RECS[3], RECS[1]]
gate("the state is order-independent",
     ds.DepthState.build(shuffled, "typed", 2).canonical()
     == typed.canonical())
gate("the revision is content-addressed",
     typed.revision() == ds.DepthState.build(RECS, "typed", 2).revision())
before = [r.value for r in RECS]
ds.DepthState.build(RECS, "summary", 0)
gate("the records are not mutated", [r.value for r in RECS] == before)

# -- the cap ---------------------------------------------------------------
many = [Rec("r%02d" % i, "tag", "v%02d" % i, "2024-01-%02d" % (i + 1))
        for i in range(ds.MAX_VALUES + 4)]
capped = ds.aggregate(many)["tag"]
gate("the summary caps distinct values", len(capped["values"]) == ds.MAX_VALUES)
gate("the cap is reported", capped["truncated"] is True)

# -- level parsing ---------------------------------------------------------
gate("an empty level is off", ds.DepthState.build(RECS, "").level == "exact")
gate("'1' selects the typed tier",
     ds.DepthState.build(RECS, "1", 2).level == "typed")
gate("'2' selects the exact tier",
     ds.DepthState.build(RECS, "2").level == "exact")
gate("an unknown level is off",
     ds.DepthState.build(RECS, "bogus").level == "exact")
gate("the object form carries the stats",
     ds.DepthState.build(RECS, "summary", 0).to_obj()["stats"]["level"]
     == "summary")

print("\ndepth_state_test: %s" % ("all gates ok" if not FAILS
                                 else "%d gate(s) failed: %s"
                                 % (len(FAILS), ", ".join(FAILS))))
sys.exit(1 if FAILS else 0)
