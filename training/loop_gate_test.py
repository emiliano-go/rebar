#!/usr/bin/env python
"""Regression suite for training/loop_gate.py.

    .venv/bin/python training/loop_gate_test.py

Pins the 0/1/2 contract: one clause failing is exit 1, a missing or unusable
number is exit 2, and only all clauses holding is exit 0. Each veto is checked
on its own fixture so a gate that always returns the same answer fails here.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_gate as G  # noqa: E402

FAILS = []
CHECKS = 0


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, detail))


BASE = {"target_rate": 0.5, "canary_pass_rate": 0.9}


def metrics(**overrides):
    base = {
        "target": {"n": 50, "before": 0.5, "after": 0.7},
        "suites": {"ran": 30, "new_red": 0, "red": [],
                   "canary_pass_rate": 1.0},
        "leakage": 0,
        "cost_ms_p50": 1.0,
        "runs": ["digest-a", "digest-a"],
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key].update(value)
        else:
            base[key] = value
    return base


def main():
    root = tempfile.mkdtemp(prefix="loop-gate-")
    try:
        record = G.evaluate(metrics(), BASE)
        check("every clause holding is exit 0", record["exit"] == 0,
              record["reasons"])
        check("a pass has no reasons", record["reasons"] == [])
        check("checks are recorded for each clause",
              set(record["checks"]) == {"target", "regression", "leakage",
                                        "cost", "determinism"},
              sorted(record["checks"]))
        check("the record carries input digests",
              len(record["metrics_digest"]) == 64
              and len(record["baseline_digest"]) == 64
              and len(record["config_digest"]) == 64)

        weak = G.evaluate(metrics(target={"after": 0.55}), BASE)
        check("a weak target improvement is a veto", weak["exit"] == 1, weak)
        check("the target veto names the bound",
              any("wilson" in reason for reason in weak["reasons"]),
              weak["reasons"])
        regressed = G.evaluate(metrics(target={"before": 0.8, "after": 0.7}),
                               BASE)
        check("a target regression is a veto", regressed["exit"] == 1,
              regressed["reasons"])

        for name, bad in (
            ("new red suite", metrics(suites={"new_red": 1, "red": ["x_test"]})),
            ("canary below pin", metrics(suites={"canary_pass_rate": 0.5})),
            ("leakage", metrics(leakage=2)),
            ("cost", metrics(cost_ms_p50=9.0)),
            ("nondeterminism", metrics(runs=["a", "b"])),
        ):
            record = G.evaluate(bad, BASE)
            check("%s is a veto" % name, record["exit"] == 1,
                  (record["exit"], record["reasons"]))

        config = {"cost": {"max_p50_ms": 20.0}}
        check("config can loosen the cost budget",
              G.evaluate(metrics(cost_ms_p50=9.0), BASE, config)["exit"] == 0)

        for name, bad in (
            ("missing leakage", {k: v for k, v in metrics().items()
                                 if k != "leakage"}),
            ("missing target", metrics(target=None)),
            ("too few target rows", metrics(target={"n": 5})),
            ("no determinism runs", metrics(runs=None)),
            ("non-numeric cost", metrics(cost_ms_p50="fast")),
        ):
            record = G.evaluate(bad, BASE)
            check("%s is unreadable" % name, record["exit"] == 2,
                  (record["exit"], record["reasons"]))

        record = G.evaluate(metrics(), {})
        check("a missing baseline is unreadable", record["exit"] == 2,
              record["reasons"])
        record = G.evaluate(None, BASE)
        check("no metrics at all is unreadable", record["exit"] == 2)

        # Wilson bound: known value, monotonic in successes
        check("wilson lower bound for 50/100 is about 0.404",
              abs(G.wilson_lower(50, 100) - 0.4038) < 0.002,
              G.wilson_lower(50, 100))
        check("wilson bound grows with successes",
              G.wilson_lower(30, 50) < G.wilson_lower(40, 50))
        check("wilson bound of an empty sample is zero",
              G.wilson_lower(0, 0) == 0.0)
        check("wilson bound never exceeds the point estimate",
              G.wilson_lower(50, 50) <= 1.0)

        # -- cli -------------------------------------------------------
        mpath = os.path.join(root, "metrics.json")
        bpath = os.path.join(root, "baseline.json")
        out = os.path.join(root, "gate.json")
        with open(mpath, "w") as handle:
            json.dump(metrics(), handle)
        with open(bpath, "w") as handle:
            json.dump(BASE, handle)
        code = G.main(["--metrics", mpath, "--baseline", bpath, "--out", out])
        check("cli exit mirrors the record", code == 0, code)
        check("cli wrote the record", os.path.exists(out))
        with open(out) as handle:
            check("cli record is valid", G.validate_gate(json.load(handle)))
        with open(mpath, "w") as handle:
            json.dump(metrics(leakage=3), handle)
        code = G.main(["--metrics", mpath, "--baseline", bpath])
        check("cli exits 1 on a veto", code == 1, code)
        code = G.main(["--metrics", os.path.join(root, "gone.json"),
                       "--baseline", bpath])
        check("cli exits 2 on a missing input", code == 2, code)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
