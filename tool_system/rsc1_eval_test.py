#!/usr/bin/env python3
"""RSC-1 calibration and frozen semantic-contract suite checks."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("REBAR_TOTEM", "0")

from organ import calibration  # noqa: E402
import rsc1_suite  # noqa: E402

checks = 0
fails = 0


def check(name, cond, extra=""):
    global checks, fails
    checks += 1
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)))
    if not cond:
        fails += 1


# --- calibration math ------------------------------------------------------
perfect = [(1.0, True), (1.0, True), (1.0, True), (1.0, True)]
m = calibration.calibration_metrics(perfect, n_bins=4)
check("perfect calibration has zero ECE and error",
      m["ece"] == 0.0 and m["accuracy"] == 1.0 and m["n"] == 4, m)
over = [(0.95, False)] * 10
check("overconfident wrong rows expose ECE and NLL",
      calibration.calibration_metrics(over, n_bins=5)["ece"] > 0.5
      and calibration.calibration_metrics(over, n_bins=5)["nll"] > 1.0)
rc = calibration.risk_coverage(
    [(0.9, True), (0.8, False), (0.7, True), (0.6, True)], coverages=(0.5,))
check("risk at 50% coverage keeps the highest confidence first",
      rc[0]["n"] == 2 and rc[0]["errors"] == 1
      and rc[0]["error_rate"] == 0.5, rc)
check("empty calibration returns n=0 instead of raising",
      calibration.calibration_metrics([])["n"] == 0)
lo, hi = calibration.wilson_interval(0, 16)
check("Wilson upper bound is nonzero for zero observed errors", hi > 0.0,
      (lo, hi))


# --- RSC-1 contract tier and fail-closed preconditions ---------------------
contract_result = rsc1_suite.run_suite(mode="contract")
ct = contract_result["tiers"]["contract"]
check("frozen contract tier passes coverage and false-accept gates",
      contract_result["status"] == "PASS"
      and ct["accept_coverage"] >= 0.80
      and ct["false_accepts"] == 0
      and contract_result["exit_code"] == 0, ct)

missing_val = rsc1_suite.run_suite(val_path=os.path.join(
    tempfile.gettempdir(), "rsc1-does-not-exist.jsonl"))
check("missing validation data is INVALID (exit 2), not PASS",
      missing_val["status"] == "INVALID"
      and missing_val["exit_code"] == 2, missing_val)

with open(rsc1_suite.CASES_PATH, encoding="utf-8") as fh:
    tampered = fh.read().replace("RSC-1", "RSC-1-tampered", 1)
tampered_path = os.path.join(tempfile.mkdtemp(), "cases.json")
with open(tampered_path, "w", encoding="utf-8") as fh:
    fh.write(tampered)
bad_manifest = rsc1_suite.run_suite(cases_path=tampered_path)
check("tampered frozen cases manifest is INVALID, not PASS",
      bad_manifest["status"] == "INVALID"
      and bad_manifest["exit_code"] == 2, bad_manifest)


# --- coverage-coupled calibration tier with an injected router -------------
class FakeRouter:
    def __init__(self, result):
        self.result = result

    def available(self):
        return True

    def route_many(self, texts, batch_size=32):
        return [self.result for _ in texts]


rows = [{"text": "add milk", "tool": "shopping", "action": "create"}
        for _ in range(10)]
good = rsc1_suite.run_suite(
    rows=rows, router=FakeRouter(
        {"tool": "shopping", "action": "create", "confidence": 0.95}))
check("injected accurate router passes both tiers",
      good["status"] == "PASS"
      and good["tiers"]["calibration"]["route_coverage"] == 1.0, good)

abstain = rsc1_suite.run_suite(
    rows=rows, router=FakeRouter(None))
check("always-abstain router fails the coverage-coupled gate",
      abstain["status"] == "FAIL"
      and abstain["exit_code"] == 1
      and any("route coverage" in r
              for r in abstain["tiers"]["calibration"]["reasons"]),
      abstain)

print("\n%d checks, %d failed" % (checks, fails))
sys.exit(1 if fails else 0)
