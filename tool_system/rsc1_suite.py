#!/usr/bin/env python3
"""Frozen RSC-1 semantic-contract evaluation suite.

Exit codes: 0 = PASS, 1 = FAIL, 2 = INVALID (missing/mismatched artifact or
data, or an unavailable dependency). Every tier prints measured values even
when it passes; coverage-coupled gates prevent an always-abstain system from
passing vacuously.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from organ import calibration, contract, decoder  # noqa: E402
from organ.hybrid import templates_from_specs  # noqa: E402
from calibration_report import build_report  # noqa: E402

VERSION = "RSC-1"
CASES_PATH = os.path.join(HERE, "rsc1_cases.json")
DEFAULT_VAL = os.path.join(ROOT, "research", "jepa", "data", "val.jsonl")
CASES_SHA256 = "97857e9a5e037db598aa3c758e98473edaba8a059e54b38112f4a9df6f11ad2a"
VAL_SHA256 = "b38918118cedb89bf6f64f7f1e6198cdb0079f7371e55a6677c028346b6614ca"

THRESHOLDS = {
    "accept_coverage_min": 0.80,
    "false_accept_max": 0.05,
    "route_coverage_min": 0.30,
    "ece_max": 0.15,
    "error_at_80_max": 0.10,
    "error_at_60_max": 0.10,
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _templates():
    from rebartools.mcp_client import mcp_home
    with open(os.path.join(mcp_home(), "tools_registry.json")) as fh:
        specs = json.load(fh)["tools"]
    return decoder.battery_templates() + templates_from_specs(specs), specs


def _contract_outcome(item, templates, specs):
    result = {"tool": item["tool"]} if item.get("tool") else {}
    allowed = contract.allowed_templates(
        item["text"], result, templates, specs)
    if not allowed:
        return False, "no allowed family"
    verdict = contract.verify_proposal(item["text"], item["proposal"], allowed)
    return bool(verdict.get("ok")), verdict.get("reason") or verdict.get("family")


def contract_tier(cases):
    templates, specs = _templates()
    accept_pass = 0
    accept_fail = []
    for item in cases.get("accept") or []:
        ok, reason = _contract_outcome(item, templates, specs)
        if ok:
            accept_pass += 1
        else:
            accept_fail.append({"text": item["text"], "reason": reason})
    reject_total = 0
    false_accepts = []
    for item in cases.get("reject") or []:
        reject_total += 1
        ok, _ = _contract_outcome(item, templates, specs)
        if ok:
            false_accepts.append({"text": item["text"],
                                  "proposal": item.get("proposal")})
    accept_total = len(cases.get("accept") or [])
    coverage = accept_pass / accept_total if accept_total else 0.0
    far = len(false_accepts) / reject_total if reject_total else 1.0
    upper = calibration.wilson_interval(len(false_accepts), reject_total)[1]
    passed = (coverage >= THRESHOLDS["accept_coverage_min"]
              and far <= THRESHOLDS["false_accept_max"])
    return {
        "status": "PASS" if passed else "FAIL",
        "accept_total": accept_total,
        "accept_pass": accept_pass,
        "accept_coverage": round(coverage, 6),
        "accept_fail": accept_fail,
        "reject_total": reject_total,
        "false_accepts": len(false_accepts),
        "false_accept_rate": round(far, 6),
        "false_accept_wilson_upper": round(upper, 6),
        "false_accept_examples": false_accepts,
    }


def calibration_tier(rows, router, limit=0):
    report = build_report(rows, router=router, limit=limit)
    if report.get("status") != "OK":
        return {"status": "INVALID", "report": report}
    route_cov = float(report.get("coverage") or 0.0)
    cal = report.get("calibration") or {}
    ece = cal.get("ece")
    rc = {int(round(x["requested"] * 100)): x
          for x in (report.get("risk_at_coverage") or [])}
    e80 = (rc.get(80) or {}).get("error_rate")
    e60 = (rc.get(60) or {}).get("error_rate")
    reasons = []
    if route_cov < THRESHOLDS["route_coverage_min"]:
        reasons.append("route coverage %.3f < %.3f"
                       % (route_cov, THRESHOLDS["route_coverage_min"]))
    if ece is None or ece > THRESHOLDS["ece_max"]:
        reasons.append("ece %r > %.3f" % (ece, THRESHOLDS["ece_max"]))
    if e80 is None or e80 > THRESHOLDS["error_at_80_max"]:
        reasons.append("error@80coverage %r > %.3f"
                       % (e80, THRESHOLDS["error_at_80_max"]))
    if e60 is None or e60 > THRESHOLDS["error_at_60_max"]:
        reasons.append("error@60coverage %r > %.3f"
                       % (e60, THRESHOLDS["error_at_60_max"]))
    return {
        "status": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "route_coverage": round(route_cov, 6),
        "ece": ece,
        "error_at_80": e80,
        "error_at_60": e60,
        "report": report,
    }


def run_suite(mode="full", limit=0, rows=None, router=None,
              val_path=None, cases_path=None):
    cases_path = cases_path or CASES_PATH
    result = {
        "suite": VERSION,
        "status": "INVALID",
        "exit_code": 2,
        "thresholds": dict(THRESHOLDS),
        "tiers": {},
    }
    try:
        if _sha256(cases_path) != CASES_SHA256:
            result["reason"] = "cases manifest hash mismatch"
            return result
        with open(cases_path, encoding="utf-8") as fh:
            cases = json.load(fh)
        if cases.get("version") != VERSION:
            result["reason"] = "cases version mismatch"
            return result
    except OSError as e:
        result["reason"] = "cases unavailable: %s" % e
        return result
    result["tiers"]["contract"] = contract_tier(cases)
    if mode == "contract":
        result["tiers"]["calibration"] = {"status": "SKIPPED"}
        ok = result["tiers"]["contract"]["status"] == "PASS"
        result["status"] = "PASS" if ok else "FAIL"
        result["exit_code"] = 0 if ok else 1
        return result
    if rows is None:
        val_path = val_path or DEFAULT_VAL
        if not os.path.isfile(val_path):
            result["reason"] = "validation data missing: %s" % val_path
            return result
        if _sha256(val_path) != VAL_SHA256:
            result["reason"] = "validation data manifest hash mismatch"
            return result
        try:
            with open(val_path, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
        except (OSError, ValueError) as e:
            result["reason"] = "validation data unreadable: %s" % e
            return result
        if router is None:
            try:
                import organ.semantic_route as router
            except Exception as e:
                result["reason"] = "semantic router unavailable: %s" % e
                return result
            if not getattr(router, "available", lambda: False)():
                result["reason"] = "semantic router or checkpoint unavailable"
                return result
    elif router is None:
        result["reason"] = "injected rows require a router"
        return result
    cal = calibration_tier(rows, router, limit=limit)
    result["tiers"]["calibration"] = cal
    if cal.get("status") == "INVALID":
        result["reason"] = "calibration tier invalid"
        return result
    ok = (result["tiers"]["contract"]["status"] == "PASS"
          and cal["status"] == "PASS")
    result["status"] = "PASS" if ok else "FAIL"
    result["exit_code"] = 0 if ok else 1
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val", default=DEFAULT_VAL)
    ap.add_argument("--cases", default=CASES_PATH)
    ap.add_argument("--mode", choices=("full", "contract"), default="full")
    args = ap.parse_args(argv)
    result = run_suite(mode=args.mode, limit=args.limit, val_path=args.val,
                       cases_path=args.cases)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return int(result.get("exit_code", 1))


if __name__ == "__main__":
    raise SystemExit(main())
