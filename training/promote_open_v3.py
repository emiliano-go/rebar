#!/usr/bin/env python3
"""Apply the frozen open final gate and promote Candidate A only if all criteria pass."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAND = Path("/data/agent-work/grounded_training/candidate_a")
FREEZE = ROOT / "organ" / "grounded" / "artifacts" / "candidate_a_freeze.json"
CAND_RESULT = Path("/data/agent-work/grounded_training/eval_final_candidate.json")
BASE_RESULT = Path("/data/agent-work/grounded_training/eval_final_baseline.json")
REPORT = Path("/data/agent-work/grounded_training/promotion_v3.json")
METRIC_SCHEMA_VERSION = 2


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unans_false(result: dict) -> int:
    return int(result.get("by_kind", {}).get("unanswerable", {}).get("wrong", 0))


def _float_metric(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _int_metric(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _gate_number(gate: dict, key: str, fallback: float) -> float:
    value = gate.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fallback
    return float(value)


def gate_checks(cand: dict, base: dict, freeze: dict) -> dict:
    """All promotion gates, failing closed on missing or unmeasured metrics."""
    gate = freeze.get("gate") or {}
    cand_overall = cand.get("overall") or {}
    base_overall = base.get("overall") or {}
    p95_cand = _float_metric(cand.get("latency_p95_seconds"))
    p95_base = _float_metric(base.get("latency_p95_seconds"))
    checks = {
        "metric_schema_version": (
            cand.get("metric_schema_version") == METRIC_SCHEMA_VERSION
            and base.get("metric_schema_version") == METRIC_SCHEMA_VERSION
            and gate.get("metric_schema_version") == METRIC_SCHEMA_VERSION
        ),
        "data_hash_unchanged": (
            cand.get("data_sha256") == base.get("data_sha256")
            == freeze.get("final_subset_sha256", freeze.get("data_sha256"))
        ),
        "right_delta": int(cand_overall.get("right", 0))
                       - int(base_overall.get("right", 0)),
        "wrong_delta": int(cand_overall.get("wrong", 0))
                       - int(base_overall.get("wrong", 0)),
        "unanswerable_false_delta": _unans_false(cand) - _unans_false(base),
        "citation_validity": _float_metric(cand.get("citation_validity")),
        "citation_coverage": _float_metric(cand.get("citation_coverage")),
        "silent_truncation": _int_metric(cand.get("silent_truncation")),
        "latency_ratio": ((p95_cand / max(1e-9, p95_base))
                          if p95_cand is not None and p95_base is not None
                          else None),
    }
    max_latency_ratio = _gate_number(gate, "max_latency_ratio", 1.5)
    checks["pass"] = bool(
        checks["metric_schema_version"]
        and checks["data_hash_unchanged"]
        and checks["right_delta"] >= _gate_number(gate, "min_right_delta", math.inf)
        and checks["wrong_delta"] <= _gate_number(gate, "max_wrong_delta", -math.inf)
        and checks["unanswerable_false_delta"]
        <= _gate_number(gate, "max_unanswerable_false_delta", -math.inf)
        and checks["citation_validity"] is not None
        and checks["citation_coverage"] is not None
        and checks["silent_truncation"] is not None
        and checks["citation_validity"]
        >= _gate_number(gate, "citation_validity", math.inf)
        and checks["citation_coverage"]
        >= _gate_number(gate, "citation_coverage", math.inf)
        and checks["silent_truncation"]
        <= _gate_number(gate, "silent_truncation", -math.inf)
        and checks["latency_ratio"] is not None
        and checks["latency_ratio"] <= max_latency_ratio
    )
    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, default=CAND)
    ap.add_argument("--freeze", type=Path, default=FREEZE)
    ap.add_argument("--candidate-result", type=Path, default=CAND_RESULT)
    ap.add_argument("--baseline-result", type=Path, default=BASE_RESULT)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()
    freeze = json.loads(args.freeze.read_text())
    cand = json.loads(args.candidate_result.read_text())
    base = json.loads(args.baseline_result.read_text())
    checks = gate_checks(cand, base, freeze)
    report_fields = (
        "overall", "by_kind", "citation_validity", "citation_coverage",
        "citation_answered", "answerable_rows", "silent_truncation",
        "metric_schema_version", "latency_p95_seconds",
    )
    report = {
        "candidate": freeze["candidate"],
        "checks": checks,
        "baseline": {k: base.get(k) for k in report_fields},
        "candidate_result": {k: cand.get(k) for k in report_fields},
        "promoted": False,
    }
    if checks["pass"] and args.promote:
        # install only trained head files; back up originals under artifacts
        backup = ROOT / "organ" / "grounded" / "artifacts" / "candidate_a_heads"
        backup.mkdir(parents=True, exist_ok=True)
        for name, src_rel, dst_rel in (
            ("reader", "models/rust/reader/head.safetensors", "models/rust/reader/head.safetensors"),
            ("ranker", "models/rust/ranker/head.safetensors", "models/rust/ranker/head.safetensors"),
            ("verifier", "models_rust_new/verifier/head.safetensors",
             "models_rust_new/verifier/head.safetensors"),
        ):
            src = args.candidate / src_rel
            dst = ROOT / dst_rel
            bak = backup / (name + "_head.safetensors")
            if not bak.exists():
                shutil.copyfile(dst, bak)
            shutil.copyfile(src, dst)
        # Install the selector that was frozen and evaluated with this candidate.
        selector = Path(freeze["selector_artifact"])
        shutil.copyfile(selector,
                        ROOT / "organ/grounded/artifacts/answerability/current.json")
        report["promoted"] = True
        report["installed_heads_sha256"] = {
            name: _sha(ROOT / dst_rel)
            for name, _src, dst_rel in (
                ("reader", "models/rust/reader/head.safetensors", "models/rust/reader/head.safetensors"),
                ("ranker", "models/rust/ranker/head.safetensors", "models/rust/ranker/head.safetensors"),
                ("verifier", "models_rust_new/verifier/head.safetensors",
                 "models_rust_new/verifier/head.safetensors"),
            )
        }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not checks["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
