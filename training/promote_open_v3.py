#!/usr/bin/env python3
"""Apply the frozen open final gate and promote Candidate A only if all criteria pass."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAND = Path("/data/agent-work/grounded_training/candidate_a")
FREEZE = ROOT / "organ" / "grounded" / "artifacts" / "candidate_a_freeze.json"
CAND_RESULT = Path("/data/agent-work/grounded_training/eval_final_candidate.json")
BASE_RESULT = Path("/data/agent-work/grounded_training/eval_final_baseline.json")
REPORT = Path("/data/agent-work/grounded_training/promotion_v3.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unans_false(result: dict) -> int:
    return int(result.get("by_kind", {}).get("unanswerable", {}).get("wrong", 0))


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
    gate = freeze["gate"]
    expected_data = freeze.get("final_subset_sha256", freeze.get("data_sha256"))
    checks = {
        "data_hash_unchanged": cand.get("data_sha256") == base.get("data_sha256") == expected_data,
        "right_delta": int(cand["overall"].get("right", 0)) - int(base["overall"].get("right", 0)),
        "wrong_delta": int(cand["overall"].get("wrong", 0)) - int(base["overall"].get("wrong", 0)),
        "unanswerable_false_delta": _unans_false(cand) - _unans_false(base),
        "citation_validity": float(cand.get("citation_validity", 0.0)),
        "silent_truncation": int(cand.get("silent_truncation", 0)),
        "latency_ratio": (float(cand.get("latency_p95_seconds", 0.0))
                          / max(1e-9, float(base.get("latency_p95_seconds", 0.0)))),
    }
    checks["pass"] = bool(
        checks["data_hash_unchanged"]
        and checks["right_delta"] >= int(gate["min_right_delta"])
        and checks["wrong_delta"] <= int(gate["max_wrong_delta"])
        and checks["unanswerable_false_delta"] <= int(gate["max_unanswerable_false_delta"])
        and checks["citation_validity"] >= float(gate["citation_validity"])
        and checks["silent_truncation"] == int(gate["silent_truncation"])
        and checks["latency_ratio"] <= 1.5
    )
    report = {
        "candidate": freeze["candidate"],
        "checks": checks,
        "baseline": {k: base.get(k) for k in ("overall", "by_kind", "citation_validity",
                                              "silent_truncation", "latency_p95_seconds")},
        "candidate_result": {k: cand.get(k) for k in ("overall", "by_kind", "citation_validity",
                                                      "silent_truncation", "latency_p95_seconds")},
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
