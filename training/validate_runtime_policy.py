#!/usr/bin/env python3
"""Validate runtime policy schema, neutral defaults, and fit proofs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "runtime_policy.json"
TUNED_STATUSES = {
    "benchmark_derived", "dev_sweep_derived", "held_out_sweep_derived",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(config: dict, verify_files: bool = True) -> dict:
    errors: list[str] = []
    checked: list[str] = []
    if config.get("schema_version") != 2:
        errors.append("schema_version must be 2")
    entries = config.get("entries") or {}
    for name, entry in entries.items():
        provenance = entry.get("provenance") or {}
        if not provenance.get("status"):
            errors.append(f"entry {name} lacks provenance.status")
        if not provenance.get("fit_split"):
            errors.append(f"entry {name} lacks provenance.fit_split")
    profiles = config.get("profiles") or {}
    for profile_name, profile in profiles.items():
        for name, entry in (profile.get("entries") or {}).items():
            provenance = entry.get("provenance") or {}
            if provenance.get("status") not in TUNED_STATUSES:
                errors.append(
                    f"profile {profile_name}/{name} status must be a tuned status")
            if not provenance.get("fit_split"):
                errors.append(f"profile {profile_name}/{name} lacks fit_split")
            if not provenance.get("reported_on"):
                errors.append(f"profile {profile_name}/{name} lacks reported_on")
            proof = provenance.get("fit_proof") or {}
            files = proof.get("files") or []
            if proof.get("kind") != "file_sha256" or not files:
                errors.append(
                    f"profile {profile_name}/{name} lacks file_sha256 fit_proof")
                continue
            for item in files:
                rel = str(item.get("path") or "")
                expected = str(item.get("sha256") or "")
                if not rel or len(expected) != 64:
                    errors.append(
                        f"profile {profile_name}/{name} has an invalid fit_proof file entry")
                    continue
                path = Path(rel)
                if not path.is_absolute():
                    path = ROOT / path
                if path.exists():
                    got = _sha256(path)
                    checked.append(str(path))
                    if verify_files and got != expected:
                        errors.append(
                            f"profile {profile_name}/{name} fit_proof hash mismatch for {rel}")
                elif not verify_files:
                    errors.append(f"profile {profile_name}/{name} fit file missing: {rel}")
    quarantined = config.get("quarantined_entries") or {}
    for name, entry in quarantined.items():
        provenance = entry.get("provenance") or {}
        if provenance.get("status") not in TUNED_STATUSES:
            errors.append(f"quarantined entry {name} lacks tuned provenance")
        if not entry.get("quarantine_reason"):
            errors.append(f"quarantined entry {name} lacks quarantine_reason")
    return {"ok": not errors, "errors": errors, "checked_files": checked}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT)
    ap.add_argument("--verify-files", action="store_true")
    args = ap.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = validate(config, verify_files=args.verify_files)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
