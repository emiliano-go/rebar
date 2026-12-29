"""Versioned grounded-chooser policy artifact loader/writer.

Fitted weights are a model artifact, not source configuration: numeric weights
live in ``chooser.npz`` and metadata/provenance live beside it in
``manifest.json`` under ``organ/grounded/artifacts/v3/``.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = "rebar.grounded_chooser"
VERSION = 1
FEATURES = ("reader_margin", "ranker", "wanted", "bias", "verifier")
DEFAULT_CONFLICT_MARGIN = 0.15
DEFAULT_CONFLICT_MATCH = 0.05
WEIGHTS_FILE = "chooser.npz"
WEIGHTS_KEY = "weights"
ARTIFACT_DIR = (
    Path(__file__).resolve().parent / "artifacts" / "v3"
)
MANIFEST = ARTIFACT_DIR / "manifest.json"


def _manifest_path(path: str | Path | None = None) -> Path:
    if path is None:
        return MANIFEST
    candidate = Path(path)
    return candidate / "manifest.json" if candidate.is_dir() else candidate


def load_policy(path: str | Path | None = None) -> dict:
    """Load and validate a versioned chooser artifact; fail closed on errors."""
    manifest_path = _manifest_path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"grounded chooser manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"grounded chooser manifest is not an object: {manifest_path}")
    if manifest.get("schema") != SCHEMA or manifest.get("version") != VERSION:
        raise ValueError(
            f"unsupported grounded chooser schema/version in {manifest_path}")
    features = tuple(manifest.get("features") or ())
    if features != FEATURES:
        raise ValueError(
            f"grounded chooser feature schema mismatch: {features!r} != {FEATURES!r}")
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError(f"grounded chooser manifest lacks provenance: {manifest_path}")
    weights_file = manifest.get("weights_file")
    if not isinstance(weights_file, str) or Path(weights_file).name != weights_file:
        raise ValueError(f"invalid grounded chooser weights file: {weights_file!r}")
    weight_path = manifest_path.parent / weights_file
    if not weight_path.is_file():
        raise FileNotFoundError(f"grounded chooser weights not found: {weight_path}")
    expected_hash = manifest.get("file_sha256")
    actual_hash = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    if not expected_hash or actual_hash != expected_hash:
        raise ValueError(f"grounded chooser artifact hash mismatch: {weight_path}")
    key = manifest.get("weights_key", WEIGHTS_KEY)
    with np.load(weight_path, allow_pickle=False) as archive:
        if key not in archive:
            raise ValueError(f"grounded chooser artifact missing {key!r}: {weight_path}")
        weights = archive[key].astype(float).reshape(-1).tolist()
    if len(weights) != len(FEATURES) or not all(math.isfinite(x) for x in weights):
        raise ValueError(f"grounded chooser weights invalid: {weights!r}")
    threshold = manifest.get("threshold")
    if not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise ValueError(f"grounded chooser threshold invalid: {threshold!r}")
    conflict_margin = manifest.get("conflict_margin", DEFAULT_CONFLICT_MARGIN)
    if not isinstance(conflict_margin, (int, float)) or not math.isfinite(
            float(conflict_margin)) or float(conflict_margin) < 0:
        raise ValueError(f"grounded chooser conflict_margin invalid: {conflict_margin!r}")
    conflict_match = manifest.get("conflict_match", DEFAULT_CONFLICT_MATCH)
    if not isinstance(conflict_match, (int, float)) or not math.isfinite(
            float(conflict_match)) or not 0.0 <= float(conflict_match) <= 1.0:
        raise ValueError(f"grounded chooser conflict_match invalid: {conflict_match!r}")
    return {
        "weights": weights,
        "threshold": float(threshold),
        "conflict_margin": float(conflict_margin),
        "conflict_margin_source": (
            "calibrated" if "conflict_margin" in manifest else "default"),
        "conflict_match": float(conflict_match),
        "conflict_match_source": (
            "calibrated" if "conflict_match" in manifest else "default"),
        "features": features,
        "manifest": manifest,
        "path": str(manifest_path),
    }


def write_policy(weights, threshold: float, provenance: dict,
                 out_dir: str | Path | None = None,
                 conflict_margin: float = DEFAULT_CONFLICT_MARGIN,
                 conflict_match: float = DEFAULT_CONFLICT_MATCH) -> Path:
    """Write a validated policy artifact and return its manifest path."""
    vector = np.asarray(weights, dtype=np.float64).reshape(-1)
    if vector.size != len(FEATURES) or not np.isfinite(vector).all():
        raise ValueError(f"grounded chooser weights invalid: {weights!r}")
    if not math.isfinite(float(threshold)):
        raise ValueError(f"grounded chooser threshold invalid: {threshold!r}")
    if not math.isfinite(float(conflict_margin)) or float(conflict_margin) < 0:
        raise ValueError(f"grounded chooser conflict_margin invalid: {conflict_margin!r}")
    if not math.isfinite(float(conflict_match)) or not 0.0 <= float(conflict_match) <= 1.0:
        raise ValueError(f"grounded chooser conflict_match invalid: {conflict_match!r}")
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("grounded chooser artifact requires provenance")
    out = Path(out_dir) if out_dir is not None else ARTIFACT_DIR
    out.mkdir(parents=True, exist_ok=True)
    weight_path = out / WEIGHTS_FILE
    np.savez(weight_path, **{WEIGHTS_KEY: vector})
    manifest = {
        "schema": SCHEMA,
        "version": VERSION,
        "features": list(FEATURES),
        "weights_file": WEIGHTS_FILE,
        "weights_key": WEIGHTS_KEY,
        "file_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
        "threshold": float(threshold),
        "conflict_margin": float(conflict_margin),
        "conflict_match": float(conflict_match),
        "provenance": provenance,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path
