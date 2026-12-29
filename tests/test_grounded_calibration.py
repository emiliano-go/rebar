"""Calibration provenance, split separation, and artifact fail-closed tests."""
from __future__ import annotations

import json

import pytest

from organ.grounded import examples
from organ.grounded.choose import resolve_policy
from organ.grounded.policy import (
    DEFAULT_CONFLICT_MARGIN,
    FEATURES,
    load_policy,
    write_policy,
)


def test_default_artifact_is_versioned_with_provenance_and_ab():
    policy = load_policy()
    assert policy["features"] == FEATURES
    assert len(policy["weights"]) == len(FEATURES)
    assert policy["conflict_margin_source"] == "calibrated"
    manifest = policy["manifest"]
    assert manifest["schema"] == "rebar.grounded_chooser"
    assert manifest["version"] == 1
    assert 0.0 <= manifest["conflict_margin"] <= 0.6
    provenance = manifest["provenance"]
    splits = provenance["split"]
    assert set(splits) == {"train", "calibration", "holdout"}
    assert all(part["n"] > 0 and len(part["sha256"]) == 64
               for part in splits.values())
    assert len({part["sha256"] for part in splits.values()}) == 3
    assert provenance["threshold_split"] == "calibration"
    assert provenance["conflict_margin_split"] == "calibration"
    holdout = provenance["metrics"]["holdout"]
    assert {"right", "wrong_quote", "wrongly_declined", "declined"} <= set(holdout)
    legacy = provenance["legacy_ab"]["holdout"]
    holdout_worth = holdout["right"] + holdout["declined"] - 2 * holdout["wrong_quote"]
    assert holdout_worth >= provenance["legacy_ab"]["holdout_worth"] - 2
    assert holdout["wrong_quote"] <= legacy["wrong_quote"] + 1


def test_synthetic_split_topic_families_are_disjoint():
    dev, calib, test = set(examples.DEV), set(examples.CALIB), set(examples.TEST)
    assert dev.isdisjoint(calib)
    assert dev.isdisjoint(test)
    assert calib.isdisjoint(test)
    rows = [examples.make("dev", 20, 1), examples.make("calib", 20, 2),
            examples.make("test", 20, 3)]
    questions = [{q for q, _, _ in split} for split in rows]
    assert questions[0].isdisjoint(questions[1])
    assert questions[0].isdisjoint(questions[2])
    assert questions[1].isdisjoint(questions[2])


def test_injected_policy_must_match_feature_schema():
    with pytest.raises(ValueError):
        resolve_policy({"weights": [0.0, 1.0, 2.0, 3.0], "threshold": 0.5})
    policy = resolve_policy({"weights": [0.0] * len(FEATURES), "threshold": 0.5})
    assert len(policy["weights"]) == len(FEATURES)
    assert policy["conflict_margin_source"] == "default"
    assert policy["conflict_margin"] == DEFAULT_CONFLICT_MARGIN


def test_policy_loader_fails_closed_on_missing_or_tampered_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_policy(tmp_path / "missing")
    write_policy([0.0] * len(FEATURES), 0.5, {"split": {}}, out_dir=tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("conflict_margin")
    manifest_path.write_text(json.dumps(manifest))
    old = load_policy(tmp_path)
    assert old["conflict_margin"] == DEFAULT_CONFLICT_MARGIN
    assert old["conflict_margin_source"] == "default"
    weights = tmp_path / "chooser.npz"
    raw = weights.read_bytes()
    weights.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError):
        load_policy(tmp_path)
    with pytest.raises(ValueError):
        write_policy([0.0, 1.0], 0.5, {"split": {}}, out_dir=tmp_path)
    with pytest.raises(ValueError):
        write_policy([0.0] * len(FEATURES), 0.5, {"split": {}},
                     out_dir=tmp_path, conflict_margin=-0.1)
