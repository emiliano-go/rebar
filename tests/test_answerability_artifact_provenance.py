import hashlib
import json
import re
from pathlib import Path

import pytest

from training.train_passage_answerability_v3 import artifact_version

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "organ" / "grounded" / "artifacts" / "answerability"
EXPECTED_VERSIONS = {
    "candidate_b_selector.json": "v2-open-v3",
    "ensemble_f.json": "v3-ensemble-f",
    "v1.json": "v1",
    "v2_open_v3.json": "v2-open-v3",
    "v3_open_v3.json": "v3-open-v3",
}
FROZEN_HASHES = {
    "v1.json": "0a867041a938f4f4106f45302bcd157eafc65cf09b457a1ce1f5861233672070",
    "v2_open_v3.json": "56ab0a87c405a8bb0f9173d39bf26829a22292eb20a13ca01f44f151c58e156b",
}


def test_answerability_artifacts_have_expected_versions_and_source_hashes():
    files = sorted(ARTIFACTS.glob("*.json"))
    assert {path.name for path in files} == set(EXPECTED_VERSIONS)
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["version"] == EXPECTED_VERSIONS[path.name], path.name
        assert re.fullmatch(r"[0-9a-f]{64}", data["source_sha256"]), path.name


def test_v1_and_v2_open_v3_artifacts_are_unchanged():
    for name, expected in FROZEN_HASHES.items():
        path = ARTIFACTS / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name


def test_writer_requires_version_matching_filename(tmp_path):
    out = tmp_path / "v3_open_v3.json"
    with pytest.raises(SystemExit):
        artifact_version(out, None)
    with pytest.raises(SystemExit):
        artifact_version(out, "v2-open-v3")
    assert artifact_version(out, "v3-open-v3") == "v3-open-v3"
