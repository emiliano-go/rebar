import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core_py import policy_config
from training import validate_runtime_policy as VRP
from tool_system import bfcl_harness_adaptations as HA


def test_base_entries_are_neutral_and_benchmark_profile_is_explicit(monkeypatch):
    monkeypatch.delenv("REBAR_POLICY_PROFILE", raising=False)
    assert policy_config.section("synthesis")["default_modes"] == ["fallback"]
    assert policy_config.value("neural_gate", "mode_default") == "off"
    assert policy_config.section("relevance_core")["weights"] == {}
    assert policy_config.provenance("relevance_core")["status"] == "neutral_default"
    monkeypatch.setenv("REBAR_POLICY_PROFILE", "benchmark")
    assert policy_config.section("synthesis")["default_modes"] == ["fallback"]
    assert policy_config.value("relevance_core", "tau") == 0.9
    assert policy_config.provenance("relevance_core")["status"] == "benchmark_derived"


def test_unknown_profile_fails_closed(monkeypatch):
    monkeypatch.setenv("REBAR_POLICY_PROFILE", "does-not-exist")
    with pytest.raises(ValueError):
        policy_config.section("relevance_core")


def test_benchmark_profile_entries_have_verified_fit_proofs():
    config = json.loads((ROOT / "configs/runtime_policy.json").read_text())
    result = VRP.validate(config, verify_files=True)
    assert result["ok"], result["errors"]
    active = config["profiles"]["benchmark"]["entries"]
    for name in ("relevance_core", "relevance_gate", "answer_select", "concept_index"):
        assert active[name]["provenance"]["fit_proof"]["files"]
    quarantined = config["quarantined_entries"]
    for name in ("synthesis", "neural_gate", "prose_reader", "latent_context",
                 "multiview", "abstain_organ"):
        assert name not in active
        assert quarantined[name]["quarantine_reason"]


def test_missing_fit_proof_is_rejected():
    config = json.loads((ROOT / "configs/runtime_policy.json").read_text())
    del config["profiles"]["benchmark"]["entries"]["relevance_core"]["provenance"]["fit_proof"]
    result = VRP.validate(config, verify_files=False)
    assert not result["ok"]
    assert any("fit_proof" in error for error in result["errors"])


def test_bfcl_harness_adaptation_is_opt_in(monkeypatch):
    monkeypatch.delenv(HA.HARNESS_PROFILE_ENV, raising=False)
    assert HA.harness_enabled() is False
    assert HA.HARNESS_ADAPTATIONS["default_enabled"] is False
    monkeypatch.setenv(HA.HARNESS_PROFILE_ENV, HA.HARNESS_PROFILE)
    assert HA.harness_enabled() is True


def test_policy_profile_reaches_child_processes():
    script = (
        "from core_py import policy_config as P;"
        "print(P.value('relevance_core','tau'));"
        "print(P.provenance('relevance_core')['status'])"
    )
    env = {"PATH": "/usr/bin:/bin", "REBAR_POLICY_PROFILE": "benchmark"}
    out = subprocess.check_output(
        [sys.executable, "-c", script], cwd=ROOT, env=env, text=True)
    assert out.splitlines() == ["0.9", "benchmark_derived"]
