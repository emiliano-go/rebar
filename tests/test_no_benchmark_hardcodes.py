"""Static and dynamic regression gates against hardcoded benchmark behavior."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_structured_qa_has_no_answer_lookup_table():
    src = _text("organ/consumer/structured_qa.py")
    assert "_CONCEPTS" not in src
    assert "answer_text" not in src
    assert "what city was jesus born" not in src
    assert "first commandment" not in src


def test_answer_style_is_generic_and_evidence_sensitive():
    from organ.consumer import answer_style as A
    assert "golden calf" not in _text("organ/consumer/answer_style.py")
    assert "Judas betrayed" not in _text("organ/consumer/answer_style.py")
    assert A.naturalize("Where was Jesus born?", "Bethlehem") == "The answer is Bethlehem."
    assert A.naturalize("Where was Jesus born?", "Nazareth") == "The answer is Nazareth."
    assert A.naturalize("Where was Jesus born?", "") == ""
    assert "The answer" not in A.naturalize("q", "A whole sentence.")


def test_open_qa_has_no_bible_query_table():
    src = _text("organ/consumer/open_qa.py")
    for phrase in ("top 10 most popular Bible verses", "Bible written over how many years",
                   "best English Bible translation"):
        assert phrase not in src
    assert "Bible Version ESV CSB KJV" not in _text("organ/consumer/open_answer.py")


def test_runtime_policy_is_versioned_with_provenance():
    cfg = json.loads(_text("configs/runtime_policy.json"))
    entries = cfg["entries"]
    for name in ("relevance_core", "relevance_gate", "answer_select",
                 "prose_reader", "latent_context", "multiview", "synthesis",
                 "neural_gate", "abstain_organ"):
        assert name in entries
        assert entries[name].get("provenance", {}).get("status"), name
        assert entries[name].get("provenance", {}).get("fit_split"), name
    assert entries["answer_select"]["mode_default"] == "shadow"
    assert entries["answer_select"]["provenance"]["status"] == "neutral_default"
    profile = cfg["profiles"]["benchmark"]["entries"]
    assert profile["answer_select"]["provenance"]["status"] == "benchmark_derived"


def test_benchmark_constants_are_not_embedded_in_modules():
    assert '"bias": -3.49' not in _text("core_py/relevance.py")
    assert 'GATE_THRESHOLDS = {"balanced": 0.79' not in _text(
        "organ/consumer/answer_select.py")
    assert "THRESHOLD = 0.60" not in _text("organ/abstain_organ.py")
    assert "DEFAULT_TAU = 0.7" not in _text("organ/consumer/prose_reader.py")
    assert 'DIRECT_OPS = ("choice_order",)' not in _text("organ/latent_context.py")
    assert 'DEFAULT_VIEWS = ("reader", "aggregate", "synthesis", "state")' not in _text(
        "organ/consumer/multiview.py")
    assert 'TRUST = {"diff_days": "override"' not in _text(
        "organ/consumer/synthesis.py")


def test_answer_gate_defaults_to_shadow(monkeypatch):
    monkeypatch.delenv("REBAR_QA_GATE", raising=False)
    from organ.consumer import answer_select as AS
    assert AS.gate_mode() == "shadow"
    assert AS.gate("q?", "x", support=0.0)[0] is True


def test_bfcl_adaptations_are_isolated_benchmark_only():
    harness = _text("tool_system/bfcl_harness_adaptations.py")
    assert "Benchmark-only" in harness
    assert "CALL_VERBS" in harness
    bfcl = _text("tool_system/bfcl_run.py")
    assert "CALL_VERBS = [" not in bfcl
    assert "from bfcl_harness_adaptations import" in bfcl
    for rel in ("organ", "core_py", "model"):
        for path in (ROOT / rel).rglob("*.py"):
            assert "bfcl_harness_adaptations" not in path.read_text(
                encoding="utf-8", errors="ignore"), path


def test_remaining_benchmark_coupling_is_config_or_harness_only():
    assert "BFCL" not in _text("organ/head_registry.py")
    assert "squad2" not in _text("model/qa.py")
    assert "squad2" not in _text("organ/web_ircot.py")
    assert "squad2" not in _text("organ/consumer/memory_concise.py")
    assert "control_args" not in _text("organ/consumer/step_controller.py")
    assert "control_args" in _text("tool_system/bfcl_step_adapter.py")
    assert "same_concept_min: float = 0.97" not in _text(
        "organ/internal/concept_index.py")
    assert "/data/" not in _text("model/detect.py")
    assert not (ROOT / "organ/consumer/bench_data.py").exists()
    assert (ROOT / "tool_system/bench_data.py").exists()


def test_hardcoded_external_data_paths_removed_from_entrypoints():
    for rel in (
        "tool_system/bfcl_run.py",
        "bench/build_answer_head_pairs.py",
        "training/decision/toolace.py",
        "tool_system/lme_utilization.py",
        "tool_system/longmemeval_run.py",
        "tool_system/mmlu_run.py",
        "tool_system/memoryagentbench_run.py",
        "bench/generate_section_paraphrase_data.py",
    ):
        assert "/data/" not in _text(rel), rel
    manifest = json.loads(_text("configs/data_paths.json"))
    for key in ("toolace", "glaive", "bfcl", "bfcl_web", "longmemeval"):
        assert manifest["datasets"][key]["env"]


def test_policy_loader_reads_config_and_env_override(monkeypatch):
    monkeypatch.delenv("REBAR_RUNTIME_POLICY", raising=False)
    monkeypatch.delenv("REBAR_POLICY_PROFILE", raising=False)
    from organ import policy_config
    assert policy_config.section("answer_select")["mode_default"] == "shadow"
    assert policy_config.provenance("relevance_core")["status"] == "neutral_default"
    monkeypatch.setenv("REBAR_POLICY_PROFILE", "benchmark")
    assert policy_config.provenance("relevance_core")["status"] == "benchmark_derived"
    assert policy_config.value("relevance_core", "tau") == 0.9
