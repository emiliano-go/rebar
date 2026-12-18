"""Parity gates for values that must be repeated instead of imported.

Most shared values are single-sourced by an import, but three kinds of copy
cannot be: organ/ may not import core_py/ (tool_system/layering_test), Rust
cannot import Python, and organ/decoder_rs.py deliberately stays stdlib-only.
A copy that cannot be removed must at least be unable to drift, so each gate
below fails when exactly one side changes.

Also here: the behaviour gates that prove a value is read from configuration
rather than baked in - changing the environment changes the answer without a
code edit.
"""
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "tool_system")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def test_weekday_bank_python_and_rust_agree():
    """The weekday names exist in Python (routing) and Rust (span binding)."""
    from core_py import shared

    WEEKDAY_NAMES = shared.WEEKDAY_NAMES

    src = _read(os.path.join("core-rs", "src", "bind", "span.rs"))
    m = re.search(r"const WEEKDAYS: \[&str; 7\] = \[(.*?)\];", src, re.S)
    assert m, "core-rs weekday bank not found; update this gate with the move"
    rust = tuple(re.findall(r'"([a-z]+)"', m.group(1)))
    assert rust == WEEKDAY_NAMES


def test_eot_copies_agree_with_the_model_vocabulary():
    """decoder_rs restates EOT to stay stdlib-only; it must equal the model's."""
    model_dir = os.path.join(ROOT, "model")
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    from constants import EOT

    from organ import decoder_rs, vocab

    assert vocab.EOT == EOT
    assert decoder_rs.EOT == EOT


def test_registry_discovery_agrees_between_layers():
    """organ may not import core_py, so both name the same file by hand."""
    from core_py import paths as core_paths

    from organ import paths as organ_paths

    assert organ_paths.registry_path() == core_paths.BUNDLED


def test_registry_path_follows_the_environment(tmp_path, monkeypatch):
    """REBAR_MCP_HOME moves the registry default; no code edit needed."""
    from organ import paths as organ_paths

    home = tmp_path / "mcp"
    home.mkdir()
    (home / "tools_registry.json").write_text('{"tools": []}', encoding="utf-8")
    monkeypatch.setenv("REBAR_MCP_HOME", str(home))
    assert organ_paths.mcp_home() == str(home)
    assert organ_paths.registry_path() == str(home / "tools_registry.json")


def test_base_week_follows_rebar_base_date(monkeypatch):
    """The calendar is derived from the configured date, not written out."""
    from core_py import shared

    monkeypatch.setenv("REBAR_BASE_DATE", "2026-12-16")  # a Wednesday
    base, week = shared._base_week()
    assert base == "2026-12-16"
    assert week["monday"] == "2026-12-14"
    assert week["wednesday"] == "2026-12-16"
    assert week["sunday"] == "2026-12-20"

    monkeypatch.setenv("REBAR_BASE_DATE", "2026-12-17")  # one day later
    assert shared._base_week()[1]["monday"] == "2026-12-14"


def test_checkpoint_paths_are_named_once_in_organ():
    """organ/paths.py owns every checkpoint literal; other organ modules import it."""
    offenders = []
    for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, "organ")):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if not fn.endswith(".py") or fn.endswith("_test.py"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT)
            if rel == os.path.join("organ", "paths.py"):
                continue
            for n, line in enumerate(_read(rel).splitlines(), 1):
                if re.search(r"[\"'][^\"']*\.pt[\"']", line):
                    offenders.append("%s:%d %s" % (rel, n, line.strip()[:80]))
    assert not offenders, (
        "checkpoint paths are restated outside organ/paths.py:\n"
        + "\n".join(offenders))


def test_tool_routing_vocabulary_comes_from_the_registry():
    """rebar keeps no copy of a tool's routing vocabulary.

    The generated artifact is the engine's fast copy, and it must be exactly
    what a fresh build reads from the served registry: keywords, strong
    keywords, nouns and required fields. The declarations module may hold the
    global verb banks only - a `TOOLS` list there would be the duplicate this
    move removed, so its absence is part of the gate.
    """
    import importlib.util

    from organ import paths as organ_paths

    registry_file = organ_paths.registry_path()
    if not os.path.exists(registry_file):
        pytest.skip("tool registry not available: %s" % registry_file)
    with open(registry_file, encoding="utf-8") as fh:
        raw = json.load(fh)
    tools = raw["tools"] if isinstance(raw, dict) else raw
    registry = {t["name"]: t for t in tools}

    decl_file = os.path.join(ROOT, "tool_system", "registry",
                             "vocab_declarations.py")
    spec = importlib.util.spec_from_file_location("vocab_declarations",
                                                  decl_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not hasattr(mod, "TOOLS"), (
        "per-tool vocabulary is back in rebar's vocab_declarations; it "
        "belongs to the tool's registry entry in rebar-mcp")

    with open(os.path.join(ROOT, "tool_system", "fixtures", "vocab.json"),
              encoding="utf-8") as fh:
        artifact = json.load(fh)
    assert sorted(artifact["tools"]) == sorted(registry), (
        "generated artifact tools differ from the served registry: "
        "run python3 tool_system/build_vocab.py")
    for name, served in registry.items():
        got = artifact["tools"][name]
        assert got["keywords"] == served.get("keywords", []), name
        assert got["strong"] == served.get("strong_keywords", []), name
        assert got["nouns"] == served.get("nouns", {}), name
    assert artifact["req_fields"] == {
        t["name"]: t["required"] for t in tools if t.get("required")}, (
            "required fields drifted from the registry")


def _literal_words(rel, name):
    """The string elements of a top-level `NAME = [...]` in a source file."""
    m = re.search(r"^%s\s*=\s*\[(.*?)\]" % re.escape(name), _read(rel),
                  re.S | re.M)
    assert m, "%s not found in %s; update this gate with the move" % (name, rel)
    return tuple(re.findall(r'"([a-z]+)"', m.group(1)))


def test_training_weekday_banks_match_routing():
    """The standalone generators keep their own copy; it must be the same week."""
    from core_py import shared

    rel = os.path.join("training", "composition_data.py")
    assert _literal_words(rel, "_DECOY_DAYS") == shared.WEEKDAY_NAMES, rel


def test_contract_number_words_match_the_rules_layer():
    """organ/contract.py is independent of core_py, so the table is a copy."""
    from core_py import shared

    from organ import contract

    assert contract._NUMBER_WORDS == shared.NUM_WORDS


def test_calc_month_names_agree_with_routing():
    """calc/ is a standalone package; its month table must not disagree."""
    import importlib.util

    from core_py import shared

    path = os.path.join(ROOT, "calc", "business.py")
    spec = importlib.util.spec_from_file_location("calc_business", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for abbr, month in shared.STATED_MONTHS.items():
        assert mod.MONTHS.get(abbr) == month, abbr


def test_decoder_rs_vocab_matches_the_rust_decoder():
    """decoder_rs restates the symbol count; both Rust crates must agree."""
    from organ import decoder_rs

    for rel in (os.path.join("decoder-rs", "src", "copy.rs"),
                os.path.join("decoder-rs", "src", "engram.rs")):
        m = re.search(r"pub const VOCAB: usize = (\d+);", _read(rel))
        assert m, "VOCAB not found in %s" % rel
        assert int(m.group(1)) == decoder_rs.VOCAB, rel


def test_router_window_is_the_decoder_default_window():
    """The router's byte budget is built from the decoder's carried window."""
    from organ import decoder_rs, semantic_route

    assert semantic_route.WINDOW_BYTES == decoder_rs.DEFAULT_WINDOW
