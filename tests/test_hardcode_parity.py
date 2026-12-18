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


def test_vocab_declarations_match_the_tool_registry():
    """vocab_declarations mirrors each tool's keywords/strong/nouns.

    The mirror feeds the generated routing artifact; the registry is what the
    tool layer actually serves. A keyword edited on one side only would route
    on vocabulary the tool does not declare.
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
    declared = {t["name"]: t for t in mod.TOOLS}

    assert sorted(declared) == sorted(registry), (
        "declared tools differ from the served registry: "
        "only-declared=%s only-registry=%s"
        % (sorted(set(declared) - set(registry)),
           sorted(set(registry) - set(declared))))
    for name, spec_entry in declared.items():
        served = registry[name]
        assert spec_entry["keywords"] == served.get("keywords", []), name
        assert spec_entry["strong"] == served.get("strong_keywords", []), name
        assert spec_entry["nouns"] == served.get("nouns", {}), name
