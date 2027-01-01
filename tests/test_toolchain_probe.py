"""Tests for Workspace Toolchain Probe + ToolchainEngram."""

from __future__ import annotations

import pathlib

from organ.graph.toolchain_probe import (
    ToolchainEngram,
    ToolchainSpec,
    plan_missing_dependency,
    probe_workspace_toolchain,
)
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


def test_probe_python_uv_and_missing_dep(tmp_path: pathlib.Path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "bookstore"\n')
    g = TurnGraph()
    tc, nid = probe_workspace_toolchain(tmp_path, g, available_bins=("uv", "pip"))
    assert tc.language == "python"
    assert tc.pkg_mgr == "uv"
    assert tc.test_runner == "uv run pytest"
    assert tc.source == "workspace_probe"
    assert nid

    cmd, dep_nid = plan_missing_dependency("fastapi", tc, g, for_=nid)
    assert cmd == "uv add fastapi"
    assert dep_nid


def test_probe_rust_js_go_and_user_override(tmp_path: pathlib.Path):
    # Rust workspace
    rs_dir = tmp_path / "rs_proj"
    rs_dir.mkdir()
    (rs_dir / "Cargo.toml").write_text('[package]\nname = "demo"\n')
    g = TurnGraph()
    tc_rs, _ = probe_workspace_toolchain(rs_dir, g, available_bins=("cargo",))
    assert tc_rs.pkg_mgr == "cargo"
    cmd_rs, _ = plan_missing_dependency("serde", tc_rs, g)
    assert cmd_rs == "cargo add serde"

    # JS workspace with user override to pnpm
    js_dir = tmp_path / "js_proj"
    js_dir.mkdir()
    (js_dir / "package.json").write_text('{"name": "web"}\n')
    profile = UserProfileStore(tmp_path / "profile.jsonl")
    profile.remember_constraint("pkg_mgr", "Always use pnpm")
    tc_js, _ = probe_workspace_toolchain(js_dir, g, profile=profile, available_bins=("npm", "pnpm"))
    assert tc_js.pkg_mgr == "pnpm"
    assert tc_js.source == "user_override"
    cmd_js, _ = plan_missing_dependency("zod", tc_js, g)
    assert cmd_js == "pnpm add zod"


def test_toolchain_engram_persistence_and_custom_registration(tmp_path: pathlib.Path):
    eng = ToolchainEngram()
    eng.register(ToolchainSpec("bun", "javascript", "bun add {pkg}", "bun init", "bun test", ("node_modules",)))
    p = tmp_path / "toolchains.jsonl"
    assert eng.save(p) > 0
    reloaded = ToolchainEngram.load(p)
    assert reloaded.resolve_install_command("bun", "hono") == "bun add hono"
    assert reloaded.resolve_test_command("bun") == "bun test"
