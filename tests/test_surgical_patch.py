"""Tests for organ/graph/surgical_patch.py."""

from __future__ import annotations

import pathlib

from organ.graph.surgical_patch import PatchReceipt, apply_surgical_function_patch
from organ.graph.turn_graph import TurnGraph


def test_python_surgical_patch_and_rollback(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "sample.py"
    original = (
        "def keep_before(x: int) -> int:\n"
        "    return x + 1\n"
        "\n"
        "\n"
        "def compute(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "\n"
        "def keep_after(y: int) -> int:\n"
        "    return y * 2\n"
    )
    target.write_text(original, encoding="utf-8")

    graph = TurnGraph()
    req_id = graph.request("patch compute")

    new_body = "def compute(a: int, b: int) -> int:\n    return a * b"
    ok, receipt, msg = apply_surgical_function_patch(
        target,
        "compute",
        new_body,
        graph,
        for_=req_id,
    )

    assert ok is True
    assert msg == "surgical_patch_applied"
    assert isinstance(receipt, PatchReceipt)
    assert receipt.symbol_name == "compute"
    assert receipt.lineno_start == 5
    assert receipt.lineno_end == 6
    assert receipt.original_text == original

    on_disk = target.read_text(encoding="utf-8")
    assert on_disk == receipt.patched_text
    assert "def keep_before(x: int) -> int:\n    return x + 1\n" in on_disk
    assert "def compute(a: int, b: int) -> int:\n    return a * b\n" in on_disk
    assert "def keep_after(y: int) -> int:\n    return y * 2\n" in on_disk

    applied_nodes = [
        n
        for n in graph.nodes().values()
        if n["kind"] == "evidence" and n["data"].get("subtype") == "surgical_patch_applied"
    ]
    assert len(applied_nodes) == 1
    assert applied_nodes[0]["id"] == receipt.node_id

    # Exact rollback restores original_text (undo_restores)
    receipt.rollback()
    assert target.read_text(encoding="utf-8") == original


def test_rust_surgical_patch_and_rollback(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "lib.rs"
    original = (
        "pub fn before() -> i32 {\n"
        "    1\n"
        "}\n"
        "\n"
        "pub fn compute(a: i32, b: i32) -> i32 {\n"
        "    if a > 0 {\n"
        "        // brace in comment }\n"
        "        let _s = \"}\";\n"
        "        return a + b;\n"
        "    }\n"
        "    0\n"
        "}\n"
        "\n"
        "pub fn after() -> i32 {\n"
        "    2\n"
        "}\n"
    )
    target.write_text(original, encoding="utf-8")

    graph = TurnGraph()
    req_id = graph.request("patch rust compute")

    new_body = (
        "pub fn compute(a: i32, b: i32) -> i32 {\n"
        "    a * b\n"
        "}"
    )
    ok, receipt, msg = apply_surgical_function_patch(
        target,
        "compute",
        new_body,
        graph,
        language="rust",
        for_=req_id,
    )

    assert ok is True
    assert msg == "surgical_patch_applied"
    assert receipt is not None
    assert receipt.lineno_start == 5
    assert receipt.lineno_end == 12

    on_disk = target.read_text(encoding="utf-8")
    assert "pub fn before() -> i32 {\n    1\n}\n" in on_disk
    assert "pub fn compute(a: i32, b: i32) -> i32 {\n    a * b\n}\n" in on_disk
    assert "pub fn after() -> i32 {\n    2\n}\n" in on_disk

    receipt.rollback()
    assert target.read_text(encoding="utf-8") == original


def test_python_syntax_error_rejected_without_touching_disk(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "broken_patch.py"
    original = "def greet(name: str) -> str:\n    return f'hello {name}'\n"
    target.write_text(original, encoding="utf-8")

    graph = TurnGraph()
    req_id = graph.request("bad patch")

    bad_body = "def greet(name: str) -> str:\n    return f'hello {name'\n"
    ok, receipt, msg = apply_surgical_function_patch(
        target,
        "greet",
        bad_body,
        graph,
        for_=req_id,
    )

    assert ok is False
    assert receipt is None
    assert msg.startswith("lint_failed:")
    assert target.read_text(encoding="utf-8") == original

    rejected_nodes = [
        n
        for n in graph.nodes().values()
        if n["kind"] == "miss" and n["data"].get("subtype") == "surgical_patch_rejected"
    ]
    assert len(rejected_nodes) == 1
    assert rejected_nodes[0]["data"]["symbol_name"] == "greet"


def test_missing_symbol_rejected(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "only_one.py"
    original = "def existing() -> int:\n    return 42\n"
    target.write_text(original, encoding="utf-8")

    graph = TurnGraph()
    ok, receipt, msg = apply_surgical_function_patch(
        target,
        "nonexistent",
        "def nonexistent() -> int:\n    return 0\n",
        graph,
    )

    assert ok is False
    assert receipt is None
    assert "symbol_not_found" in msg
    assert target.read_text(encoding="utf-8") == original
