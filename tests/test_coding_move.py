"""End-to-end tests for tool_system.loop_moves.coding_move."""

from __future__ import annotations

import pathlib

from organ.graph.code_engram import CodeEngram
from organ.graph.code_head import CODE_ACTIONS
from organ.graph.turn_graph import TurnGraph
from tool_system.loop_moves.coding_move import (
    DEFAULT_SUPPORT_HEADS_PATH,
    CodingMoveContext,
    run_coding_turn,
)


SAMPLE_SOURCE = """def helper(x: int) -> int:
    return x + 1


def compute(x: int) -> int:
    return helper(x)


def caller(x: int) -> int:
    return compute(x) * 2
"""


def _build_engram_for_file(file_path: pathlib.Path) -> CodeEngram:
    engram = CodeEngram()
    engram.index_directory(file_path.parent)
    return engram


def test_coding_move_loads_trained_support_heads_and_injects_call_graph(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "math_ops.py"
    target.write_text(SAMPLE_SOURCE, encoding="utf-8")

    engram = _build_engram_for_file(target)
    ctx = CodingMoveContext(engram=engram)

    assert DEFAULT_SUPPORT_HEADS_PATH.exists()
    assert ctx.loaded_weights is True

    graph = TurnGraph()
    minimal_patch = "def compute(x: int) -> int:\n    return helper(x) + 10\n"
    verbose_patch = (
        "def compute(x: int) -> int:\n"
        "    # extra comment line 1\n"
        "    # extra comment line 2\n"
        "    val = helper(x)\n"
        "    return val + 10\n"
    )
    broken_patch = "def compute(x: int) -> int:\n    return helper(x) - 999\n"

    def test_fn(candidate: str) -> bool:
        return "+ 10" in candidate

    def run_tests_fn() -> dict[str, bool]:
        return {"test_compute": True, "test_caller": True}

    result = run_coding_turn(
        "Fix compute to add 10 to helper(x)",
        graph,
        ctx,
        file_path=target,
        symbol_name="compute",
        candidates=[broken_patch, verbose_patch, minimal_patch],
        test_fn=test_fn,
        baseline_passing=["test_compute", "test_caller"],
        run_tests_fn=run_tests_fn,
    )

    assert result["loaded_weights"] is True
    assert result["action"] in CODE_ACTIONS
    assert result["plan"]["subtype"] == "code_head_plan"

    # 2-hop call neighborhood for `compute` includes `helper` (calls) and `caller` (called_by)
    neighbors = result["engram"]["neighbors"]
    assert "helper" in neighbors["calls"]
    assert "caller" in neighbors["called_by"]
    assert len(result["engram"]["injected_node_ids"]) >= 2

    # Minimal-diff passing candidate (index 2) was chosen over verbose_patch (index 1)
    assert result["winner"] is not None
    assert result["winner"].index == 2
    assert result["winner"].code == minimal_patch

    # Surgical patch applied cleanly and regression gate passed
    assert result["patch_applied"] is True
    assert result["regression_passed"] is True
    assert result["rolled_back"] is False
    assert result["regressed_tests"] == []
    updated_text = target.read_text(encoding="utf-8")
    assert "return helper(x) + 10" in updated_text
    assert "def helper(x: int) -> int:" in updated_text
    assert "def caller(x: int) -> int:" in updated_text


def test_coding_move_regression_gate_auto_rolls_back(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "math_ops.py"
    target.write_text(SAMPLE_SOURCE, encoding="utf-8")

    engram = _build_engram_for_file(target)
    ctx = CodingMoveContext(engram=engram)
    graph = TurnGraph()

    candidate = "def compute(x: int) -> int:\n    return helper(x) + 42\n"

    def test_fn(code: str) -> bool:
        return "+ 42" in code

    def run_tests_fn() -> dict[str, bool]:
        # Simulate a regression in `test_caller`
        return {"test_compute": True, "test_caller": False}

    result = run_coding_turn(
        "Change compute return value",
        graph,
        ctx,
        file_path=target,
        symbol_name="compute",
        candidates=[candidate],
        test_fn=test_fn,
        baseline_passing=["test_compute", "test_caller"],
        run_tests_fn=run_tests_fn,
    )

    assert result["patch_applied"] is True
    assert result["regression_passed"] is False
    assert result["rolled_back"] is True
    assert result["regressed_tests"] == ["test_caller"]

    # File on disk must be rolled back to exact original contents
    assert target.read_text(encoding="utf-8") == SAMPLE_SOURCE

    # TurnGraph must record the regression_rolled_back miss node
    miss_nodes = [
        node
        for node in graph.nodes().values()
        if node.get("kind") == "miss"
        and node.get("data", {}).get("subtype") == "regression_rolled_back"
    ]
    assert len(miss_nodes) == 1
    assert miss_nodes[0]["data"]["rolled_back"] is True


def test_coding_move_spec_injection_when_symbol_unknown(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "math_ops.py"
    target.write_text(SAMPLE_SOURCE, encoding="utf-8")

    engram = _build_engram_for_file(target)
    ctx = CodingMoveContext(engram=engram)
    graph = TurnGraph()

    result = run_coding_turn(
        "Update compute helper logic",
        graph,
        ctx,
    )

    assert result["action"] in CODE_ACTIONS
    assert "injected_node_ids" in result["engram"]
    assert result["winner"] is None
    assert result["patch_applied"] is False
    assert result["rolled_back"] is False
