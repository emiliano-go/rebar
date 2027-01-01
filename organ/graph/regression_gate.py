# Proven in proofs/RebarFileEdit.lean
# Proven in proofs/RebarWriter.lean
"""Deterministic post-patch regression gate with automatic exact rollback over TurnGraph."""
from __future__ import annotations

from collections.abc import Callable, Sequence

from organ.graph.surgical_patch import PatchReceipt
from organ.graph.turn_graph import TurnGraph


def run_regression_gate(
    receipt: PatchReceipt,
    baseline_passing: Sequence[str],
    run_tests_fn: Callable[[], dict[str, bool]],
    graph: TurnGraph,
    *,
    for_: str = "",
    move: str = "regression_gate",
) -> tuple[bool, str, list[str]]:
    """Run `run_tests_fn()` and verify no test in `baseline_passing` regressed to `False`.

    If any baseline test regresses, calls `receipt.rollback()` automatically and commits a
    `miss` (`subtype="regression_rolled_back"`) node. Otherwise commits an `evidence`
    (`status="done"`) node.
    """
    results = run_tests_fn()
    regressed = [
        test_name
        for test_name in baseline_passing
        if not bool(results.get(test_name, False))
    ]

    if regressed:
        receipt.rollback()
        node_id = graph.add(
            "miss",
            {
                "subtype": "regression_rolled_back",
                "file_path": str(receipt.file_path),
                "symbol_name": receipt.symbol_name,
                "patch_node_id": receipt.node_id,
                "regressed_tests": regressed,
                "rolled_back": True,
            },
            move=move,
            for_=for_,
            reason=(
                f"regression in {len(regressed)} baseline test(s); "
                f"rolled back {receipt.symbol_name}"
            ),
        )
        return False, node_id, regressed

    node_id = graph.add(
        "evidence",
        {
            "status": "done",
            "subtype": "regression_gate_passed",
            "file_path": str(receipt.file_path),
            "symbol_name": receipt.symbol_name,
            "patch_node_id": receipt.node_id,
            "baseline_count": len(baseline_passing),
            "passed_tests": list(baseline_passing),
        },
        move=move,
        for_=for_,
        reason=(
            f"all {len(baseline_passing)} baseline test(s) passed "
            f"after patching {receipt.symbol_name}"
        ),
    )
    return True, node_id, []
