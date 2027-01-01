"""Tests for execute-then-re-loop multi-step solver."""
from __future__ import annotations

from organ.graph.exec_reloop import run_execute_reloop
from organ.graph.jepa_organs import SharedJEPAOrgans
from organ.graph.turn_graph import TurnGraph


def test_execute_reloop_recovers_from_error_and_solves() -> None:
    organs = SharedJEPAOrgans().to("cpu").eval()

    def propose(graph: TurnGraph, r: int, _mv: str) -> tuple[str, str]:
        if r == 1:
            # Intentional error on round 1 -> commits miss/error node into TurnGraph
            return "python", "print(1 / 0)"
        if r == 2:
            # Sees error in TurnGraph, fixes script -> commits value node "42"
            assert any(n["kind"] == "miss" for n in graph.nodes().values())
            return "python", "print(6 * 7)"
        # Round 3: reads verified value "42" from TurnGraph and answers
        vals = [n["data"].get("stdout", "").strip() for n in graph.nodes().values() if n["kind"] == "value"]
        assert "42" in vals
        return "answer", f"The verified result is {vals[-1]}."

    res = run_execute_reloop("compute 6 * 7", propose, organs=organs, max_rounds=4)
    assert res.status == "done"
    assert "42" in res.answer
    assert len(res.steps) == 3
    assert res.steps[0].ok is False
    assert res.steps[1].ok is True
    assert res.steps[2].kind == "answer"
