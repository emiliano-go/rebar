"""Tests for deterministic logic_organ and support_heads_v2."""
from __future__ import annotations

import torch

from organ.graph.logic_organ import Constraint, solve_logic_constraints
from organ.graph.support_heads_v2 import (
    ABSTAIN_ACTIONS,
    EDIT_KINDS,
    LAYOUT_CLASSES,
    LOGIC_TEMPLATES,
    AbstentionCalibratorHead,
    EditLocatorHead,
    LogicHead,
    VisionLayoutHead,
    count_params,
)
from organ.graph.turn_graph import TurnGraph


def test_logic_organ_unique_zebra_ordering() -> None:
    # 3 people in positions 1, 2, 3: Alice < Bob, Charlie != 3, all different -> Charlie=1? Wait:
    # Alice < Bob and Charlie != 3 and Alice != 1 -> Alice=2, Bob=3, Charlie=1 (unique!)
    domains = {"Alice": [1, 2, 3], "Bob": [1, 2, 3], "Charlie": [1, 2, 3]}
    constraints = [
        Constraint("all_different", ("Alice", "Bob", "Charlie")),
        Constraint("lt", ("Alice", "Bob")),
        Constraint("neq", ("Charlie",), 3),
        Constraint("neq", ("Alice",), 1),
    ]
    g = TurnGraph()
    req = g.add("request", {"text": "order Alice Bob Charlie"}, move="test")
    res = solve_logic_constraints(domains, constraints, graph=g, for_=req)
    assert res["status"] == "sat"
    assert res["unique"] is True
    assert res["solution"] == {"Alice": 2, "Bob": 3, "Charlie": 1}
    assert res["node_id"] in g.nodes()


def test_logic_organ_unsat() -> None:
    domains = {"A": [1, 2], "B": [1, 2]}
    constraints = [
        Constraint("eq", ("A", "B")),
        Constraint("lt", ("A", "B")),
    ]
    res = solve_logic_constraints(domains, constraints)
    assert res["status"] == "unsat"
    assert res["solution"] is None


def test_support_heads_v2_shapes_and_sizes() -> None:
    lh = LogicHead()
    eh = EditLocatorHead()
    vh = VisionLayoutHead()
    ah = AbstentionCalibratorHead()

    x256 = torch.randn(4, 256)
    x128 = torch.randn(4, 128)
    assert lh(x256).shape == (4, len(LOGIC_TEMPLATES))
    assert eh(x256).shape == (4, len(EDIT_KINDS))
    assert vh(x256).shape == (4, len(LAYOUT_CLASSES))
    assert ah(x128).shape == (4, len(ABSTAIN_ACTIONS))

    total = count_params(lh) + count_params(eh) + count_params(vh) + count_params(ah)
    assert 200_000 < total < 450_000
