"""Tests for Verifier-Guided MCTS over TurnGraph."""
from __future__ import annotations

from organ.graph.mcts_search import MCTSNode, run_verifier_mcts
from organ.graph.turn_graph import TurnGraph


def test_mcts_node_ucb1_favors_higher_prior_and_decays_with_visits() -> None:
    root = MCTSNode(state="root", visits=4, total_reward=1.0)
    high_prior = MCTSNode(state="a", action="a", parent=root, prior=0.9)
    low_prior = MCTSNode(state="b", action="b", parent=root, prior=0.2)

    assert high_prior.ucb1() > low_prior.ucb1()

    before = high_prior.ucb1()
    high_prior.visits = 3
    high_prior.total_reward = 0.0
    assert high_prior.ucb1() < before


def test_mcts_backtracks_out_of_deceptive_greedy_dead_end() -> None:
    """Deceptive branch looks good at depth 1 (reward 0.8) then dead-ends at 0.0;
    true branch starts at 0.0 and reaches verified 1.0 at depth 2."""
    tree: dict[str, list[tuple[str, str]]] = {
        "root": [("deceptive", "D1"), ("careful", "S1")],
        "D1": [("dead_end", "D2")],
        "D2": [],
        "S1": [("solve", "S2")],
        "S2": [],
    }
    rewards: dict[str, float] = {
        "root": 0.0,
        "D1": 0.8,
        "D2": 0.0,
        "S1": 0.0,
        "S2": 1.0,
    }

    graph = TurnGraph()
    req_id = graph.request("find verified solution")

    result = run_verifier_mcts(
        "root",
        lambda state: tree.get(state, []),
        lambda state: rewards.get(state, 0.0),
        graph,
        max_iterations=24,
        max_depth=4,
        for_=req_id,
    )

    assert result["solved"] is True
    assert result["best_reward"] == 1.0
    assert result["path"] == ["careful", "solve"]
    assert result["state"] == "S2"
    assert result["iterations"] >= 1
    assert result["nodes_explored"] >= 3

    node = graph.nodes()[result["node_id"]]
    assert node["kind"] == "evidence"
    assert node["for"] == req_id
    assert node["data"]["subtype"] == "mcts_solution"
    assert node["data"]["status"] == "done"
    assert node["data"]["path"] == ["careful", "solve"]
    assert node["data"]["best_reward"] == 1.0
    assert node["data"]["iterations"] == result["iterations"]
    assert node["data"]["nodes_explored"] == result["nodes_explored"]


def test_mcts_prm_prior_finds_solution_in_fewer_iterations() -> None:
    """With 6 sibling branches where the 6th is the solution, a PRM prior
    guides MCTS to the winning branch in fewer iterations than uniform search."""
    tree: dict[str, list[tuple[str, str]]] = {
        "root": [(f"b{i}", f"B{i}") for i in range(6)],
        "B5": [("finish", "GOAL")],
    }
    rewards: dict[str, float] = {"GOAL": 1.0}

    g_uninformed = TurnGraph()
    uninformed = run_verifier_mcts(
        "root",
        lambda s: tree.get(s, []),
        lambda s: rewards.get(s, 0.0),
        g_uninformed,
        prm_fn=None,
        max_iterations=24,
        max_depth=4,
    )

    def prm(state: str, action: str) -> float:
        if state == "root":
            if action == "b5":
                return 0.95
            if action in {"b0", "b1"}:
                return 0.0  # pruned outright
            return 0.1
        return 1.0

    g_guided = TurnGraph()
    guided = run_verifier_mcts(
        "root",
        lambda s: tree.get(s, []),
        lambda s: rewards.get(s, 0.0),
        g_guided,
        prm_fn=prm,
        max_iterations=24,
        max_depth=4,
    )

    assert uninformed["solved"] is True
    assert guided["solved"] is True
    assert guided["path"] == ["b5", "finish"]
    assert guided["iterations"] < uninformed["iterations"]
    assert guided["nodes_explored"] < uninformed["nodes_explored"]


def test_mcts_commits_clean_miss_when_no_solution_within_budget() -> None:
    tree: dict[str, list[tuple[str, str]]] = {
        "root": [("left", "L1"), ("right", "R1")],
        "L1": [("deeper", "L2")],
        "R1": [("deeper", "R2")],
    }
    rewards: dict[str, float] = {"L1": 0.3, "R1": 0.4, "L2": 0.2, "R2": 0.5}

    graph = TurnGraph()
    req_id = graph.request("unsolvable search")

    result = run_verifier_mcts(
        "root",
        lambda s: tree.get(s, []),
        lambda s: rewards.get(s, 0.0),
        graph,
        max_iterations=6,
        max_depth=3,
        target_reward=1.0,
        for_=req_id,
    )

    assert result["solved"] is False
    assert result["best_reward"] == 0.5
    assert result["iterations"] == 6

    node = graph.nodes()[result["node_id"]]
    assert node["kind"] == "miss"
    assert node["for"] == req_id
    assert node["data"]["status"] == "error"
    assert node["data"]["best_reward"] == 0.5
    assert node["data"]["iterations"] == 6
    assert node["data"]["nodes_explored"] == result["nodes_explored"]
    assert node["data"]["path"] == ["right", "deeper"]
