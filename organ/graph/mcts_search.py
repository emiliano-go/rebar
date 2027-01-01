# Proven in proofs/RebarWriter.lean
"""Verifier-Guided MCTS over TurnGraph.

Runs UCB1/PUCT selection, expansion, optional <1 ms PRM prior/pruning,
hard external verification, and backpropagation, then commits the winning
verified path as ``evidence`` (``subtype="mcts_solution"``) or ``miss``
into ``TurnGraph``.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from organ.graph.turn_graph import TurnGraph


@dataclass
class MCTSNode:
    """Single node in the verifier-guided MCTS tree."""

    state: Any
    action: Any = None
    parent: MCTSNode | None = None
    children: list[MCTSNode] = field(default_factory=list)
    visits: int = 0
    total_reward: float = 0.0
    prior: float = 1.0

    def ucb1(self, c_puct: float = 1.414) -> float:
        """PUCT / UCB1 score combining mean value and prior-weighted exploration."""
        q_value = (self.total_reward / self.visits) if self.visits > 0 else 0.0
        parent_visits = self.parent.visits if self.parent is not None else 1
        exploration = (
            c_puct
            * self.prior
            * math.sqrt(max(1, parent_visits))
            / (1.0 + self.visits)
        )
        return q_value + exploration


def _node_depth(node: MCTSNode) -> int:
    depth = 0
    cur = node.parent
    while cur is not None:
        depth += 1
        cur = cur.parent
    return depth


def _extract_path(node: MCTSNode) -> list[Any]:
    actions: list[Any] = []
    cur: MCTSNode | None = node
    while cur is not None and cur.parent is not None:
        actions.append(cur.action)
        cur = cur.parent
    actions.reverse()
    return actions


def _backpropagate(node: MCTSNode, reward: float) -> None:
    cur: MCTSNode | None = node
    while cur is not None:
        cur.visits += 1
        cur.total_reward += reward
        cur = cur.parent


def run_verifier_mcts(
    root_state: Any,
    expand_fn: Callable[[Any], Sequence[tuple[Any, Any]]],
    verify_fn: Callable[[Any], float],
    graph: TurnGraph,
    *,
    prm_fn: Callable[[Any, Any], float] | None = None,
    max_iterations: int = 24,
    max_depth: int = 4,
    c_puct: float = 1.414,
    target_reward: float = 1.0,
    for_: str = "",
    move: str = "mcts_search",
) -> dict[str, Any]:
    """Run verifier-guided MCTS and commit the verified path or miss to ``graph``."""
    root = MCTSNode(state=root_state)
    root_reward = float(verify_fn(root_state))
    _backpropagate(root, root_reward)

    best_node = root
    best_reward = root_reward
    nodes_explored = 1
    iterations = 0
    expanded: set[int] = set()

    if best_reward < target_reward:
        for it in range(1, max_iterations + 1):
            iterations = it

            # 1. Selection via UCB1/PUCT
            node = root
            while id(node) in expanded and node.children and _node_depth(node) < max_depth:
                node = max(node.children, key=lambda child: child.ucb1(c_puct))

            # 2. Expansion + optional PRM prior/pruning
            if id(node) not in expanded and _node_depth(node) < max_depth:
                expanded.add(id(node))
                for action, next_state in expand_fn(node.state):
                    prior = float(prm_fn(node.state, action)) if prm_fn is not None else 1.0
                    if prior <= 0.0:
                        continue
                    node.children.append(
                        MCTSNode(
                            state=next_state,
                            action=action,
                            parent=node,
                            prior=prior,
                        )
                    )
                if node.children:
                    node = max(node.children, key=lambda child: child.ucb1(c_puct))

            # 3. Hard external verification
            if node.visits == 0:
                nodes_explored += 1
            reward = float(verify_fn(node.state))
            if reward > best_reward:
                best_reward = reward
                best_node = node

            # 4. Backpropagation
            _backpropagate(node, reward)

            if best_reward >= target_reward:
                break

    path = _extract_path(best_node)
    solved = best_reward >= target_reward

    if solved:
        payload: dict[str, Any] = {
            "status": "done",
            "subtype": "mcts_solution",
            "iterations": iterations,
            "nodes_explored": nodes_explored,
            "best_reward": best_reward,
            "path": path,
            "state": best_node.state,
        }
        node_id = graph.add("evidence", payload, move=move, for_=for_)
    else:
        payload = {
            "status": "error",
            "error": "mcts_target_not_reached",
            "subtype": "mcts_miss",
            "iterations": iterations,
            "nodes_explored": nodes_explored,
            "best_reward": best_reward,
            "path": path,
            "state": best_node.state,
        }
        node_id = graph.add("miss", payload, move=move, for_=for_)

    return {
        "node_id": node_id,
        "solved": solved,
        "iterations": iterations,
        "nodes_explored": nodes_explored,
        "best_reward": best_reward,
        "path": path,
        "state": best_node.state,
    }
