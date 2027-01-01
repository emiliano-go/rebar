# Proven in proofs/RebarWriter.lean
"""Algorithmic Task Decomposer: plan -> sub-step -> sandbox verify -> commit -> next in TurnGraph."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from organ.graph.python_sandbox import run_python_sandbox
from organ.graph.turn_graph import TurnGraph

if TYPE_CHECKING:
    from organ.graph.jepa_organs import SharedJEPAOrgans


@dataclass(frozen=True)
class AlgoSubStep:
    """A single verifiable algorithmic sub-step."""

    name: str
    description: str
    code: str
    verify_code: str = ""


def run_algo_decompose(
    task: str,
    steps: list[AlgoSubStep],
    graph: TurnGraph,
    *,
    for_: str = "",
    move: str = "algo_decompose",
    timeout: float = 2.0,
    organs: SharedJEPAOrgans | None = None,
    min_lookahead_readiness: float | None = None,
) -> tuple[bool, list[str]]:
    """Execute a multi-step algorithmic plan in TurnGraph with sandbox verification per step."""
    node_ids: list[str] = []
    plan_id = graph.add(
        "evidence",
        {
            "status": "done",
            "kind": "algo_plan",
            "task": task,
            "num_steps": len(steps),
        },
        move=f"{move}:plan",
        for_=for_,
    )
    node_ids.append(plan_id)
    prev_id = plan_id

    for idx, step in enumerate(steps):
        step_id = graph.add(
            "evidence",
            {
                "status": "pending",
                "kind": "algo_substep",
                "step": idx,
                "name": step.name,
                "description": step.description,
            },
            move=f"{move}:step_{idx}",
            for_=for_,
            parents=(prev_id,),
        )
        node_ids.append(step_id)

        if organs is not None:
            from organ.graph.jepa_organs import LOOP_MOVES
            from organ.graph.jepa_writer import project_turn_graph

            lookahead = organs.score_lookahead(project_turn_graph(graph))
            best_idx = int(lookahead["best_move_idx"].item())
            best_move = LOOP_MOVES[best_idx]
            best_readiness = float(lookahead["expected_readiness"][best_idx].item())
            pruned = best_move == "abstain" or (
                min_lookahead_readiness is not None and best_readiness < min_lookahead_readiness
            )
            if pruned:
                miss_id = graph.add(
                    "miss",
                    {
                        "status": "pruned",
                        "kind": "algo_step_pruned",
                        "step": idx,
                        "name": step.name,
                        "best_move": best_move,
                        "expected_readiness": best_readiness,
                    },
                    move=f"{move}:prune_{idx}",
                    for_=for_,
                    parents=(step_id,),
                )
                node_ids.append(miss_id)
                return False, node_ids

        full_code = f"{step.code}\n{step.verify_code}".strip()
        sandbox_id, sandbox_data = run_python_sandbox(
            full_code,
            graph,
            timeout=timeout,
            for_=for_,
            move=f"{move}:verify_{idx}",
            as_value=False,
        )
        node_ids.append(sandbox_id)

        if sandbox_data.get("status") != "done":
            miss_id = graph.add(
                "miss",
                {
                    "status": "error",
                    "kind": "algo_step_failed",
                    "step": idx,
                    "name": step.name,
                    "error": sandbox_data.get("error", "verification_failed"),
                },
                move=f"{move}:miss_{idx}",
                for_=for_,
                parents=(step_id, sandbox_id),
            )
            node_ids.append(miss_id)
            return False, node_ids

        commit_id = graph.add(
            "value",
            {
                "status": "done",
                "kind": "algo_commit",
                "step": idx,
                "name": step.name,
                "stdout": sandbox_data.get("stdout", ""),
            },
            move=f"{move}:commit_{idx}",
            for_=for_,
            parents=(step_id, sandbox_id),
        )
        node_ids.append(commit_id)
        prev_id = commit_id

    return True, node_ids
