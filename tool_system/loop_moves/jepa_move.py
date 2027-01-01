"""Graph-JEPA loop move: injects UserProfileStore nodes and scores TurnGraph.

Proven append-only TurnGraph and live-mask invariants in ``proofs/RebarWriter.lean``.
"""
from __future__ import annotations

import pathlib

import torch

from organ.graph.big_loop import Move, Obs, State
from organ.graph.jepa_organs import LOOP_MOVES, SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import (
    UserProfileStore,
    online_adapt_move_head,
    save_user_head_delta,
)


def build_jepa_move(
    organs: SharedJEPAOrgans | None = None,
    profile_store: UserProfileStore | None = None,
    ready_threshold: float = 0.5,
) -> Move:
    """Build a ``big_loop.Move`` backed by ``SharedJEPAOrgans`` and ``UserProfileStore``."""
    model = organs or SharedJEPAOrgans()

    def run(part: str, state: State) -> Obs:
        if profile_store is not None:
            req_nodes = [
                nid for nid, node in state.graph.nodes().items()
                if node.get("kind") == "request"
            ]
            req_id = req_nodes[-1] if req_nodes else ""
            profile_store.inject_into_turn_graph(state.graph, req_id=req_id)

        pg = project_turn_graph(state.known)
        with torch.no_grad():
            scores = model.score_loop(pg)

        move_logits = scores["move_logits"]
        best_idx = int(torch.argmax(move_logits).item())
        jepa_move = LOOP_MOVES[best_idx]
        readiness = float(scores["readiness"].mean().item())
        jepa_ready = readiness >= ready_threshold

        status = "done" if jepa_ready else "missing"
        return Obs(
            status,
            "",
            data={
                "jepa_move": jepa_move,
                "jepa_ready": jepa_ready,
                "readiness": readiness,
            },
        )

    return Move("jepa", run)


def record_user_correction(
    organs: SharedJEPAOrgans,
    graph: TurnGraph,
    correct_move: str,
    head_delta_path: pathlib.Path | None = None,
    lr: float = 0.08,
    steps: int = 8,
) -> float:
    """Adapt ``organs.move_scorer`` on a user correction (encoder frozen) and optionally save delta."""
    elapsed_ms = online_adapt_move_head(
        organs,
        graph,
        correct_move,
        lr=lr,
        steps=steps,
    )
    if head_delta_path is not None:
        save_user_head_delta(organs, head_delta_path)
    return elapsed_ms
