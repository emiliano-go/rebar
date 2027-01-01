"""Dedicated <200K CodeHead on top of SharedJEPAOrgans / GraphJEPAEncoder.

Predicts the next coding action and suspect target symbol node directly from
TurnGraph embeddings while masking reverted/non-live nodes to ``-1e4``.

# Proven in proofs/RebarWriter.lean
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from organ.graph.jepa_organs import SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.turn_graph import TurnGraph

CODE_ACTIONS = ("patch_fn", "create_file", "run_test", "install_dep", "ask_clarify")
NON_LIVE_MASK_VALUE = -1e4


class CodeHead(nn.Module):
    """Tiny (<200K params, <1 ms CPU) action + target-symbol head over Graph-JEPA nodes."""

    def __init__(self, d_in: int = 384, d_hidden: int = 256, n_actions: int = len(CODE_ACTIONS)):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.n_actions = n_actions
        self.action_head = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, n_actions),
        )
        self.symbol_head = nn.Sequential(
            nn.Linear(d_in, d_hidden // 2),
            nn.SiLU(),
            nn.Linear(d_hidden // 2, 1),
        )

    def forward(
        self, z_nodes: torch.Tensor, live_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool live nodes for action logits and score each live node for target symbol."""
        mask = live_mask.bool()
        pooled = z_nodes[mask].mean(dim=0) if mask.any() else z_nodes.mean(dim=0)
        action_logits = self.action_head(pooled)
        symbol_logits = self.symbol_head(z_nodes).squeeze(-1)
        symbol_logits = symbol_logits.masked_fill(~mask, NON_LIVE_MASK_VALUE)
        return action_logits, symbol_logits

    def predict_code_step(
        self,
        organs: SharedJEPAOrgans,
        graph: TurnGraph,
        *,
        for_: str = "",
        move: str = "code_head",
    ) -> dict[str, Any]:
        """Encode TurnGraph on CPU, pick action + live target node, and commit plan evidence."""
        pg = project_turn_graph(graph, device="cpu")
        with torch.no_grad():
            z_nodes = organs.encoder(pg)
            action_logits, symbol_logits = self.forward(z_nodes, pg.live_mask)

        action_idx = int(action_logits.argmax().item())
        action = CODE_ACTIONS[action_idx] if action_idx < len(CODE_ACTIONS) else str(action_idx)

        if pg.live_mask.any():
            top_node_idx = int(symbol_logits.argmax().item())
            top_node_id = pg.node_ids[top_node_idx]
        else:
            top_node_idx = -1
            top_node_id = ""

        if action_logits.numel() >= 2:
            top2 = torch.topk(action_logits, k=2).values
            margin = float((top2[0] - top2[1]).item())
        else:
            margin = 0.0

        plan_data = {
            "subtype": "code_head_plan",
            "action": action,
            "action_idx": action_idx,
            "target_node_idx": top_node_idx,
            "target_node_id": top_node_id,
            "confidence_margin": margin,
        }
        node_id = graph.add("evidence", plan_data, move=move, for_=for_)
        return {
            **plan_data,
            "node_id": node_id,
            "action_logits": action_logits.tolist(),
            "symbol_logits": symbol_logits.tolist(),
        }
