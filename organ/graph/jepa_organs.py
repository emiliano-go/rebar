"""Shared <1M Graph-JEPA backbone + tiny task heads for all non-composer YES organs.

Replaces separate heuristics/models across:
1. big_loop (readiness + move_scorer)
2. call_head / step_head (role_bind_head)
3. web_loop / web_ircot (web_hop_head: stop vs search_more)
4. memory_turn / memory_gate (memory_rel_head: new/updates/contradicts/duplicate)
5. code_turn / safe_bash (scope_head: valid vs out-of-scope)

Proven in ``proofs/RebarWriter.lean`` (append-only TurnGraph & live_mask invariants).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from organ.graph.jepa_writer import GraphJEPAEncoder, KIND_TO_ID, ProjectedGraph

LOOP_MOVES = ("docs", "web", "memory", "code", "bash", "write", "abstain")
MEMORY_RELS = ("new", "updates", "contradicts", "duplicate")
WEB_ACTIONS = ("stop_and_answer", "search_more", "abstain")


class SharedJEPAOrgans(nn.Module):
    """One shared <1M GraphJEPAEncoder + 5 tiny (<0.1M total) organ heads."""

    def __init__(self, encoder: GraphJEPAEncoder | None = None):
        super().__init__()
        self.encoder = encoder or GraphJEPAEncoder(d_hidden=128, d_out=384, n_rounds=2)
        d = self.encoder.d_out
        self.move_scorer = nn.Linear(d, len(LOOP_MOVES))
        self.web_hop_head = nn.Linear(d, len(WEB_ACTIONS))
        self.memory_rel_head = nn.Linear(d, len(MEMORY_RELS))
        self.role_pair_head = nn.Linear(d * 3, 2)      # (param_vec, val_vec, param*val) -> match logit
        self.scope_head = nn.Linear(d, 2)              # node_vec -> allowed/relevant

    def pool_live(self, z: torch.Tensor, g: ProjectedGraph) -> torch.Tensor:
        mask = g.live_mask & (g.kind_ids != KIND_TO_ID["miss"])
        live = z[mask] if mask.any() else z
        return live.mean(dim=0)

    def score_loop(self, g: ProjectedGraph) -> dict[str, torch.Tensor]:
        z = self.encoder(g)
        pooled = self.pool_live(z, g)
        return {
            "z": z,
            "readiness": self.encoder.readiness(z, g.live_mask, g.kind_ids),
            "move_logits": self.move_scorer(pooled),
            "web_hop_logits": self.web_hop_head(pooled),
            "memory_rel_logits": self.memory_rel_head(pooled),
            "scope_logits": self.scope_head(z),
        }

    def score_role_pair(self, z: torch.Tensor, param_idx: int, val_idx: int) -> torch.Tensor:
        zp, zv = z[param_idx], z[val_idx]
        return self.role_pair_head(torch.cat([zp, zv, zp * zv], dim=-1))
