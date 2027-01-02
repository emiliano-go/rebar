"""Tiny CPU support NNs (<500K params combined, <2 ms CPU) for MCTS, reranking, and recovery.

1. ``PRMHead``: predicts ``P(branch leads to verifier pass)`` in ``[0.0, 1.0]`` for ``mcts_search.py``.
2. ``SemanticRerankHead``: scores ``(query_emb, candidate_emb)`` pairs for ``CodeEngram`` and ``Documents``.
3. ``RecoveryHead``: predicts optimal recovery move logits from ``(TurnGraph + miss_node)`` pooled embedding.

# Proven in proofs/RebarWriter.lean
"""
from __future__ import annotations

import torch
import torch.nn as nn

RECOVERY_MOVES = (
    "patch_fn",
    "install_dep",
    "reread_docs",
    "ask_user",
    "rollback_and_branch",
)


class PRMHead(nn.Module):
    """Process Reward Model head predicting P(branch leads to verifier pass) in [0.0, 1.0]."""

    def __init__(self, d_in: int = 384, d_hidden: int = 128):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, branch_emb: torch.Tensor) -> torch.Tensor:
        """Return pass probability in [0.0, 1.0] for one or a batch of branch embeddings."""
        return self.net(branch_emb).squeeze(-1)

    @torch.no_grad()
    def score_branch(self, branch_emb: torch.Tensor) -> float:
        """Return scalar pass probability in [0.0, 1.0] for MCTS prior/pruning."""
        return float(self.forward(branch_emb).item())


class SemanticRerankHead(nn.Module):
    """Tiny pairwise reranker over (query_emb, candidate_emb) for CodeEngram and Documents."""

    def __init__(self, d_in: int = 384, d_hidden: int = 128):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.net = nn.Sequential(
            nn.Linear(d_in * 3, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 1),
        )

    def forward(
        self, query_emb: torch.Tensor, candidate_emb: torch.Tensor
    ) -> torch.Tensor:
        """Score (query_emb, candidate_emb) pairs using concat + elementwise product."""
        q = query_emb
        c = candidate_emb
        if q.ndim == 1 and c.ndim == 2:
            q = q.unsqueeze(0).expand(c.shape[0], -1)
        elif q.ndim == 2 and c.ndim == 1:
            c = c.unsqueeze(0).expand(q.shape[0], -1)
        pair_feat = torch.cat([q, c, q * c], dim=-1)
        return self.net(pair_feat).squeeze(-1)

    @torch.no_grad()
    def rerank(
        self,
        query_emb: torch.Tensor,
        candidate_embs: torch.Tensor,
        *,
        top_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (indices, scores) sorted by descending relevance."""
        scores = self.forward(query_emb, candidate_embs)
        if scores.ndim == 0:
            scores = scores.unsqueeze(0)
        order = torch.argsort(scores, descending=True)
        if top_k is not None:
            order = order[:top_k]
        return order, scores[order]


class RecoveryHead(nn.Module):
    """Predicts optimal recovery move logits from (TurnGraph + miss_node) pooled embedding."""

    def __init__(
        self,
        d_in: int = 384,
        d_hidden: int = 128,
        n_moves: int = len(RECOVERY_MOVES),
    ):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.n_moves = n_moves
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, n_moves),
        )

    def forward(
        self,
        pooled_emb: torch.Tensor,
        miss_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return recovery move logits of shape (..., n_moves)."""
        x = (pooled_emb + miss_emb) * 0.5 if miss_emb is not None else pooled_emb
        return self.net(x)

    @torch.no_grad()
    def predict_move(
        self,
        pooled_emb: torch.Tensor,
        miss_emb: torch.Tensor | None = None,
    ) -> tuple[str, torch.Tensor]:
        """Return (best_recovery_move, logits) for a single pooled embedding."""
        logits = self.forward(pooled_emb, miss_emb)
        idx = int(logits.argmax(dim=-1).item())
        move = RECOVERY_MOVES[idx] if idx < len(RECOVERY_MOVES) else str(idx)
        return move, logits
