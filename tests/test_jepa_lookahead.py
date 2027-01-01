"""Tests for Graph-JEPA v2 upgrades: 3-round gated residuals, contrastive twin loss, and lookahead."""
from __future__ import annotations

import pytest
import torch

from organ.graph.jepa_organs import LOOP_MOVES, SharedJEPAOrgans
from organ.graph.jepa_writer import (
    GraphJEPAEncoder,
    contrastive_twin_loss,
    project_turn_graph,
)
from organ.graph.turn_graph import TurnGraph


def _sample_graph() -> TurnGraph:
    tg = TurnGraph()
    q = tg.add("request", {"text": "What is the price?"}, move="user")
    tg.add("evidence", {"surface": "$12", "role_tokens": ["price"]}, move="docs", parents=(q,))
    return tg


def test_encoder_default_3_rounds_and_gated_residuals():
    enc = GraphJEPAEncoder()
    assert len(enc.msg_layers) == 3
    assert len(enc.gate_layers) == 3
    assert len(enc.norms) == 3
    assert len(enc.ffns) == 3

    pg = project_turn_graph(_sample_graph())
    z = enc(pg)
    assert z.shape == (len(pg.node_ids), enc.d_out)
    assert torch.isfinite(z).all()


def test_contrastive_twin_loss_pushes_hard_negatives_apart():
    z_a = torch.zeros(4, 16, requires_grad=True)
    z_same = torch.zeros(4, 16)
    loss_close = contrastive_twin_loss(z_a, z_same, margin=0.5)
    assert loss_close.item() == pytest.approx(0.5, abs=1e-4)
    loss_close.backward()
    assert z_a.grad is not None

    z_far = torch.ones(4, 16) * 2.0
    loss_far = contrastive_twin_loss(z_a.detach(), z_far, margin=0.5)
    assert loss_far.item() == 0.0


def test_score_lookahead_predicts_all_moves_and_readiness():
    organs = SharedJEPAOrgans()
    pg = project_turn_graph(_sample_graph())
    out = organs.score_lookahead(pg)

    assert out["z_next"].shape == (len(LOOP_MOVES), organs.encoder.d_out)
    assert out["expected_readiness"].shape == (len(LOOP_MOVES),)
    assert 0 <= int(out["best_move_idx"].item()) < len(LOOP_MOVES)

    loss = out["expected_readiness"].sum()
    loss.backward()
    assert organs.move_emb.weight.grad is not None
    assert organs.lookahead_predictor[0].weight.grad is not None
