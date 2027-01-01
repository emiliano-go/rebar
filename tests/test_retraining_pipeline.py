"""End-to-end tests for the retraining pipeline:
- online_adapt_move_head + save_user_head_delta + gated_online_adapt_move_head
- training/writer/train_dpo_writer.py (synthetic CPU forward/backward step)
- training/writer/train_grpo_writer.py (synthetic CPU forward/backward step)
- organ/head_train.py (import and NumPy backend sanity check)
"""
from __future__ import annotations

import argparse
import math
import pathlib

import numpy as np
import torch

from organ import head_train
from organ.graph.jepa_organs import LOOP_MOVES, SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import (
    gated_online_adapt_move_head,
    online_adapt_move_head,
    save_user_head_delta,
)
from training.writer import train_dpo_writer, train_grpo_writer


def _make_graph(text: str) -> TurnGraph:
    g = TurnGraph()
    g.request(text)
    return g


def _predict_move(organs: SharedJEPAOrgans, graph: TurnGraph) -> str:
    pg = project_turn_graph(graph, device="cpu")
    with torch.no_grad():
        z = organs.encoder(pg)
        pooled = organs.pool_live(z, pg)
        idx = int(organs.move_scorer(pooled).argmax(dim=-1).item())
    return LOOP_MOVES[idx]


def test_online_adapt_and_save_head_delta(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(0)
    organs = SharedJEPAOrgans()
    g = _make_graph("Run a Python calculation for 17 * 23")

    elapsed_ms = online_adapt_move_head(organs, g, "code", lr=0.2, steps=12)
    assert elapsed_ms >= 0.0
    assert _predict_move(organs, g) == "code"

    delta_path = tmp_path / "user_head_delta.pt"
    size_bytes = save_user_head_delta(organs, delta_path)
    assert delta_path.exists()
    assert 0 < size_bytes < 30_000
    saved = torch.load(delta_path, map_location="cpu", weights_only=True)
    assert set(saved.keys()) == {"move_scorer", "memory_rel_head", "web_hop_head"}


def test_gated_online_adapt_promotes_when_held_out_improves() -> None:
    torch.manual_seed(1)
    organs = SharedJEPAOrgans()
    g = _make_graph("Inspect repository files using shell")
    before_pred = _predict_move(organs, g)
    target_move = "bash" if before_pred != "bash" else "code"

    before_w = organs.move_scorer.weight.detach().clone()
    result = gated_online_adapt_move_head(
        organs,
        g,
        target_move,
        held_out=[(g, target_move)],
        lr=0.2,
        steps=12,
    )
    assert result.promoted is True
    assert result.rolled_back is False
    assert result.before_errors == 1
    assert result.after_errors == 0
    assert result.total == 1
    assert _predict_move(organs, g) == target_move
    assert not torch.equal(before_w, organs.move_scorer.weight.detach())


def test_gated_online_adapt_rolls_back_on_held_out_regression() -> None:
    torch.manual_seed(2)
    organs = SharedJEPAOrgans()
    g_held = _make_graph("Compute factorial of 10 in Python")
    online_adapt_move_head(organs, g_held, "code", lr=0.2, steps=12)
    assert _predict_move(organs, g_held) == "code"

    before_state = {
        k: v.detach().clone() for k, v in organs.move_scorer.state_dict().items()
    }
    result = gated_online_adapt_move_head(
        organs,
        g_held,
        "abstain",
        held_out=[(g_held, "code")],
        lr=0.3,
        steps=20,
    )
    assert result.promoted is False
    assert result.rolled_back is True
    assert result.before_errors == 0
    assert result.after_errors == 1
    assert result.total == 1
    # Weights must be restored exactly and prediction preserved
    for k, v in before_state.items():
        assert torch.equal(organs.move_scorer.state_dict()[k], v)
    assert _predict_move(organs, g_held) == "code"


def test_train_dpo_writer_synthetic_cpu_step() -> None:
    args = argparse.Namespace(
        data=None,
        vocab=None,
        out_dir=None,
        loss="simpo",
        steps=1,
        lr=1e-3,
        beta=2.0,
        gamma=0.5,
        log_every=1,
        seed=0,
        tiny=True,
        cpu=True,
    )
    loss = train_dpo_writer.train_dpo(args)
    assert isinstance(loss, float)
    assert math.isfinite(loss)


def test_train_grpo_writer_synthetic_cpu_step() -> None:
    args = argparse.Namespace(
        prompts=None,
        vocab=None,
        out_dir=None,
        steps=1,
        group_size=2,
        max_new_tokens=4,
        lr=1e-3,
        log_every=1,
        seed=0,
        tiny=True,
        cpu=True,
    )
    loss = train_grpo_writer.train_grpo(args)
    assert isinstance(loss, float)
    assert math.isfinite(loss)


def test_head_train_numpy_sanity() -> None:
    rng = np.random.RandomState(0)
    X = rng.randn(12, 4).astype(np.float32)
    classes = ["alpha", "beta", "gamma"]
    y = [classes[i % len(classes)] for i in range(12)]
    mu = X.mean(axis=0).astype(np.float32)
    sd = (X.std(axis=0) + 1e-6).astype(np.float32)

    out = head_train.train_numpy(
        X, y, classes, mu, sd, steps=5, lr=0.1, wd=0.0, seed=0
    )
    assert set(out.keys()) == {"W", "b", "mu", "sd", "classes"}
    assert out["W"].shape == (3, 4)
    assert out["b"].shape == (3,)
    assert np.all(np.isfinite(out["W"]))
    assert np.all(np.isfinite(out["b"]))
    assert list(out["classes"]) == classes
