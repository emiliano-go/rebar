"""Tests for tiny CPU support heads (PRMHead, SemanticRerankHead, RecoveryHead)."""
from __future__ import annotations

import time

import torch

from organ.graph.mcts_search import run_verifier_mcts
from organ.graph.support_heads import (
    PRMHead,
    RECOVERY_MOVES,
    RecoveryHead,
    SemanticRerankHead,
)
from organ.graph.turn_graph import TurnGraph


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_combined_parameter_count_under_500k() -> None:
    prm = PRMHead()
    rerank = SemanticRerankHead()
    recovery = RecoveryHead()

    total = _count_params(prm) + _count_params(rerank) + _count_params(recovery)
    assert total < 500_000, f"Expected <500K combined params, got {total}"


def test_cpu_forward_latency_under_5ms() -> None:
    torch.manual_seed(0)
    prm = PRMHead().eval()
    rerank = SemanticRerankHead().eval()
    recovery = RecoveryHead().eval()

    x = torch.randn(384)
    cands = torch.randn(8, 384)
    miss = torch.randn(384)

    # Warmup
    with torch.no_grad():
        prm(x)
        rerank(x, cands)
        recovery(x, miss)

    runs = 20
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            prm(x)
            rerank(x, cands)
            recovery(x, miss)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs
    assert avg_ms < 5.0, f"Expected <5 ms combined CPU forward, got {avg_ms:.3f} ms"


def test_output_ranges_and_shapes() -> None:
    torch.manual_seed(42)
    prm = PRMHead().eval()
    rerank = SemanticRerankHead().eval()
    recovery = RecoveryHead().eval()

    # PRMHead single + batch
    single_prob = prm(torch.randn(384))
    assert single_prob.shape == ()
    assert 0.0 <= float(single_prob.item()) <= 1.0

    batch_probs = prm(torch.randn(6, 384))
    assert batch_probs.shape == (6,)
    assert torch.all((batch_probs >= 0.0) & (batch_probs <= 1.0))

    # SemanticRerankHead single, broadcast, batch, and rerank helper
    q = torch.randn(384)
    c = torch.randn(384)
    s_single = rerank(q, c)
    assert s_single.shape == ()

    c_batch = torch.randn(5, 384)
    s_bcast = rerank(q, c_batch)
    assert s_bcast.shape == (5,)

    order, top_scores = rerank.rerank(q, c_batch, top_k=3)
    assert order.shape == (3,)
    assert top_scores.shape == (3,)
    assert float(top_scores[0]) >= float(top_scores[1]) >= float(top_scores[2])

    # RecoveryHead single + with miss_emb + batch
    assert RECOVERY_MOVES == (
        "patch_fn",
        "install_dep",
        "reread_docs",
        "ask_user",
        "rollback_and_branch",
    )
    logits = recovery(torch.randn(384))
    assert logits.shape == (5,)

    logits_batch = recovery(torch.randn(4, 384), torch.randn(4, 384))
    assert logits_batch.shape == (4, 5)

    move, move_logits = recovery.predict_move(torch.randn(384), torch.randn(384))
    assert move in RECOVERY_MOVES
    assert move_logits.shape == (5,)


def test_prm_integration_with_run_verifier_mcts() -> None:
    torch.manual_seed(7)
    prm = PRMHead().eval()
    graph = TurnGraph()

    def expand_fn(state: int) -> list[tuple[str, int]]:
        return [("inc1", state + 1), ("inc2", state + 2)]

    def verify_fn(state: int) -> float:
        return 1.0 if state == 3 else 0.0

    def prm_fn(state: int, action: str) -> float:
        gen = torch.Generator().manual_seed(abs(hash((state, action))) % (2**31))
        emb = torch.randn(384, generator=gen)
        return prm.score_branch(emb)

    result = run_verifier_mcts(
        root_state=0,
        expand_fn=expand_fn,
        verify_fn=verify_fn,
        graph=graph,
        prm_fn=prm_fn,
        max_iterations=16,
        max_depth=3,
    )

    assert result["solved"] is True
    assert result["state"] == 3
    assert result["best_reward"] == 1.0
    assert sum(1 if a == "inc1" else 2 for a in result["path"]) == 3
