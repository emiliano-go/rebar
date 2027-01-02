"""Tests for the 6 Coding, Memory, and Web support NNs in support_heads_v3."""
from __future__ import annotations

import torch

from organ.graph.support_heads_v3 import (
    DIFF_RISK_CLASSES,
    MEMORY_CONSOLIDATION_CLASSES,
    QUERY_DECOMPOSE_CLASSES,
    SOURCE_TRUST_CLASSES,
    TEMPORAL_ANCHOR_CLASSES,
    TEST_SYNTH_CLASSES,
    DiffRiskHead,
    MemoryConsolidationHead,
    QueryDecomposeHead,
    SourceTrustHead,
    TemporalAnchorHead,
    TestSynthHead,
    count_params,
)


def test_support_heads_v3_shapes_and_budget() -> None:
    x256 = torch.randn(4, 256)
    x128 = torch.randn(4, 128)
    heads = [
        (TestSynthHead(), x256, len(TEST_SYNTH_CLASSES)),
        (DiffRiskHead(), x256, len(DIFF_RISK_CLASSES)),
        (MemoryConsolidationHead(), x256, len(MEMORY_CONSOLIDATION_CLASSES)),
        (TemporalAnchorHead(), x256, len(TEMPORAL_ANCHOR_CLASSES)),
        (QueryDecomposeHead(), x256, len(QUERY_DECOMPOSE_CLASSES)),
        (SourceTrustHead(), x128, len(SOURCE_TRUST_CLASSES)),
    ]
    total = 0
    for head, x, n_cls in heads:
        out = head(x)
        assert out.shape == (4, n_cls)
        total += count_params(head)
    assert 300_000 < total < 600_000
