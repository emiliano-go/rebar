# Proven in proofs/RebarWriter.lean
"""Six CPU-native support NNs for Coding, Memory, and Web Research.

Coding:
  1. ``TestSynthHead`` (~90K params): edge-case category for test-first repro.
  2. ``DiffRiskHead`` (~60K params): pre-execution patch risk scorer.
Memory:
  3. ``MemoryConsolidationHead`` (~70K params): append / supersede / merge / drop_noise.
  4. ``TemporalAnchorHead`` (~60K params): latest_state / point_in_time / duration_diff / causal_sequence.
Web:
  5. ``QueryDecomposeHead`` (~80K params): single_hop / bridge_entity / comparison / temporal_verify.
  6. ``SourceTrustHead`` (~50K params): primary_source / recency_match / direct_answer / snippet_noise.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from organ.graph.support_heads_v2 import _MLPHead, count_params

TEST_SYNTH_CLASSES = (
    "empty_input",
    "boundary_zero_neg",
    "type_mismatch",
    "state_order",
    "regression_invariant",
)
DIFF_RISK_CLASSES = ("safe_local", "api_break", "side_effect", "over_edit")
MEMORY_CONSOLIDATION_CLASSES = ("append", "supersede", "merge", "drop_noise")
TEMPORAL_ANCHOR_CLASSES = ("latest_state", "point_in_time", "duration_diff", "causal_sequence")
QUERY_DECOMPOSE_CLASSES = ("single_hop", "bridge_entity", "comparison", "temporal_verify")
SOURCE_TRUST_CLASSES = ("primary_source", "recency_match", "direct_answer", "snippet_noise")


class TestSynthHead(nn.Module):
    """~90K-param edge-case test category classifier for ``coding_loop``."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 240, len(TEST_SYNTH_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class DiffRiskHead(nn.Module):
    """~60K-param pre-execution surgical patch risk classifier."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 176, len(DIFF_RISK_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class MemoryConsolidationHead(nn.Module):
    """~70K-param memory write action classifier for ``TemporalMemoryStore``."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 192, len(MEMORY_CONSOLIDATION_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class TemporalAnchorHead(nn.Module):
    """~60K-param temporal query intent classifier for ``temporal_memory``."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 176, len(TEMPORAL_ANCHOR_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class QueryDecomposeHead(nn.Module):
    """~80K-param web query decomposition classifier for ``web_multihop``."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 224, len(QUERY_DECOMPOSE_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class SourceTrustHead(nn.Module):
    """~50K-param web passage source-trust classifier for ``web_passage_reranker``."""

    def __init__(self, in_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 192, len(SOURCE_TRUST_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


__all__ = [
    "DIFF_RISK_CLASSES",
    "MEMORY_CONSOLIDATION_CLASSES",
    "QUERY_DECOMPOSE_CLASSES",
    "SOURCE_TRUST_CLASSES",
    "TEMPORAL_ANCHOR_CLASSES",
    "TEST_SYNTH_CLASSES",
    "DiffRiskHead",
    "MemoryConsolidationHead",
    "QueryDecomposeHead",
    "SourceTrustHead",
    "TemporalAnchorHead",
    "TestSynthHead",
    "count_params",
]
