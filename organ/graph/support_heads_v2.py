# Proven in proofs/RebarWriter.lean
"""Four tiny CPU-native support NNs extending Rebar's SharedJEPAOrgans.

1. ``LogicHead`` (~80K params): classifies constraint templates over TurnGraph pairs.
2. ``EditLocatorHead`` (~120K params): scores (file, symbol, edit_kind) candidates.
3. ``VisionLayoutHead`` (~100K params): classifies document/image crop types.
4. ``AbstentionCalibratorHead`` (~40K params): calibrated commit vs loop vs abstain.
"""
from __future__ import annotations

import torch
import torch.nn as nn

LOGIC_TEMPLATES = ("all_different", "eq", "neq", "lt", "gt", "implies")
EDIT_KINDS = ("modify_body", "add_guard", "fix_signature", "add_test", "skip")
LAYOUT_CLASSES = ("table", "chart", "formula", "handwriting", "diagram", "prose")
ABSTAIN_ACTIONS = ("commit", "loop_again", "abstain")


class _MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LogicHead(nn.Module):
    """~80K-param constraint-template classifier for ``logic_organ``."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 224, len(LOGIC_TEMPLATES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class EditLocatorHead(nn.Module):
    """~120K-param edit-kind and localization scorer for ``coding_move``."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 288, len(EDIT_KINDS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class VisionLayoutHead(nn.Module):
    """~100K-param region layout router for visual/OCR organs."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 256, len(LAYOUT_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class AbstentionCalibratorHead(nn.Module):
    """~40K-param calibrated commit / loop_again / abstain head."""

    def __init__(self, in_dim: int = 128) -> None:
        super().__init__()
        self.mlp = _MLPHead(in_dim, 160, len(ABSTAIN_ACTIONS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
