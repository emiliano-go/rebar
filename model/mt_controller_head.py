"""Small controller organelles over the frozen encoder.

The existing FunctionPlannerHead supplies the schema-conditioned method/call
selector and pointer/value argument binder.  This wrapper adds the two
turn-level organelles the chainable controller needs: user-act classification
and a calibrated uncertainty flag for need-slot/need-method routing.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model.function_planner import (
    FunctionPlannerConfig, FunctionPlannerHead, _masked_mean)

ACT_LABELS = (
    "request", "confirm", "statement", "need_info", "correction", "cancel",
)
ACT_INDEX = {label: i for i, label in enumerate(ACT_LABELS)}


class MTControllerHead(nn.Module):
    def __init__(self, cfg: FunctionPlannerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FunctionPlannerConfig()
        self.planner = FunctionPlannerHead(self.cfg)
        c = self.cfg
        self.aux_proj = nn.Linear(c.enc_dim, c.hidden)
        self.act_head = nn.Linear(c.hidden, len(ACT_LABELS))
        self.uncertainty_head = nn.Linear(c.hidden, 1)

    def forward(self, enc_hidden: torch.Tensor, query_mask: torch.Tensor,
                tool_mask: torch.Tensor, param_token_mask: torch.Tensor,
                param_type: torch.Tensor, param_required: torch.Tensor,
                **kwargs) -> dict[str, torch.Tensor]:
        out = self.planner(
            enc_hidden=enc_hidden, query_mask=query_mask,
            tool_mask=tool_mask, param_token_mask=param_token_mask,
            param_type=param_type, param_required=param_required, **kwargs)
        q = _masked_mean(enc_hidden, query_mask)
        qh = self.aux_proj(q)
        out["act_logits"] = self.act_head(qh)
        out["uncertainty_logit"] = self.uncertainty_head(qh).squeeze(-1)
        return out
