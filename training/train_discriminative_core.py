"""Multi-task training, 35B-teacher distillation, and hard-negative calibration
for `model.discriminative_core.DiscriminativeCore`.

Key design choices:
- Trains all 4 non-generative heads jointly (rerank, extractive span pointer,
  description-conditioned tool matching, NLI/grounding verification).
- Supports optional offline teacher soft targets (`teacher_score`,
  `teacher_logits`) so a 35B+ model can distill discriminative supervision into
  a 50M-110M CQ-quantized encoder.
- Enforces post-hoc temperature scaling and threshold calibration on heldout
  hard negatives with a configurable `precision_none` floor (default 0.90).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.discriminative_core import DiscriminativeCore, DiscriminativeCoreConfig


@dataclass
class TaskWeights:
    rerank: float = 1.0
    span: float = 1.0
    answerable: float = 1.0
    tool: float = 1.0
    nli: float = 1.0
    distill_alpha: float = 0.5  # weight on teacher soft target when provided
    distill_temp: float = 2.0


def rerank_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_scores: Optional[torch.Tensor] = None,
    distill_alpha: float = 0.5,
) -> torch.Tensor:
    """BCE loss on binary relevance + optional MSE distillation to teacher scores."""
    hard = F.binary_cross_entropy_with_logits(logits, labels.float())
    if teacher_scores is None:
        return hard
    soft = F.mse_loss(torch.sigmoid(logits), torch.sigmoid(teacher_scores.float()))
    return (1.0 - distill_alpha) * hard + distill_alpha * soft


def span_and_abstain_loss(
    out: Dict[str, torch.Tensor],
    start_pos: torch.Tensor,
    end_pos: torch.Tensor,
    is_answerable: torch.Tensor,
    hard_neg_weight: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(span_ce_loss, answerable_bce_loss)`.

    Span CE is masked strictly to answerable examples so unanswerable hard
    negatives never corrupt boundary pointers, while answerable BCE upweights
    hard negatives to drive high precision-none.
    """
    ans_mask = is_answerable.bool()
    if ans_mask.any():
        ce_start = F.cross_entropy(out["start_logits"][ans_mask], start_pos[ans_mask])
        ce_end = F.cross_entropy(out["end_logits"][ans_mask], end_pos[ans_mask])
        span_ce = 0.5 * (ce_start + ce_end)
    else:
        span_ce = out["start_logits"].sum() * 0.0

    weights = torch.where(ans_mask, torch.ones_like(is_answerable, dtype=torch.float32), torch.full_like(is_answerable, hard_neg_weight, dtype=torch.float32))
    ans_bce = F.binary_cross_entropy_with_logits(
        out["answerable_logit"], is_answerable.float(), weight=weights
    )
    return span_ce, ans_bce


def tool_contrastive_loss(
    query_embs: torch.Tensor,
    tool_embs: torch.Tensor,
    target_tool_idx: torch.Tensor,
    model: DiscriminativeCore,
    teacher_logits: Optional[torch.Tensor] = None,
    distill_alpha: float = 0.5,
    distill_temp: float = 2.0,
) -> torch.Tensor:
    """Description-conditioned tool routing loss with optional teacher KL."""
    logits = model.score_tools(query_embs, tool_embs)
    hard = F.cross_entropy(logits, target_tool_idx)
    if teacher_logits is None:
        return hard
    t = distill_temp
    kl = F.kl_div(
        F.log_softmax(logits / t, dim=-1),
        F.softmax(teacher_logits / t, dim=-1),
        reduction="batchmean",
    ) * (t * t)
    return (1.0 - distill_alpha) * hard + distill_alpha * kl


def nli_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor] = None,
    distill_alpha: float = 0.5,
    distill_temp: float = 2.0,
) -> torch.Tensor:
    """3-way NLI grounding loss (`0=entails, 1=contradicts, 2=insufficient`)."""
    hard = F.cross_entropy(logits, labels)
    if teacher_logits is None:
        return hard
    t = distill_temp
    kl = F.kl_div(
        F.log_softmax(logits / t, dim=-1),
        F.softmax(teacher_logits / t, dim=-1),
        reduction="batchmean",
    ) * (t * t)
    return (1.0 - distill_alpha) * hard + distill_alpha * kl


@dataclass
class CalibrationReport:
    abstain_temperature: float
    abstain_threshold: float
    precision_none: float
    recall_answerable: float
    nli_temperature: float
    nli_nll_before: float
    nli_nll_after: float


@torch.no_grad()
def fit_abstain_calibration(
    model: DiscriminativeCore,
    val_logits: torch.Tensor,
    val_is_answerable: torch.Tensor,
    min_precision_none: float = 0.90,
) -> Tuple[float, float, float, float]:
    """Fit `abstain_temperature` (NLL) and `abstain_threshold` (maximizing
    answerable recall subject to `precision_none >= min_precision_none`).

    Here `precision_none` = P(actually unanswerable | predicted abstain),
    matching Rebar's Laya/abstain gate semantics.
    """
    logits = val_logits.detach().float().cpu()
    y = val_is_answerable.detach().float().cpu()

    # 1. Grid-search temperature T in [0.25, 4.0] minimizing binary NLL.
    best_t = 1.0
    best_nll = float("inf")
    for k in range(25, 401, 5):
        t = k / 100.0
        nll = float(F.binary_cross_entropy_with_logits(logits / t, y).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t

    probs = torch.sigmoid(logits / best_t)
    # 2. Sweep threshold tau in [0.05, 0.95]: answer if prob >= tau else abstain.
    best_tau = 0.5
    best_recall = -1.0
    best_prec_none = 0.0

    # Fallback if no threshold meets min_precision_none: pick highest precision_none.
    fallback_tau = 0.5
    fallback_prec_none = -1.0
    fallback_recall = 0.0

    unans_true = (y < 0.5)
    ans_true = (y >= 0.5)
    n_ans = int(ans_true.sum().item())

    for k in range(5, 96, 2):
        tau = k / 100.0
        pred_abstain = probs < tau
        pred_answer = ~pred_abstain

        n_pred_abstain = int(pred_abstain.sum().item())
        if n_pred_abstain == 0:
            prec_none = 1.0
        else:
            prec_none = float((pred_abstain & unans_true).sum().item()) / n_pred_abstain

        recall_ans = float((pred_answer & ans_true).sum().item()) / max(1, n_ans)

        if prec_none > fallback_prec_none or (
            math.isclose(prec_none, fallback_prec_none) and recall_ans > fallback_recall
        ):
            fallback_prec_none = prec_none
            fallback_recall = recall_ans
            fallback_tau = tau

        if prec_none >= min_precision_none and recall_ans > best_recall:
            best_recall = recall_ans
            best_prec_none = prec_none
            best_tau = tau

    if best_recall < 0.0:
        best_tau = fallback_tau
        best_prec_none = fallback_prec_none
        best_recall = fallback_recall

    model.abstain_temperature.fill_(best_t)
    model.abstain_threshold.fill_(best_tau)
    return best_t, best_tau, best_prec_none, best_recall


@torch.no_grad()
def fit_nli_temperature(
    model: DiscriminativeCore,
    val_nli_logits: torch.Tensor,
    val_nli_labels: torch.Tensor,
) -> Tuple[float, float, float]:
    """Fit scalar temperature on heldout NLI logits to minimize NLL."""
    logits = val_nli_logits.detach().float().cpu()
    y = val_nli_labels.detach().long().cpu()
    nll_before = float(F.cross_entropy(logits, y).item())
    best_t = 1.0
    best_nll = nll_before
    for k in range(25, 401, 5):
        t = k / 100.0
        nll = float(F.cross_entropy(logits / t, y).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t
    model.nli_temperature.fill_(best_t)
    return best_t, nll_before, best_nll


def load_distill_jsonl(path: Path) -> Dict[str, List[dict]]:
    """Load unified multi-task JSONL records grouped by `task` field.

    Expected `task` values: `rerank`, `span`, `tool`, `nli`.
    """
    buckets: Dict[str, List[dict]] = {"rerank": [], "span": [], "tool": [], "nli": []}
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task = row.get("task")
            if task not in buckets:
                raise ValueError(f"{path}:{lineno}: unknown task {task!r}")
            buckets[task].append(row)
    return buckets


def train_multitask_step(
    model: DiscriminativeCore,
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, dict],
    weights: TaskWeights = TaskWeights(),
    grad_clip: float = 1.0,
    use_bf16: bool = False,
) -> Dict[str, float]:
    """Run one joint multi-task optimization step over any subset of the 4 heads."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: Dict[str, torch.Tensor] = {}

    device_type = next(model.parameters()).device.type
    amp_enabled = use_bf16 and device_type == "cuda"

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        if "rerank" in batch:
            b = batch["rerank"]
            logits = model.forward_rerank(b["input_ids"], b.get("attn_mask"))
            losses["rerank"] = weights.rerank * rerank_loss(
                logits.float(), b["labels"], b.get("teacher_scores"), weights.distill_alpha
            )

        if "span" in batch:
            b = batch["span"]
            out = model.forward_span(b["input_ids"], b.get("attn_mask"))
            s_ce, a_bce = span_and_abstain_loss(
                {
                    "start_logits": out["start_logits"].float(),
                    "end_logits": out["end_logits"].float(),
                    "answerable_logit": out["answerable_logit"].float(),
                },
                b["start_pos"],
                b["end_pos"],
                b["is_answerable"],
            )
            losses["span"] = weights.span * s_ce
            losses["answerable"] = weights.answerable * a_bce

        if "tool" in batch:
            b = batch["tool"]
            q_emb = model.encode_for_tool(b["query_ids"], b.get("query_mask"))
            t_emb = model.encode_for_tool(b["tool_ids"], b.get("tool_mask"))
            losses["tool"] = weights.tool * tool_contrastive_loss(
                q_emb.float(),
                t_emb.float(),
                b["target_tool_idx"],
                model,
                b.get("teacher_logits"),
                weights.distill_alpha,
                weights.distill_temp,
            )

        if "nli" in batch:
            b = batch["nli"]
            out = model.forward_nli(b["input_ids"], b.get("attn_mask"))
            losses["nli"] = weights.nli * nli_loss(
                out["logits"].float(),
                b["labels"],
                b.get("teacher_logits"),
                weights.distill_alpha,
                weights.distill_temp,
            )

    if not losses:
        raise ValueError("Empty multi-task batch")

    total = sum(losses.values())
    total.backward()
    if grad_clip > 0:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    metrics = {k: float(v.detach().item()) for k, v in losses.items()}
    metrics["total"] = float(total.detach().item())
    return metrics
