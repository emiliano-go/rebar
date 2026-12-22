"""Opt-in `songe` Sleep-Cycle Personal Head Trainer for `ModernBert4Head`.

Inspired by *"Language Models Need Sleep"* (Behrouz et al., Oct 2026) and Rebar's
Songe loop (`docs/start-here/songe-loop.md`):

1. **Secret Scrubbing (Hard Privacy Boundary):** Deterministically drops any
   personal capture/repair/training row containing credential-shaped text
   (API keys, Bearer tokens, private keys, passwords, JWTs, SSNs) before any
   tensor is constructed. Rows are dropped, never redacted.
2. **NREM Consolidation (Zero Catastrophic Forgetting):** Loads `ModernBert4Head`,
   freezes 100% of `model.encoder` parameters (`requires_grad = False`, eval
   mode), and updates only `pool_gate` + the 4 lightweight discriminative heads
   (`rerank_head`, `span_start_end`, `span_answerable`, `tool_proj`,
   `tool_logit_scale`, `nli_head`).
3. **REM Rehearsal Mixing:** Mixes scrubbed personal moments with a fixed
   general anchor rehearsal slice (SQuAD / SNLI / Rerank / Tool) so shared
   `pool_gate` and heads never drift on general tasks.
4. **Dual-Veto Promotion Gate (`decide_promotion`):**
   - Gate 1 (`moments`): requires `>= 5` measurable personal moments AND
     strictly more wins than losses (`wins > losses`).
   - Gate 2 (`battery`): zero drop beyond epsilon (`<= 0.005`) across
     `rerank_acc`, `nli_acc`, and `precision_none` on the fixed anchor battery.
   - If both pass -> writes a new promoted checkpoint (plus optional `.rbcq`
     export) and atomically updates `<out_dir>/active_core.json`, keeping the
     previous pointer for instant `rollback(out_dir)`.
   - If either vetoes -> refuses promotion with the exact named veto reason
     (`insufficient_moments`, `moments_regression`, `battery_regression`) and
     leaves `<out_dir>/active_core.json` untouched.

CLI:
  python -m training.songe_sleep_cycle \\
      --personal-jsonl path/to/personal.jsonl \\
      --anchor-jsonl path/to/anchor.jsonl \\
      --out-dir models/songe_personal

  python -m training.songe_sleep_cycle --rollback --out-dir models/songe_personal
  python -m training.songe_sleep_cycle --status --out-dir models/songe_personal
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.train_discriminative_core import (
    load_distill_jsonl,
    nli_loss,
    rerank_loss,
    span_and_abstain_loss,
)
from training.train_modernbert_4head import (
    ModernBert4Head,
    _collate_pair_hf,
    _collate_span_hf,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_MOMENTS: int = 5
BATTERY_EPS: float = 0.005
BATTERY_METRICS: Tuple[str, ...] = ("rerank_acc", "nli_acc", "precision_none")
POINTER_FILENAME: str = "active_core.json"
VALID_TASKS: Tuple[str, ...] = ("rerank", "span", "nli", "tool")

DEFAULT_CKPT = Path("models/modernbert_4head/modernbert_4head.pt")
DEFAULT_LOCAL_BACKBONE = Path(".cache/modernbert-base")
DEFAULT_HF_BACKBONE = "answerdotai/ModernBERT-base"


# ---------------------------------------------------------------------------
# 1. Secret Scrubbing (Hard Privacy Boundary)
# ---------------------------------------------------------------------------

_BUILTIN_SECRET_KEYWORD_RE = re.compile(
    r"\b(password|passwd|pwd|passcode|pin code|pincode"
    r"|secret|token|api[ _-]?key|apikey|access[ _-]?key"
    r"|private[ _-]?key|credential|passphrase)\b"
    r"|\b(?:locker|door|gate|safe|alarm|access|entry|unlock"
    r"|vault|bank)\s+(?:code|pin)\b",
    re.IGNORECASE,
)

_BUILTIN_SECRET_SHAPES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("api_key_sk", re.compile(r"\bsk-[A-Za-z0-9_-]{12,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{12,}=*", re.IGNORECASE)),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)

_BUILTIN_SECRET_SHAPE_RE = re.compile(
    "|".join(f"(?:{pat.pattern})" for _, pat in _BUILTIN_SECRET_SHAPES)
)


def _core_secret_regexes() -> Tuple[Optional[re.Pattern[str]], Optional[re.Pattern[str]]]:
    try:
        from core_py.shared import SECRET_RE, SECRET_SHAPE_RE  # type: ignore

        return SECRET_RE, SECRET_SHAPE_RE
    except Exception:
        return None, None


def text_contains_secret(text: str) -> bool:
    """Return True if `text` matches any credential keyword or secret shape."""
    if not text:
        return False
    if _BUILTIN_SECRET_KEYWORD_RE.search(text) or _BUILTIN_SECRET_SHAPE_RE.search(text):
        return True
    core_kw, core_shape = _core_secret_regexes()
    if core_kw is not None and core_kw.search(text):
        return True
    if core_shape is not None and core_shape.search(text):
        return True
    return False


def contains_secret(obj: Any) -> bool:
    """Recursively check any JSON-like value (str/dict/list) for secrets."""
    if obj is None:
        return False
    if isinstance(obj, str):
        return text_contains_secret(obj)
    if isinstance(obj, dict):
        return any(contains_secret(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(contains_secret(v) for v in obj)
    return False


def scrub_personal_rows(rows: Sequence[dict]) -> Tuple[List[dict], int]:
    """Deterministically drop any row containing secret/credential patterns.

    Matches `songe-loop.md`'s hard privacy rule: credential-shaped rows are
    dropped outright rather than redacted so secrets can never become weights.
    """
    clean: List[dict] = []
    dropped = 0
    for row in rows:
        if not isinstance(row, dict) or contains_secret(row):
            dropped += 1
            continue
        clean.append(row)
    return clean, dropped


def load_scrubbed_jsonl(path: Path) -> Tuple[List[dict], int]:
    """Load JSONL rows from `path` and scrub all secret-containing rows."""
    raw_rows: List[dict] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw_rows.append(json.loads(line))
    return scrub_personal_rows(raw_rows)


# ---------------------------------------------------------------------------
# 2. NREM Consolidation (Freeze 100% of Encoder, Train Only 4 Heads + pool_gate)
# ---------------------------------------------------------------------------


def freeze_encoder_for_nrem(model: nn.Module) -> Dict[str, Any]:
    """Freeze 100% of `model.encoder` parameters; keep heads + `pool_gate` trainable.

    Returns parameter counts and the list of trainable parameter names.
    """
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        raise ValueError("Model must expose an `.encoder` submodule for NREM freezing")

    for p in encoder.parameters():
        p.requires_grad = False
    encoder.eval()

    encoder_param_ids = {id(p) for p in encoder.parameters()}
    frozen_params = 0
    trainable_params = 0
    trainable_names: List[str] = []

    for name, p in model.named_parameters():
        if id(p) in encoder_param_ids or name.startswith("encoder."):
            p.requires_grad = False
            frozen_params += p.numel()
        else:
            p.requires_grad = True
            trainable_params += p.numel()
            trainable_names.append(name)

    return {
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "total_params": frozen_params + trainable_params,
        "trainable_names": trainable_names,
    }


def trainable_head_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return trainable head parameters, asserting 0 encoder params require grad."""
    encoder = getattr(model, "encoder", None)
    if encoder is not None:
        for name, p in encoder.named_parameters():
            if p.requires_grad:
                raise RuntimeError(
                    f"NREM invariant violated: encoder parameter {name!r} has requires_grad=True"
                )
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable head parameters found after NREM freeze")
    return params


# ---------------------------------------------------------------------------
# 3. REM Rehearsal Mixing
# ---------------------------------------------------------------------------


def group_rows_by_task(rows: Sequence[dict]) -> Dict[str, List[dict]]:
    """Group task-tagged rows into `rerank`, `span`, `nli`, `tool` buckets."""
    buckets: Dict[str, List[dict]] = {t: [] for t in VALID_TASKS}
    for row in rows:
        task = row.get("task")
        if task in buckets:
            buckets[task].append(row)
    return buckets


def mix_rem_rehearsal(
    personal_rows: Sequence[dict],
    anchor_rows: Sequence[dict],
    anchor_ratio: float = 0.5,
    min_anchor_per_task: int = 4,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    """Mix personal moments with a general anchor rehearsal slice per task.

    - `anchor_ratio` in `[0.0, 1.0)` controls the target fraction of anchor
      rehearsal rows in tasks that have personal rows.
    - Tasks without personal rows still receive a small rehearsal slice of
      anchors (when `anchor_ratio > 0`) so shared `pool_gate` never drifts.
    """
    rng = random.Random(seed)
    p_buckets = group_rows_by_task(personal_rows)
    a_buckets = group_rows_by_task(anchor_rows)

    mixed: Dict[str, List[dict]] = {t: [] for t in VALID_TASKS}
    ratio = max(0.0, min(0.95, float(anchor_ratio)))

    for task in VALID_TASKS:
        p_list = list(p_buckets[task])
        a_list = list(a_buckets[task])
        rng.shuffle(a_list)

        if p_list:
            if ratio > 0.0 and a_list:
                n_anchor = int(round(len(p_list) * (ratio / max(1e-6, 1.0 - ratio))))
                n_anchor = max(min_anchor_per_task, n_anchor)
                rehearsal = a_list[: min(len(a_list), n_anchor)]
            else:
                rehearsal = []
            combined = p_list + rehearsal
            rng.shuffle(combined)
            mixed[task] = combined
        elif a_list and ratio > 0.0:
            rehearsal = a_list[: min(len(a_list), max(min_anchor_per_task, 8))]
            mixed[task] = rehearsal

    return mixed


# ---------------------------------------------------------------------------
# 4. NREM Sleep Training Loop
# ---------------------------------------------------------------------------


def _compute_batch_losses(
    model: nn.Module,
    batch_by_task: Dict[str, List[dict]],
    tok: Any,
    max_seq_len: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    losses: Dict[str, torch.Tensor] = {}

    rr_rows = batch_by_task.get("rerank") or []
    if rr_rows:
        ids, m = _collate_pair_hf(
            [r["query"] for r in rr_rows],
            [r["text"] for r in rr_rows],
            tok,
            max_seq_len,
            device,
        )
        t_sc = (
            torch.tensor([float(r["teacher_score"]) for r in rr_rows], device=device)
            if all("teacher_score" in r for r in rr_rows)
            else None
        )
        losses["rerank"] = rerank_loss(
            model.forward_rerank(ids, m).float(),
            torch.tensor([int(r["label"]) for r in rr_rows], device=device),
            t_sc,
        )

    sp_rows = batch_by_task.get("span") or []
    if sp_rows:
        sb = _collate_span_hf(sp_rows, tok, max_seq_len, device)
        sp_out = model.forward_span(sb["input_ids"], sb["attention_mask"])
        l_sp, l_ans = span_and_abstain_loss(
            {k: v.float() for k, v in sp_out.items()},
            sb["start_pos"],
            sb["end_pos"],
            sb["is_answerable"],
        )
        losses["span"] = l_sp
        losses["answerable"] = l_ans

    nli_rows = batch_by_task.get("nli") or []
    if nli_rows:
        ids, m = _collate_pair_hf(
            [r["evidence"] for r in nli_rows],
            [r["claim"] for r in nli_rows],
            tok,
            max_seq_len,
            device,
        )
        t_lg = (
            torch.tensor([r["teacher_logits"] for r in nli_rows], device=device)
            if all("teacher_logits" in r for r in nli_rows)
            else None
        )
        losses["nli"] = nli_loss(
            model.forward_nli(ids, m).float(),
            torch.tensor([int(r["label"]) for r in nli_rows], device=device),
            t_lg,
        )

    tool_rows = batch_by_task.get("tool") or []
    if tool_rows:
        q_enc = tok(
            [r["query"] for r in tool_rows],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=min(96, max_seq_len),
        ).to(device)
        t_enc = tok(
            tool_rows[0]["tool_descriptions"],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=min(96, max_seq_len),
        ).to(device)
        q_e = model.encode_for_tool(q_enc["input_ids"], q_enc["attention_mask"])
        t_e = model.encode_for_tool(t_enc["input_ids"], t_enc["attention_mask"])
        losses["tool"] = F.cross_entropy(
            model.score_tools(q_e, t_e),
            torch.tensor([int(r["target_tool_idx"]) for r in tool_rows], device=device),
        )

    return losses


def run_nrem_consolidation(
    model: nn.Module,
    mixed_buckets: Dict[str, List[dict]],
    tok: Any,
    *,
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    max_seq_len: int = 256,
    grad_clip: float = 1.0,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run NREM head-only consolidation with 100% frozen encoder."""
    if device is None:
        device = next(model.parameters()).device
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    freeze_info = freeze_encoder_for_nrem(model)
    head_params = trainable_head_parameters(model)
    opt = torch.optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)
    rng = random.Random(seed)

    active_tasks = [t for t in VALID_TASKS if mixed_buckets.get(t)]
    if not active_tasks:
        raise ValueError("Cannot run NREM consolidation on empty training buckets")

    max_len_task = max(len(mixed_buckets[t]) for t in active_tasks)
    steps_per_epoch = max(1, math.ceil(max_len_task / max(1, batch_size)))

    history: List[Dict[str, float]] = []
    for _ep in range(epochs):
        shuffled = {t: list(mixed_buckets[t]) for t in active_tasks}
        for t in active_tasks:
            rng.shuffle(shuffled[t])

        model.train()
        model.encoder.eval()  # Keep frozen encoder strictly in eval mode

        ep_loss = 0.0
        for step in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            batch_by_task: Dict[str, List[dict]] = {}
            for t in active_tasks:
                rows_t = shuffled[t]
                start = (step * batch_size) % len(rows_t)
                chunk = rows_t[start : start + batch_size]
                if len(chunk) < min(batch_size, len(rows_t)):
                    chunk = chunk + rows_t[: min(batch_size, len(rows_t)) - len(chunk)]
                batch_by_task[t] = chunk

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                losses = _compute_batch_losses(model, batch_by_task, tok, max_seq_len, device)
                total_loss = sum(losses.values())

            total_loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(head_params, grad_clip)
            opt.step()
            ep_loss += float(total_loss.detach().item())

        history.append({"epoch_avg_loss": ep_loss / steps_per_epoch})

    return {
        "freeze": freeze_info,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "history": history,
    }


# ---------------------------------------------------------------------------
# 5. Evaluation: Personal Moments + Fixed Anchor Battery
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_personal_moments(
    model: nn.Module,
    personal_rows: Sequence[dict],
    tok: Any,
    max_seq_len: int = 256,
    device: Optional[torch.device] = None,
) -> List[bool]:
    """Return per-moment boolean correctness for a model on scrubbed personal rows."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    results: List[bool] = []

    ab_temp = float(getattr(model, "abstain_temperature", torch.tensor(1.0)).item())
    ab_tau = float(getattr(model, "abstain_threshold", torch.tensor(0.5)).item())

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for row in personal_rows:
            task = row.get("task")
            if task == "rerank":
                ids, m = _collate_pair_hf([row["query"]], [row["text"]], tok, max_seq_len, device)
                pred = int((model.forward_rerank(ids, m).float() > 0.0).item())
                results.append(pred == int(row["label"]))
            elif task == "nli":
                ids, m = _collate_pair_hf([row["evidence"]], [row["claim"]], tok, max_seq_len, device)
                pred = int(model.forward_nli(ids, m).float().argmax(-1).item())
                results.append(pred == int(row["label"]))
            elif task == "span":
                sb = _collate_span_hf([row], tok, max_seq_len, device)
                out = model.forward_span(sb["input_ids"], sb["attention_mask"])
                prob_ans = float(torch.sigmoid(out["answerable_logit"].float() / max(1e-6, ab_temp)).item())
                pred_abstain = prob_ans < ab_tau
                is_ans = int(sb["is_answerable"].item())
                if is_ans == 0:
                    results.append(pred_abstain)
                else:
                    ps = int(out["start_logits"].argmax(-1).item())
                    pe = int(out["end_logits"].argmax(-1).item())
                    results.append(
                        (not pred_abstain)
                        and ps == int(sb["start_pos"].item())
                        and pe == int(sb["end_pos"].item())
                    )
            elif task == "tool":
                q_enc = tok(
                    [row["query"]],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=min(96, max_seq_len),
                ).to(device)
                t_enc = tok(
                    row["tool_descriptions"],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=min(96, max_seq_len),
                ).to(device)
                pred = int(
                    model.score_tools(
                        model.encode_for_tool(q_enc["input_ids"], q_enc["attention_mask"]),
                        model.encode_for_tool(t_enc["input_ids"], t_enc["attention_mask"]),
                    )
                    .argmax(-1)
                    .item()
                )
                results.append(pred == int(row["target_tool_idx"]))
    return results


def compare_moment_outcomes(
    incumbent_hits: Sequence[bool],
    candidate_hits: Sequence[bool],
) -> Dict[str, int]:
    """Compare per-moment correctness between incumbent and candidate."""
    if len(incumbent_hits) != len(candidate_hits):
        raise ValueError("Incumbent and candidate moment hit lists must have equal length")
    wins = 0
    losses = 0
    ties = 0
    for inc_ok, cand_ok in zip(incumbent_hits, candidate_hits):
        if cand_ok and not inc_ok:
            wins += 1
        elif inc_ok and not cand_ok:
            losses += 1
        else:
            ties += 1
    return {
        "measured": len(incumbent_hits),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


@torch.no_grad()
def evaluate_anchor_battery(
    model: nn.Module,
    anchor_buckets: Dict[str, List[dict]],
    tok: Any,
    *,
    batch_size: int = 12,
    max_seq_len: int = 256,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate fixed anchor battery metrics: `rerank_acc`, `nli_acc`, `precision_none`."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    metrics: Dict[str, float] = {}

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        # 1. Rerank accuracy
        rr_rows = anchor_buckets.get("rerank") or []
        if rr_rows:
            rh, rt = 0, 0
            for i in range(0, len(rr_rows), batch_size):
                chunk = rr_rows[i : i + batch_size]
                ids, m = _collate_pair_hf(
                    [r["query"] for r in chunk], [r["text"] for r in chunk], tok, max_seq_len, device
                )
                pred = (model.forward_rerank(ids, m).float() > 0.0).long().cpu()
                y = torch.tensor([int(r["label"]) for r in chunk])
                rh += int((pred == y).sum().item())
                rt += len(chunk)
            metrics["rerank_acc"] = rh / max(1, rt)

        # 2. NLI accuracy
        nli_rows = anchor_buckets.get("nli") or []
        if nli_rows:
            nh, nt = 0, 0
            for i in range(0, len(nli_rows), batch_size):
                chunk = nli_rows[i : i + batch_size]
                ids, m = _collate_pair_hf(
                    [r["evidence"] for r in chunk], [r["claim"] for r in chunk], tok, max_seq_len, device
                )
                pred = model.forward_nli(ids, m).float().argmax(-1).cpu()
                y = torch.tensor([int(r["label"]) for r in chunk])
                nh += int((pred == y).sum().item())
                nt += len(chunk)
            metrics["nli_acc"] = nh / max(1, nt)

        # 3. Span EM + precision_none (abstain precision on unanswerables)
        sp_rows = anchor_buckets.get("span") or []
        if sp_rows:
            sp_logits, sp_y = [], []
            em_h, em_t = 0, 0
            for i in range(0, len(sp_rows), batch_size):
                chunk = sp_rows[i : i + batch_size]
                sb = _collate_span_hf(chunk, tok, max_seq_len, device)
                out = model.forward_span(sb["input_ids"], sb["attention_mask"])
                sp_logits.append(out["answerable_logit"].float().cpu())
                sp_y.append(sb["is_answerable"].cpu())
                am = sb["is_answerable"].bool()
                if am.any():
                    ps = out["start_logits"][am].argmax(-1)
                    pe = out["end_logits"][am].argmax(-1)
                    em_h += int(((ps == sb["start_pos"][am]) & (pe == sb["end_pos"][am])).sum().item())
                    em_t += int(am.sum().item())

            logits_all = torch.cat(sp_logits)
            y_all = torch.cat(sp_y).float()
            ab_temp = max(1e-6, float(getattr(model, "abstain_temperature", torch.tensor(1.0)).item()))
            ab_tau = float(getattr(model, "abstain_threshold", torch.tensor(0.5)).item())
            probs = torch.sigmoid(logits_all / ab_temp)
            pred_ab = probs < ab_tau
            unans_true = y_all < 0.5
            ans_true = y_all >= 0.5
            n_ab = int(pred_ab.sum().item())
            prec_none = 1.0 if n_ab == 0 else float((pred_ab & unans_true).sum().item()) / n_ab
            rec_ans = float(((~pred_ab) & ans_true).sum().item()) / max(1, int(ans_true.sum().item()))

            metrics["precision_none"] = prec_none
            metrics["recall_answerable"] = rec_ans
            metrics["span_em"] = em_h / max(1, em_t)

        # 4. Tool top-1 (informational)
        tool_rows = anchor_buckets.get("tool") or []
        if tool_rows:
            th, tt = 0, 0
            for i in range(0, len(tool_rows), batch_size):
                chunk = tool_rows[i : i + batch_size]
                q_enc = tok(
                    [r["query"] for r in chunk],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=min(96, max_seq_len),
                ).to(device)
                t_enc = tok(
                    chunk[0]["tool_descriptions"],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=min(96, max_seq_len),
                ).to(device)
                pred = (
                    model.score_tools(
                        model.encode_for_tool(q_enc["input_ids"], q_enc["attention_mask"]),
                        model.encode_for_tool(t_enc["input_ids"], t_enc["attention_mask"]),
                    )
                    .argmax(-1)
                    .cpu()
                )
                y = torch.tensor([int(r["target_tool_idx"]) for r in chunk])
                th += int((pred == y).sum().item())
                tt += len(chunk)
            metrics["tool_top1"] = th / max(1, tt)

    return metrics


# ---------------------------------------------------------------------------
# 6. Dual-Veto Promotion Gate (`decide_promotion`)
# ---------------------------------------------------------------------------


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def decide_promotion(
    moments: Dict[str, Any],
    incumbent_battery: Dict[str, Any],
    candidate_battery: Dict[str, Any],
    *,
    min_moments: int = MIN_MOMENTS,
    battery_eps: float = BATTERY_EPS,
    battery_metrics: Sequence[str] = BATTERY_METRICS,
) -> Dict[str, Any]:
    """Dual-veto promotion gate for sleep-cycle personal head updates.

    Gate 1 (`moments`):
      - Requires `measured >= min_moments` (default 5); otherwise vetoes with
        `"insufficient_moments"`.
      - Requires `wins > losses`; otherwise vetoes with `"moments_regression"`.

    Gate 2 (`battery`):
      - For every metric in `battery_metrics` (`rerank_acc`, `nli_acc`,
        `precision_none`), requires `candidate >= incumbent - battery_eps`
        (default `0.005`); otherwise vetoes with `"battery_regression"`.
    """
    veto_reasons: List[str] = []
    why: List[str] = []

    measured = int(moments.get("measured") or 0)
    wins = int(moments.get("wins") or 0)
    losses = int(moments.get("losses") or 0)
    ties = int(moments.get("ties") if moments.get("ties") is not None else max(0, measured - wins - losses))

    # Gate 1: Personal moments
    if measured < min_moments:
        veto_reasons.append("insufficient_moments")
        why.append(f"moments: only {measured} measurable, {min_moments} required")
    elif wins <= losses:
        veto_reasons.append("moments_regression")
        why.append(f"moments: {wins} wins against {losses} losses (requires wins > losses)")
    else:
        why.append(f"moments: {wins} wins against {losses} losses ({measured} measured)")

    # Gate 2: Fixed anchor battery
    deltas: Dict[str, float] = {}
    battery_vetoed = False
    for key in battery_metrics:
        inc_v = _finite_float(incumbent_battery.get(key))
        cand_v = _finite_float(candidate_battery.get(key))
        if inc_v is None or cand_v is None:
            battery_vetoed = True
            why.append(f"{key}: missing or non-finite in battery report")
            continue
        delta = cand_v - inc_v
        deltas[key] = delta
        # Small 1e-12 slack avoids IEEE-754 false vetoes at exact boundary (e.g. 0.795 - 0.800)
        if inc_v - cand_v > battery_eps + 1e-12:
            battery_vetoed = True
            why.append(
                f"{key}: drops from {inc_v:.4f} to {cand_v:.4f} (delta={delta:+.4f}, eps={battery_eps:.4f})"
            )
        else:
            why.append(f"{key}: holds ({inc_v:.4f} -> {cand_v:.4f}, delta={delta:+.4f})")

    if battery_vetoed:
        veto_reasons.append("battery_regression")

    return {
        "promote": len(veto_reasons) == 0,
        "veto_reasons": veto_reasons,
        "veto_reason": veto_reasons[0] if veto_reasons else None,
        "why": why,
        "moments": {"measured": measured, "wins": wins, "losses": losses, "ties": ties},
        "battery_deltas": deltas,
    }


# ---------------------------------------------------------------------------
# 7. Atomic Pointer Promotion & Instant Rollback
# ---------------------------------------------------------------------------


def pointer_path(out_dir: Path) -> Path:
    return Path(out_dir) / POINTER_FILENAME


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_active_pointer(out_dir: Path) -> Dict[str, Any]:
    p = pointer_path(out_dir)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def promote_checkpoint(
    out_dir: Path,
    ckpt_path: Path,
    *,
    rbcq_path: Optional[Path] = None,
    default_previous: Optional[Path] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically point `<out_dir>/active_core.json` at `ckpt_path`, saving `previous`."""
    out_dir = Path(out_dir)
    ckpt_resolved = Path(ckpt_path).expanduser().resolve()
    if not ckpt_resolved.exists() or not ckpt_resolved.is_file():
        return {"ok": False, "reason": f"checkpoint does not exist: {ckpt_resolved}"}

    rbcq_str = ""
    if rbcq_path is not None:
        rbcq_resolved = Path(rbcq_path).expanduser().resolve()
        if not rbcq_resolved.exists() or not rbcq_resolved.is_file():
            return {"ok": False, "reason": f"rbcq file does not exist: {rbcq_resolved}"}
        rbcq_str = str(rbcq_resolved)

    cur = read_active_pointer(out_dir)
    current_ckpt = str(cur.get("ckpt") or "").strip()
    if current_ckpt == str(ckpt_resolved):
        # Idempotent promotion must not overwrite `previous` with itself.
        return {
            "ok": True,
            "unchanged": True,
            "ckpt": current_ckpt,
            "rbcq": str(cur.get("rbcq") or ""),
            "previous": str(cur.get("previous") or ""),
            "previous_rbcq": str(cur.get("previous_rbcq") or ""),
            "since": str(cur.get("since") or ""),
        }

    previous_ckpt = current_ckpt
    if not previous_ckpt and default_previous is not None:
        previous_ckpt = str(Path(default_previous).expanduser().resolve())
    previous_rbcq = str(cur.get("rbcq") or "").strip()

    payload: Dict[str, Any] = {
        "ckpt": str(ckpt_resolved),
        "rbcq": rbcq_str,
        "previous": previous_ckpt,
        "previous_rbcq": previous_rbcq,
        "since": _now_iso(),
    }
    if metadata:
        payload["metadata"] = metadata

    _atomic_write_json(pointer_path(out_dir), payload)
    return {"ok": True, **payload}


def rollback(out_dir: Path) -> Dict[str, Any]:
    """Atomically restore `<out_dir>/active_core.json` to the `previous` checkpoint."""
    out_dir = Path(out_dir)
    cur = read_active_pointer(out_dir)
    prev = str(cur.get("previous") or "").strip()
    current = str(cur.get("ckpt") or "").strip()
    if not prev:
        return {"ok": False, "reason": "no previous checkpoint recorded"}
    if prev == current:
        return {"ok": False, "reason": f"previous checkpoint is already active: {prev}"}
    if not Path(prev).exists():
        return {"ok": False, "reason": f"previous checkpoint does not exist: {prev}"}

    payload: Dict[str, Any] = {
        "ckpt": prev,
        "rbcq": str(cur.get("previous_rbcq") or "").strip(),
        "previous": current,
        "previous_rbcq": str(cur.get("rbcq") or "").strip(),
        "since": _now_iso(),
    }
    _atomic_write_json(pointer_path(out_dir), payload)
    return {"ok": True, **payload}


# ---------------------------------------------------------------------------
# 8. Full Opt-In Sleep-Cycle Orchestrator + CLI
# ---------------------------------------------------------------------------


def _resolve_backbone(backbone: Optional[str]) -> str:
    if backbone:
        return backbone
    if DEFAULT_LOCAL_BACKBONE.exists():
        return str(DEFAULT_LOCAL_BACKBONE)
    return DEFAULT_HF_BACKBONE


def run_sleep_cycle(
    *,
    personal_jsonl: Path,
    anchor_jsonl: Path,
    out_dir: Path,
    ckpt: Path = DEFAULT_CKPT,
    backbone: Optional[str] = None,
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 3e-4,
    anchor_ratio: float = 0.5,
    max_seq_len: int = 256,
    min_moments: int = MIN_MOMENTS,
    battery_eps: float = BATTERY_EPS,
    export_rbcq: bool = False,
    body_bits: int = 3,
    emb_bits: int = 4,
    seed: int = 42,
    model: Optional[nn.Module] = None,
    tok: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Execute one full opt-in `songe` sleep cycle with dual-veto promotion."""
    torch.manual_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Scrub personal rows & load anchor battery
    personal_rows, personal_dropped = load_scrubbed_jsonl(personal_jsonl)
    anchor_rows_raw, anchor_dropped = load_scrubbed_jsonl(anchor_jsonl)
    anchor_buckets = group_rows_by_task(anchor_rows_raw)

    # 2. Load model + tokenizer if not injected
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved_backbone = _resolve_backbone(backbone)
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(resolved_backbone)

    if model is None:
        model = ModernBert4Head(resolved_backbone, grad_ckpt=False).to(device)
        active = read_active_pointer(out_dir)
        load_ckpt = Path(active["ckpt"]) if active.get("ckpt") and Path(active["ckpt"]).exists() else Path(ckpt)
        if load_ckpt.exists():
            sd = torch.load(load_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(sd, strict=True)
        base_ckpt = load_ckpt
    else:
        model = model.to(device)
        base_ckpt = Path(ckpt)

    # 3. Evaluate incumbent on personal moments & fixed anchor battery
    incumbent_hits = score_personal_moments(model, personal_rows, tok, max_seq_len=max_seq_len, device=device)
    incumbent_battery = evaluate_anchor_battery(
        model, anchor_buckets, tok, batch_size=batch_size, max_seq_len=max_seq_len, device=device
    )

    # 4. REM rehearsal mixing + NREM head-only consolidation
    mixed_buckets = mix_rem_rehearsal(
        personal_rows, anchor_rows_raw, anchor_ratio=anchor_ratio, seed=seed
    )
    train_summary = run_nrem_consolidation(
        model,
        mixed_buckets,
        tok,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_seq_len=max_seq_len,
        seed=seed,
        device=device,
    )

    # 5. Evaluate candidate on personal moments & fixed anchor battery
    candidate_hits = score_personal_moments(model, personal_rows, tok, max_seq_len=max_seq_len, device=device)
    moments_report = compare_moment_outcomes(incumbent_hits, candidate_hits)
    candidate_battery = evaluate_anchor_battery(
        model, anchor_buckets, tok, batch_size=batch_size, max_seq_len=max_seq_len, device=device
    )

    # 6. Dual-veto promotion gate
    decision = decide_promotion(
        moments_report,
        incumbent_battery,
        candidate_battery,
        min_moments=min_moments,
        battery_eps=battery_eps,
    )

    promotion_result: Optional[Dict[str, Any]] = None
    promoted_ckpt_path: Optional[Path] = None
    promoted_rbcq_path: Optional[Path] = None

    if decision["promote"]:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        promoted_ckpt_path = out_dir / f"sleep_core_{stamp}.pt"
        torch.save(model.state_dict(), promoted_ckpt_path)

        if export_rbcq:
            from training.export_modernbert_cq import export_modernbert_rbcq

            promoted_rbcq_path = out_dir / f"sleep_core_{stamp}_cq{body_bits}.rbcq"
            export_modernbert_rbcq(
                model.cpu(), promoted_rbcq_path, body_bits=body_bits, emb_bits=emb_bits
            )
            model.to(device)

        promotion_result = promote_checkpoint(
            out_dir,
            promoted_ckpt_path,
            rbcq_path=promoted_rbcq_path,
            default_previous=base_ckpt if base_ckpt.exists() else None,
            metadata={
                "moments": moments_report,
                "candidate_battery": candidate_battery,
            },
        )

    report: Dict[str, Any] = {
        "scrubbed": {
            "personal_kept": len(personal_rows),
            "personal_dropped": personal_dropped,
            "anchor_kept": len(anchor_rows_raw),
            "anchor_dropped": anchor_dropped,
        },
        "nrem": {
            "frozen_params": train_summary["freeze"]["frozen_params"],
            "trainable_params": train_summary["freeze"]["trainable_params"],
            "epochs": train_summary["epochs"],
            "steps_per_epoch": train_summary["steps_per_epoch"],
            "history": train_summary["history"],
        },
        "moments": moments_report,
        "incumbent_battery": incumbent_battery,
        "candidate_battery": candidate_battery,
        "decision": decision,
        "promotion": promotion_result,
    }
    _atomic_write_json(out_dir / "last_sleep_report.json", report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Opt-in songe Sleep-Cycle Personal Head Trainer (NREM + REM + Dual-Veto Gate)."
    )
    ap.add_argument("--personal-jsonl", type=Path, default=None, help="Personal songe JSONL file")
    ap.add_argument("--anchor-jsonl", type=Path, default=None, help="Fixed general anchor rehearsal/eval JSONL")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and active_core.json")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="Base ModernBert4Head checkpoint")
    ap.add_argument("--backbone", type=str, default=None, help="HF model name or local cache dir")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anchor-ratio", type=float, default=0.5)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--min-moments", type=int, default=MIN_MOMENTS)
    ap.add_argument("--battery-eps", type=float, default=BATTERY_EPS)
    ap.add_argument("--export-rbcq", action="store_true", help="Also export promoted checkpoint to .rbcq")
    ap.add_argument("--body-bits", type=int, default=3, choices=[2, 3, 4])
    ap.add_argument("--emb-bits", type=int, default=4, choices=[2, 3, 4])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rollback", action="store_true", help="Roll back active_core.json to previous checkpoint")
    ap.add_argument("--status", action="store_true", help="Print current active_core.json pointer status")
    args = ap.parse_args(argv)

    if args.status:
        print(json.dumps({"pointer": str(pointer_path(args.out_dir)), "state": read_active_pointer(args.out_dir)}, indent=2))
        return 0

    if args.rollback:
        res = rollback(args.out_dir)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.personal_jsonl is None or args.anchor_jsonl is None:
        ap.error("--personal-jsonl and --anchor-jsonl are required unless --rollback or --status is passed")

    report = run_sleep_cycle(
        personal_jsonl=args.personal_jsonl,
        anchor_jsonl=args.anchor_jsonl,
        out_dir=args.out_dir,
        ckpt=args.ckpt,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        anchor_ratio=args.anchor_ratio,
        max_seq_len=args.max_seq_len,
        min_moments=args.min_moments,
        battery_eps=args.battery_eps,
        export_rbcq=args.export_rbcq,
        body_bits=args.body_bits,
        emb_bits=args.emb_bits,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
