"""4-Head Discriminative Core initialized from Apache-2.0 `answerdotai/ModernBERT-base`
(149M params, pretrained on 2T tokens of English + code, RoPE, 8K context).

Trains all 4 non-generative heads jointly on local RTX 3070 (8 GB VRAM) using
bf16 AMP + gradient checkpointing + cosine warmup, evaluates heldout accuracy
on SQuAD v2 / SNLI / Rerank / Tool, and fits hard-negative abstain calibration.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from model.discriminative_core import cq_quantize_tensor
from training.train_discriminative_core import (
    load_distill_jsonl,
    nli_loss,
    rerank_loss,
    span_and_abstain_loss,
)


def _enable_cq_qat_modernbert(encoder: nn.Module, cq_bits: int) -> int:
    """Wrap ModernBERT attention & MLP Linear layers with straight-through Cactus CQ QAT."""
    wrapped = 0
    for layer in getattr(encoder, "layers", []):
        for mod in (
            getattr(layer.attn, "Wqkv", None),
            getattr(layer.attn, "Wo", None),
            getattr(layer.mlp, "Wi", None),
            getattr(layer.mlp, "Wo", None),
        ):
            if isinstance(mod, nn.Linear):
                orig_forward = mod.forward
                def _make_fwd(m=mod, bits=cq_bits):
                    def _fwd(x):
                        return F.linear(x, cq_quantize_tensor(m.weight, bits=bits), m.bias)
                    return _fwd
                mod.forward = _make_fwd()
                wrapped += 1
    return wrapped


class ModernBert4Head(nn.Module):
    def __init__(self, model_name: str = "answerdotai/ModernBERT-base", grad_ckpt: bool = True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name, attn_implementation="sdpa", use_kernels=False
        )
        if grad_ckpt and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        d = self.encoder.config.hidden_size
        self.d_model = d

        self.pool_gate = nn.Linear(d, 1, bias=False)
        self.rerank_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.span_start_end = nn.Linear(d, 2)
        self.span_answerable = nn.Linear(d, 1)
        self.tool_proj = nn.Linear(d, d, bias=False)
        self.tool_logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.nli_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 3))

        self.register_buffer("nli_temperature", torch.tensor(1.0))
        self.register_buffer("abstain_temperature", torch.tensor(1.0))
        self.register_buffer("abstain_threshold", torch.tensor(0.5))

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        gate = self.pool_gate(h).squeeze(-1).masked_fill(~attention_mask.bool(), -1e9)
        w = F.softmax(gate.float(), dim=-1).to(h.dtype).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        return h, pooled

    def forward_rerank(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, pooled = self.encode(input_ids, attention_mask)
        return self.rerank_head(pooled).squeeze(-1)

    def forward_span(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        h, pooled = self.encode(input_ids, attention_mask)
        se = self.span_start_end(h)
        mask = ~attention_mask.bool()
        s = se[..., 0].masked_fill(mask, -1e9)
        e = se[..., 1].masked_fill(mask, -1e9)
        ans = self.span_answerable(pooled).squeeze(-1)
        return {"start_logits": s, "end_logits": e, "answerable_logit": ans}

    def encode_for_tool(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, pooled = self.encode(input_ids, attention_mask)
        return F.normalize(self.tool_proj(pooled).float(), p=2, dim=-1)

    def score_tools(self, q_emb: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        return self.tool_logit_scale.exp().clamp(max=50.0) * (q_emb @ t_emb.T)

    def forward_nli(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, pooled = self.encode(input_ids, attention_mask)
        return self.nli_head(pooled)


def _collate_span_hf(rows: List[dict], tok, max_len: int, device: torch.device) -> dict:
    enc = tok(
        [r["query"] for r in rows],
        [r["context"] for r in rows],
        return_tensors="pt",
        padding=True,
        truncation="only_second",
        max_length=max_len,
        return_offsets_mapping=True,
    )
    offsets = enc.pop("offset_mapping")
    starts, ends, ans = [], [], []
    for i, r in enumerate(rows):
        is_a = int(r["is_answerable"])
        if not is_a:
            starts.append(0); ends.append(0); ans.append(0)
            continue
        c0, c1 = int(r["char_start"]), int(r["char_end"])
        seq_ids = enc.sequence_ids(i)
        ts, te = -1, -1
        for tidx, sid in enumerate(seq_ids):
            if sid != 1:
                continue
            os0, os1 = int(offsets[i, tidx, 0]), int(offsets[i, tidx, 1])
            if os1 <= os0:
                continue
            if ts < 0 and os1 > c0:
                ts = tidx
            if os0 < c1:
                te = tidx
        if ts < 0 or te < ts:
            starts.append(0); ends.append(0); ans.append(0)
        else:
            starts.append(ts); ends.append(te); ans.append(1)
    return {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "start_pos": torch.tensor(starts, dtype=torch.long, device=device),
        "end_pos": torch.tensor(ends, dtype=torch.long, device=device),
        "is_answerable": torch.tensor(ans, dtype=torch.long, device=device),
    }


def _collate_pair_hf(a: List[str], b: List[str], tok, max_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    enc = tok(a, b, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


@torch.no_grad()
def _calibrate_abstain(model: ModernBert4Head, logits: torch.Tensor, y: torch.Tensor, min_prec_none: float = 0.90):
    logits = logits.float().cpu()
    y = y.float().cpu()
    best_t, best_nll = 1.0, float("inf")
    for k in range(25, 401, 5):
        t = k / 100.0
        nll = float(F.binary_cross_entropy_with_logits(logits / t, y).item())
        if nll < best_nll:
            best_nll, best_t = nll, t
    probs = torch.sigmoid(logits / best_t)
    unans_true, ans_true = (y < 0.5), (y >= 0.5)
    n_ans = max(1, int(ans_true.sum().item()))
    best_tau, best_rec, best_pn = 0.5, -1.0, 0.0
    fb_tau, fb_pn, fb_rec = 0.5, -1.0, 0.0
    for k in range(5, 96, 2):
        tau = k / 100.0
        pred_ab = probs < tau
        n_ab = int(pred_ab.sum().item())
        pn = 1.0 if n_ab == 0 else float((pred_ab & unans_true).sum().item()) / n_ab
        rec = float(((~pred_ab) & ans_true).sum().item()) / n_ans
        if pn > fb_pn:
            fb_pn, fb_rec, fb_tau = pn, rec, tau
        if pn >= min_prec_none and rec > best_rec:
            best_rec, best_pn, best_tau = rec, pn, tau
    if best_rec < 0:
        best_tau, best_pn, best_rec = fb_tau, fb_pn, fb_rec
    model.abstain_temperature.fill_(best_t)
    model.abstain_threshold.fill_(best_tau)
    return best_t, best_tau, best_pn, best_rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="answerdotai/ModernBERT-base")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--cq-bits", type=int, default=0, choices=[0, 2, 3, 4])
    ap.add_argument("--train-jsonl", type=Path, default=Path("data/open_real_80k/train.jsonl"))
    ap.add_argument("--val-jsonl", type=Path, default=Path("data/open_real_80k/val.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("models/modernbert_4head"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = ModernBert4Head(args.backbone, grad_ckpt=True).to(device)
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        sd = torch.load(args.resume_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=True)
        print(f"[modernbert_4head] resumed weights from {args.resume_ckpt}", flush=True)
    if args.cq_bits > 0:
        n_wrap = _enable_cq_qat_modernbert(model.encoder, args.cq_bits)
        print(f"[modernbert_4head] enabled Cactus CQ{args.cq_bits} QAT on {n_wrap} encoder linear layers", flush=True)
    n_params = sum(p.numel() for p in model.parameters())

    train_b = load_distill_jsonl(args.train_jsonl)
    val_b = load_distill_jsonl(args.val_jsonl)

    steps_per_epoch = min(len(v) for v in train_b.values() if v) // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, int(0.08 * total_steps))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warmup if st < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, total_steps - warmup))),
    )

    print(f"[modernbert_4head] backbone={args.backbone} params={n_params:,} device={device} bf16={use_bf16} epochs={args.epochs} steps/epoch={steps_per_epoch}", flush=True)

    for ep in range(args.epochs):
        for k in train_b:
            rng.shuffle(train_b[k])
        model.train()
        for s in range(steps_per_epoch):
            sl = slice(s * args.batch_size, (s + 1) * args.batch_size)
            opt.zero_grad(set_to_none=True)

            rr_rows = train_b["rerank"][sl]
            sp_rows = train_b["span"][sl]
            nli_rows = train_b["nli"][sl]
            tool_rows = train_b["tool"][sl] if train_b["tool"] else []

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                # 1. Rerank
                ids, m = _collate_pair_hf([r["query"] for r in rr_rows], [r["text"] for r in rr_rows], tok, args.max_seq_len, device)
                t_sc = torch.tensor([float(r["teacher_score"]) for r in rr_rows], device=device) if all("teacher_score" in r for r in rr_rows) else None
                l_rr = rerank_loss(model.forward_rerank(ids, m).float(), torch.tensor([int(r["label"]) for r in rr_rows], device=device), t_sc)

                # 2. Span + Abstain
                sb = _collate_span_hf(sp_rows, tok, args.max_seq_len, device)
                sp_out = model.forward_span(sb["input_ids"], sb["attention_mask"])
                l_sp, l_ans = span_and_abstain_loss(
                    {k: v.float() for k, v in sp_out.items()}, sb["start_pos"], sb["end_pos"], sb["is_answerable"]
                )

                # 3. NLI
                ids, m = _collate_pair_hf([r["evidence"] for r in nli_rows], [r["claim"] for r in nli_rows], tok, args.max_seq_len, device)
                t_lg = torch.tensor([r["teacher_logits"] for r in nli_rows], device=device) if all("teacher_logits" in r for r in nli_rows) else None
                l_nli = nli_loss(model.forward_nli(ids, m).float(), torch.tensor([int(r["label"]) for r in nli_rows], device=device), t_lg)

                # 4. Tool
                l_tool = torch.tensor(0.0, device=device)
                if tool_rows:
                    q_enc = tok([r["query"] for r in tool_rows], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
                    t_enc = tok(tool_rows[0]["tool_descriptions"], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
                    q_e = model.encode_for_tool(q_enc["input_ids"], q_enc["attention_mask"])
                    t_e = model.encode_for_tool(t_enc["input_ids"], t_enc["attention_mask"])
                    l_tool = F.cross_entropy(model.score_tools(q_e, t_e), torch.tensor([int(r["target_tool_idx"]) for r in tool_rows], device=device))

                loss = l_rr + l_sp + l_ans + l_nli + l_tool

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if s == 0 or (s + 1) % 50 == 0 or (s + 1) == steps_per_epoch:
                print(
                    f"  ep {ep+1}/{args.epochs} step {s+1}/{steps_per_epoch} lr={sched.get_last_lr()[0]:.2e} "
                    f"total={loss.item():.4f} rr={l_rr.item():.3f} span={l_sp.item():.3f} ans={l_ans.item():.3f} nli={l_nli.item():.3f} tool={l_tool.item():.3f}",
                    flush=True,
                )

    # Heldout evaluation + calibration
    model.eval()
    ev = {}
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        # Span + Abstain
        sp_logits, sp_y = [], []
        em_h, em_t = 0, 0
        for i in range(0, len(val_b["span"]), args.batch_size):
            sb = _collate_span_hf(val_b["span"][i:i+args.batch_size], tok, args.max_seq_len, device)
            out = model.forward_span(sb["input_ids"], sb["attention_mask"])
            sp_logits.append(out["answerable_logit"].float().cpu())
            sp_y.append(sb["is_answerable"].cpu())
            am = sb["is_answerable"].bool()
            if am.any():
                ps = out["start_logits"][am].argmax(-1)
                pe = out["end_logits"][am].argmax(-1)
                em_h += int(((ps == sb["start_pos"][am]) & (pe == sb["end_pos"][am])).sum().item())
                em_t += int(am.sum().item())
        t_ab, tau, pn, rec = _calibrate_abstain(model, torch.cat(sp_logits), torch.cat(sp_y), 0.90)
        ev["span_em"] = em_h / max(1, em_t)

        # NLI
        nh, nt = 0, 0
        for i in range(0, len(val_b["nli"]), args.batch_size):
            chunk = val_b["nli"][i:i+args.batch_size]
            ids, m = _collate_pair_hf([r["evidence"] for r in chunk], [r["claim"] for r in chunk], tok, args.max_seq_len, device)
            pred = model.forward_nli(ids, m).argmax(-1).cpu()
            y = torch.tensor([int(r["label"]) for r in chunk])
            nh += int((pred == y).sum().item()); nt += len(chunk)
        ev["nli_acc"] = nh / max(1, nt)

        # Rerank
        rh, rt = 0, 0
        for i in range(0, len(val_b["rerank"]), args.batch_size):
            chunk = val_b["rerank"][i:i+args.batch_size]
            ids, m = _collate_pair_hf([r["query"] for r in chunk], [r["text"] for r in chunk], tok, args.max_seq_len, device)
            pred = (model.forward_rerank(ids, m) > 0.0).long().cpu()
            y = torch.tensor([int(r["label"]) for r in chunk])
            rh += int((pred == y).sum().item()); rt += len(chunk)
        ev["rerank_acc"] = rh / max(1, rt)

        # Tool
        if val_b["tool"]:
            th, tt = 0, 0
            for i in range(0, len(val_b["tool"]), args.batch_size):
                chunk = val_b["tool"][i:i+args.batch_size]
                q_enc = tok([r["query"] for r in chunk], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
                t_enc = tok(chunk[0]["tool_descriptions"], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
                pred = model.score_tools(model.encode_for_tool(q_enc["input_ids"], q_enc["attention_mask"]),
                                         model.encode_for_tool(t_enc["input_ids"], t_enc["attention_mask"])).argmax(-1).cpu()
                y = torch.tensor([int(r["target_tool_idx"]) for r in chunk])
                th += int((pred == y).sum().item()); tt += len(chunk)
            ev["tool_top1"] = th / max(1, tt)

    ckpt_path = args.out_dir / "modernbert_4head.pt"
    torch.save(model.state_dict(), ckpt_path)
    report = {
        "backbone": args.backbone,
        "params": n_params,
        "eval": ev,
        "calibration": {"abstain_temperature": t_ab, "abstain_threshold": tau, "precision_none": pn, "recall_answerable": rec},
        "checkpoint": str(ckpt_path),
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
