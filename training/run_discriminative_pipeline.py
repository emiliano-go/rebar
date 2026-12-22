"""End-to-end training, hard-negative calibration, and RBCQ1 export CLI for
`model.discriminative_core.DiscriminativeCore` (micro / 25M / 50M / 110M).

100% clean-room MIT/Apache-2.0 stack:
- Trains `ByteBpeTokenizer` over the corpus (or loads an existing one)
- Trains all 4 heads jointly with optional Cactus CQ-QAT (`--cq-bits 2|3|4`)
- Calibrates abstain threshold (`precision_none >= 0.90`) and NLI temperature
- Exports a compact `.rbcq` binary ready for `decoder-rs` (`CqCoreBackend`)

Example (RTX 3070 8 GB, 50M CQ2):
    python -m training.run_discriminative_pipeline \\
        --preset base_50m --cq-bits 2 --epochs 3 --batch-size 16 --bf16
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from model.discriminative_core import DiscriminativeCore, DiscriminativeCoreConfig
from model.discriminative_tokenizer import (
    ByteBpeTokenizer,
    CLAIM_ID,
    CLS_ID,
    CTX_ID,
    PAD_ID,
    Q_ID,
    SEP_ID,
    TOOL_ID,
)
from training.build_distill_corpus import generate_multitask_records, write_jsonl
from training.export_cq_core import export_discriminative_core_rbcq
from training.train_discriminative_core import (
    fit_abstain_calibration,
    fit_nli_temperature,
    load_distill_jsonl,
    train_multitask_step,
)


def _pad_batch(seqs: Sequence[Sequence[int]], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = len(s)
        ids[i, :n] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, :n] = True
    return ids, mask


def _char_to_token_span(
    offsets: Sequence[Tuple[int, int]],
    char_start: int,
    char_end: int,
) -> Tuple[int, int]:
    t_start = -1
    t_end = -1
    for i, (cs, ce) in enumerate(offsets):
        if cs < 0:
            continue
        if t_start < 0 and ce > char_start:
            t_start = i
        if cs < char_end:
            t_end = i
    if t_start < 0 or t_end < t_start:
        return 0, 0
    return t_start, t_end


def _collate_rerank(rows: List[dict], tok: ByteBpeTokenizer, max_len: int, device: torch.device) -> dict:
    seqs = [tok.encode_pair(r["query"], r["text"], Q_ID, CTX_ID, max_len)[0] for r in rows]
    ids, mask = _pad_batch(seqs, device)
    out = {
        "input_ids": ids,
        "attn_mask": mask,
        "labels": torch.tensor([int(r["label"]) for r in rows], dtype=torch.long, device=device),
    }
    if all("teacher_score" in r for r in rows):
        out["teacher_scores"] = torch.tensor([float(r["teacher_score"]) for r in rows], device=device)
    return out


def _collate_span(rows: List[dict], tok: ByteBpeTokenizer, max_len: int, device: torch.device) -> dict:
    seqs, starts, ends, ans = [], [], [], []
    for r in rows:
        ids, offsets, _ = tok.encode_pair(r["query"], r["context"], Q_ID, CTX_ID, max_len)
        seqs.append(ids)
        is_ans = int(r["is_answerable"])
        ans.append(is_ans)
        if is_ans:
            ts, te = _char_to_token_span(offsets, int(r["char_start"]), int(r["char_end"]))
            starts.append(ts)
            ends.append(te)
        else:
            starts.append(0)
            ends.append(0)
    ids_t, mask_t = _pad_batch(seqs, device)
    return {
        "input_ids": ids_t,
        "attn_mask": mask_t,
        "start_pos": torch.tensor(starts, dtype=torch.long, device=device),
        "end_pos": torch.tensor(ends, dtype=torch.long, device=device),
        "is_answerable": torch.tensor(ans, dtype=torch.long, device=device),
    }


def _collate_tool(rows: List[dict], tok: ByteBpeTokenizer, max_len: int, device: torch.device) -> dict:
    q_seqs = [[CLS_ID, Q_ID, *tok.encode_with_offsets(r["query"], max_len - 3)[0], SEP_ID] for r in rows]
    tool_descs = rows[0]["tool_descriptions"]
    t_seqs = [[CLS_ID, TOOL_ID, *tok.encode_with_offsets(d, max_len - 3)[0], SEP_ID] for d in tool_descs]
    q_ids, q_mask = _pad_batch(q_seqs, device)
    t_ids, t_mask = _pad_batch(t_seqs, device)
    return {
        "query_ids": q_ids,
        "query_mask": q_mask,
        "tool_ids": t_ids,
        "tool_mask": t_mask,
        "target_tool_idx": torch.tensor([int(r["target_tool_idx"]) for r in rows], dtype=torch.long, device=device),
    }


def _collate_nli(rows: List[dict], tok: ByteBpeTokenizer, max_len: int, device: torch.device) -> dict:
    seqs = [tok.encode_pair(r["evidence"], r["claim"], CTX_ID, CLAIM_ID, max_len)[0] for r in rows]
    ids, mask = _pad_batch(seqs, device)
    return {
        "input_ids": ids,
        "attn_mask": mask,
        "labels": torch.tensor([int(r["label"]) for r in rows], dtype=torch.long, device=device),
    }


def run_training(
    preset: str = "micro",
    cq_bits: int = 2,
    emb_bits: int = 4,
    train_jsonl: Path | None = None,
    val_jsonl: Path | None = None,
    out_dir: Path = Path("models/discriminative_core"),
    epochs: int = 3,
    batch_size: int = 8,
    max_seq_len: int = 256,
    lr: float = 3e-4,
    seed: int = 42,
    device_str: str = "auto",
) -> Dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    if train_jsonl is None or val_jsonl is None:
        train_jsonl = out_dir / "train.jsonl"
        val_jsonl = out_dir / "val.jsonl"
        write_jsonl(generate_multitask_records(120, seed=seed), train_jsonl)
        write_jsonl(generate_multitask_records(40, seed=seed + 1), val_jsonl)

    train_buckets = load_distill_jsonl(train_jsonl)
    val_buckets = load_distill_jsonl(val_jsonl)

    # Train clean-room BPE tokenizer on training texts
    cfg = DiscriminativeCoreConfig.preset(preset, cq_bits=cq_bits)
    all_texts: List[str] = []
    for r in train_buckets["rerank"]:
        all_texts.extend([r["query"], r["text"]])
    for r in train_buckets["span"]:
        all_texts.extend([r["query"], r["context"]])
    for r in train_buckets["tool"]:
        all_texts.append(r["query"])
        all_texts.extend(r["tool_descriptions"])
    for r in train_buckets["nli"]:
        all_texts.extend([r["evidence"], r["claim"]])

    tok = ByteBpeTokenizer.train(all_texts, vocab_size=cfg.vocab_size)
    cfg.vocab_size = max(cfg.vocab_size, tok.vocab_size)
    tok_path = out_dir / f"{preset}.bpe.json"
    tok.save(tok_path)

    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = DiscriminativeCore(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    steps_per_epoch = max(1, min(len(v) for v in train_buckets.values() if v) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + torch.cos(torch.tensor(prog * 3.1415926535)).item())

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    print(
        f"[discriminative_core] preset={preset} params={model.param_count():,} "
        f"cq_bits={cq_bits} device={device} bf16={use_bf16} epochs={epochs} steps/epoch={steps_per_epoch}",
        flush=True,
    )
    last_metrics: Dict[str, float] = {}
    for epoch in range(epochs):
        for k in train_buckets:
            rng.shuffle(train_buckets[k])
        for s in range(steps_per_epoch):
            sl = slice(s * batch_size, (s + 1) * batch_size)
            batch: Dict[str, dict] = {}
            if train_buckets["rerank"][sl]:
                batch["rerank"] = _collate_rerank(train_buckets["rerank"][sl], tok, max_seq_len, device)
            if train_buckets["span"][sl]:
                batch["span"] = _collate_span(train_buckets["span"][sl], tok, max_seq_len, device)
            if train_buckets["tool"][sl]:
                batch["tool"] = _collate_tool(train_buckets["tool"][sl], tok, max_seq_len, device)
            if train_buckets["nli"][sl]:
                batch["nli"] = _collate_nli(train_buckets["nli"][sl], tok, max_seq_len, device)
            last_metrics = train_multitask_step(model, opt, batch, use_bf16=use_bf16)
            sched.step()
            if s == 0 or (s + 1) % 25 == 0 or (s + 1) == steps_per_epoch:
                print(
                    f"  epoch {epoch + 1}/{epochs} step {s + 1}/{steps_per_epoch} "
                    f"lr={sched.get_last_lr()[0]:.2e} "
                    f"total={last_metrics['total']:.4f} "
                    f"rr={last_metrics.get('rerank', 0):.3f} "
                    f"span={last_metrics.get('span', 0):.3f} "
                    f"ans={last_metrics.get('answerable', 0):.3f} "
                    f"tool={last_metrics.get('tool', 0):.3f} "
                    f"nli={last_metrics.get('nli', 0):.3f}",
                    flush=True,
                )

    # Post-hoc hard-negative calibration + heldout accuracy evaluation
    model.eval()
    eval_metrics: Dict[str, float] = {}
    with torch.no_grad():
        # Evaluate in mini-batches so large val splits fit easily in 8 GB VRAM
        val_sp_logits, val_sp_y = [], []
        span_em_hits, span_em_total = 0, 0
        for i in range(0, len(val_buckets["span"]), batch_size):
            b = _collate_span(val_buckets["span"][i : i + batch_size], tok, max_seq_len, device)
            sp_out = model.forward_span(b["input_ids"], b["attn_mask"])
            val_sp_logits.append(sp_out["answerable_logit"].cpu())
            val_sp_y.append(b["is_answerable"].cpu())
            ans_m = b["is_answerable"].bool()
            if ans_m.any():
                ps = sp_out["start_logits"][ans_m].argmax(dim=-1)
                pe = sp_out["end_logits"][ans_m].argmax(dim=-1)
                span_em_hits += int(((ps == b["start_pos"][ans_m]) & (pe == b["end_pos"][ans_m])).sum().item())
                span_em_total += int(ans_m.sum().item())
        t_ab, tau, prec_none, rec_ans = fit_abstain_calibration(
            model, torch.cat(val_sp_logits), torch.cat(val_sp_y), min_precision_none=0.90
        )
        eval_metrics["span_em"] = span_em_hits / max(1, span_em_total)

        val_nli_logits, val_nli_y = [], []
        for i in range(0, len(val_buckets["nli"]), batch_size):
            b = _collate_nli(val_buckets["nli"][i : i + batch_size], tok, max_seq_len, device)
            val_nli_logits.append(model.forward_nli(b["input_ids"], b["attn_mask"])["logits"].cpu())
            val_nli_y.append(b["labels"].cpu())
        all_nli_logits = torch.cat(val_nli_logits)
        all_nli_y = torch.cat(val_nli_y)
        t_nli, nll_before, nll_after = fit_nli_temperature(model, all_nli_logits, all_nli_y)
        eval_metrics["nli_acc"] = float((all_nli_logits.argmax(dim=-1) == all_nli_y).float().mean().item())

        rr_hits, rr_total = 0, 0
        for i in range(0, len(val_buckets["rerank"]), batch_size):
            b = _collate_rerank(val_buckets["rerank"][i : i + batch_size], tok, max_seq_len, device)
            pred = (model.forward_rerank(b["input_ids"], b["attn_mask"]) > 0.0).long()
            rr_hits += int((pred == b["labels"]).sum().item())
            rr_total += int(b["labels"].numel())
        eval_metrics["rerank_acc"] = rr_hits / max(1, rr_total)

        tool_hits, tool_total = 0, 0
        for i in range(0, len(val_buckets["tool"]), batch_size):
            b = _collate_tool(val_buckets["tool"][i : i + batch_size], tok, max_seq_len, device)
            q_e = model.encode_for_tool(b["query_ids"], b["query_mask"])
            t_e = model.encode_for_tool(b["tool_ids"], b["tool_mask"])
            pred = model.score_tools(q_e, t_e).argmax(dim=-1)
            tool_hits += int((pred == b["target_tool_idx"]).sum().item())
            tool_total += int(b["target_tool_idx"].numel())
        eval_metrics["tool_top1"] = tool_hits / max(1, tool_total)

    rbcq_path = out_dir / f"{preset}_cq{cq_bits}.rbcq"
    nbytes = export_discriminative_core_rbcq(model, rbcq_path, body_bits=cq_bits, emb_bits=emb_bits)

    summary = {
        "preset": preset,
        "params": model.param_count(),
        "cq_bits": cq_bits,
        "rbcq_path": str(rbcq_path),
        "rbcq_bytes": nbytes,
        "tokenizer_path": str(tok_path),
        "device": str(device),
        "bf16": use_bf16,
        "last_loss": last_metrics,
        "eval": eval_metrics,
        "calibration": {
            "abstain_temperature": t_ab,
            "abstain_threshold": tau,
            "precision_none": prec_none,
            "recall_answerable": rec_ans,
            "nli_temperature": t_nli,
            "nli_nll_before": nll_before,
            "nli_nll_after": nll_after,
        },
    }
    (out_dir / f"{preset}_cq{cq_bits}.report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train, calibrate, and export DiscriminativeCore to RBCQ1.")
    ap.add_argument("--preset", default="base_50m", choices=["micro", "small_25m", "base_50m", "large_110m"])
    ap.add_argument("--cq-bits", type=int, default=2, choices=[2, 3, 4])
    ap.add_argument("--emb-bits", type=int, default=4, choices=[2, 3, 4])
    ap.add_argument("--train-jsonl", type=Path, default=None)
    ap.add_argument("--val-jsonl", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("models/discriminative_core"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    summary = run_training(
        preset=args.preset,
        cq_bits=args.cq_bits,
        emb_bits=args.emb_bits,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        lr=args.lr,
        device_str=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
