#!/usr/bin/env python3
"""Train a larger grounded long-form PointerCopyGenHead.

The v2 checkpoint emits one short template sentence (max target 48).  This
trainer keeps the same pointer-copy architecture but:

* raises the decoder target window to 192 tokens and max_new_tokens to 160;
* enlarges the decoder to ~25M parameters (well under the 100M ceiling);
* trains on open grounded passages only, never BFCL;
* conditions on an explicit style token:
  ``[STYLE: BRIEF]``, ``[STYLE: EXPLAIN]`` or ``[STYLE: BULLETS]``;
* emits 2-4 sentence grounded answers with a source line.

The encoder stays frozen ModernBERT-base, matching the production runtime.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from model.pointer_copy_gen_head import (
    AllowedNumTrie,
    PointerCopyConfig,
    PointerCopyGenHead,
    VocabNumericIndex,
)
from training.train_pointer_copy_head import (
    CACHE_DIR,
    CKPT_DIR,
    DATA_TRAIN,
    DATA_VAL,
    MODERNBERT_4HEAD_CKPT,
    GroundedDataset,
    _crop_context,
    _clean_sentence,
    make_collate_fn,
)

STYLES = ("BRIEF", "EXPLAIN", "BULLETS")


def _sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [p.strip() for p in parts if p.strip()]


def _support_sentence(sentences, answer: str) -> str:
    low = answer.lower()
    for sentence in sentences:
        if low in sentence.lower():
            return _clean_sentence(sentence, max_chars=140)
    if sentences:
        return _clean_sentence(sentences[0], max_chars=140)
    return "The provided passage gives the supporting detail."


def _extra_sentence(sentences, support: str, answer: str) -> str:
    low_support = support.lower()
    low_answer = answer.lower()
    for sentence in sentences:
        if low_answer in sentence.lower():
            continue
        if _clean_sentence(sentence, max_chars=140).lower() == low_support:
            continue
        return _clean_sentence(sentence, max_chars=140)
    return "The passage directly supports this conclusion."


def _longform_target(style: str, answer: str, support: str, extra: str,
                     rng: random.Random) -> str:
    if style == "BRIEF":
        body = "The answer is {a}. The evidence states: {s}".format(
            a=answer, s=support)
        return body + "\nSource: provided evidence."
    if style == "EXPLAIN":
        body = (
            "The answer is {a}. The evidence states: {s} {x} "
            "This makes {a} the best-supported answer."
        ).format(a=answer, s=support, x=extra)
        return body + "\nSource: provided evidence."
    if style == "BULLETS":
        body = "The answer is {a}.\n- {s}\n- {x}".format(
            a=answer, s=support, x=extra)
        return body + "\nSource: provided evidence."
    raise ValueError("unknown style %r" % (style,))


def build_longform_pairs(jsonl_path: Path, max_spans: int,
                         seed: int = 42) -> list[dict[str, str]]:
    rng = random.Random(seed)
    spans = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("task") != "span":
                continue
            if r.get("is_answerable") != 1:
                continue
            answer = (r.get("answer") or "").strip()
            if not (1 <= len(answer) <= 80):
                continue
            spans.append(r)
    rng.shuffle(spans)
    if max_spans > 0:
        spans = spans[:max_spans]

    pairs = []
    for r in spans:
        answer = r["answer"].strip()
        context = _crop_context(
            r.get("context", ""), r.get("char_start", 0),
            r.get("char_end", 0), max_chars=520)
        sents = _sentences(context)
        support = _support_sentence(sents, answer)
        extra = _extra_sentence(sents, support, answer)
        evidence = (support + " " + extra).strip()[:320]
        for style in STYLES:
            src = (
                f"[STYLE: {style}] Question: {r['query'].strip()} "
                f"Verified: {answer} Evidence: {evidence}"
            )
            tgt = _longform_target(style, answer, support, extra, rng)
            pairs.append({
                "task": style.lower(), "style": style,
                "src": src, "tgt": tgt, "answer": answer,
                "evidence": evidence,
            })
    rng.shuffle(pairs)
    return pairs


def token_len_stats(pairs, tokenizer, max_tgt_len: int) -> dict[str, float]:
    lens = [min(max_tgt_len - 1, len(tokenizer.encode(
        p["tgt"], add_special_tokens=False))) for p in pairs]
    if not lens:
        return {"mean": 0.0, "max": 0.0}
    return {"mean": sum(lens) / len(lens), "max": max(lens)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train-spans", type=int, default=1500)
    ap.add_argument("--max-val-spans", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-src-len", type=int, default=160)
    ap.add_argument("--max-tgt-len", type=int, default=160)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--resume", type=Path, default=None,
                    help="Initialize the decoder weights from an earlier "
                         "long-form checkpoint before training.")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="Initialize matching decoder weights from a v2 or "
                         "long-form checkpoint (arch must match).")
    ap.add_argument("--arch", choices=("large", "v2"), default="large",
                    help="large = ~24.8M decoder; v2 = the existing 13.9M "
                         "decoder shape, for warm-starting from v2.")
    ap.add_argument("--out", type=Path,
                    default=CKPT_DIR / "pointer_copy_longform.pt")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"CPU threads: {torch.get_num_threads()}")

    tokenizer = AutoTokenizer.from_pretrained(str(CACHE_DIR))
    encoder = AutoModel.from_pretrained(
        str(CACHE_DIR), attn_implementation="sdpa", use_kernels=False)
    if MODERNBERT_4HEAD_CKPT.exists():
        ck = torch.load(str(MODERNBERT_4HEAD_CKPT), map_location="cpu",
                        weights_only=False)
        sd = ck.get("model_state_dict", ck.get("state_dict", ck))
        enc_sd = {k[len("encoder."):]: v for k, v in sd.items()
                  if k.startswith("encoder.")}
        encoder.load_state_dict(enc_sd, strict=False)
        print(f"Loaded fine-tuned encoder from {MODERNBERT_4HEAD_CKPT.name}")
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    if args.arch == "v2":
        cfg = PointerCopyConfig(
            vocab_size=len(tokenizer),
            enc_dim=encoder.config.hidden_size,
            d_model=384,
            d_emb=128,
            n_layers=3,
            n_heads=6,
            d_ff=1024,
            dropout=0.05,
            max_seq_len=512,
            bos_token_id=tokenizer.cls_token_id,
            eos_token_id=tokenizer.sep_token_id,
            pad_token_id=tokenizer.pad_token_id,
            prompt_style="style",
        )
    else:
        cfg = PointerCopyConfig(
            vocab_size=len(tokenizer),
            enc_dim=encoder.config.hidden_size,
            d_model=512,
            d_emb=128,
            n_layers=4,
            n_heads=8,
            d_ff=1536,
            dropout=0.05,
            max_seq_len=512,
            bos_token_id=tokenizer.cls_token_id,
            eos_token_id=tokenizer.sep_token_id,
            pad_token_id=tokenizer.pad_token_id,
            prompt_style="style",
        )
    head = PointerCopyGenHead(cfg).to(device)
    if args.init_from:
        ck = torch.load(str(args.init_from), map_location="cpu",
                        weights_only=False)
        head.load_state_dict(ck["state_dict"], strict=True)
        print(f"Initialized decoder from {args.init_from}")
    if args.resume:
        ck = torch.load(str(args.resume), map_location="cpu",
                        weights_only=False)
        head.load_state_dict(ck["state_dict"], strict=True)
        print(f"Resumed decoder from {args.resume}")
    est = head.cq_footprint_estimate()
    print(
        f"PointerCopyGenHead: total_params={est['total_params']:,} "
        f"(emb={est['emb_params']:,}, body={est['body_params']:,}) | "
        f"CQ4+CQ3 projected={est['total_mib']:.2f} MiB")

    print("Building long-form grounded dataset...")
    train_pairs = build_longform_pairs(
        DATA_TRAIN, max_spans=args.max_train_spans, seed=42)
    val_pairs = build_longform_pairs(
        DATA_VAL, max_spans=args.max_val_spans, seed=123)
    print(f"Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")
    print("Target token stats:",
          token_len_stats(train_pairs, tokenizer, args.max_tgt_len))

    train_ds = GroundedDataset(
        train_pairs, tokenizer, max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len)
    val_ds = GroundedDataset(
        val_pairs, tokenizer, max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len)
    collate = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, collate_fn=collate)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=collate)

    epochs = args.epochs
    grad_accum = max(1, args.grad_accum)
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=8e-4, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        warmup = min(80, max(8, total_steps // 10))
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    global_step = 0
    for ep in range(1, epochs + 1):
        head.train()
        ep_loss = 0.0
        ep_start = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, 1):
            src_ids = batch["src_ids"].to(device, non_blocking=True)
            src_mask = batch["src_mask"].to(device, non_blocking=True)
            dec_in = batch["dec_in"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.no_grad():
                enc_hidden = encoder(
                    input_ids=src_ids, attention_mask=src_mask
                ).last_hidden_state
            with torch.amp.autocast(
                    "cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = head(
                    enc_hidden=enc_hidden,
                    src_input_ids=src_ids,
                    dec_input_ids=dec_in,
                    src_attention_mask=src_mask,
                    labels=labels,
                )
                loss = out["loss"] / grad_accum
            loss.backward()
            ep_loss += loss.item() * grad_accum
            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if step_idx % 100 == 0:
                print(f"  ep {ep} step {step_idx}/{len(train_loader)} "
                      f"loss={ep_loss / step_idx:.4f} "
                      f"elapsed={time.time() - ep_start:.1f}s", flush=True)

        head.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                src_ids = batch["src_ids"].to(device, non_blocking=True)
                src_mask = batch["src_mask"].to(device, non_blocking=True)
                dec_in = batch["dec_in"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                enc_hidden = encoder(
                    input_ids=src_ids, attention_mask=src_mask
                ).last_hidden_state
                out = head(
                    enc_hidden=enc_hidden,
                    src_input_ids=src_ids,
                    dec_input_ids=dec_in,
                    src_attention_mask=src_mask,
                    labels=labels,
                )
                val_loss += out["loss"].item()
        avg_tr = ep_loss / max(1, len(train_loader))
        avg_va = val_loss / max(1, len(val_loader))
        print(
            f"Epoch {ep}/{epochs} ({time.time() - ep_start:.1f}s) | "
            f"train_loss={avg_tr:.4f} | val_loss={avg_va:.4f} | "
            f"val_ppl={math.exp(min(avg_va, 20.0)):.2f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": cfg.__dict__,
        "state_dict": head.state_dict(),
        "train_meta": {
            "train_pairs": len(train_pairs),
            "val_pairs": len(val_pairs),
            "max_src_len": args.max_src_len,
            "max_tgt_len": args.max_tgt_len,
            "epochs": args.epochs,
            "styles": list(STYLES),
        },
    }, args.out)
    print(f"Saved checkpoint to {args.out} "
          f"(wall time: {time.time() - t0:.1f}s)")

    # Small held-out generation check, one example per style.
    vocab_num_idx = VocabNumericIndex.from_tokenizer(tokenizer)
    picked = []
    for style in STYLES:
        for item in val_pairs:
            if item["style"] == style and item not in picked:
                picked.append(item)
                break
    head.eval()
    with torch.no_grad():
        for idx, item in enumerate(picked, 1):
            enc = tokenizer(
                item["src"], return_tensors="pt", truncation=True,
                max_length=args.max_src_len).to(device)
            trie = AllowedNumTrie(vocab_num_idx, source_text=item["src"])
            enc_hidden = encoder(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
            ).last_hidden_state
            got = head.generate(
                enc_hidden=enc_hidden,
                src_input_ids=enc["input_ids"],
                src_attention_mask=enc["attention_mask"],
                max_new_tokens=args.max_new_tokens,
                top_p=0.0,
                allowed_num_trie=trie,
                use_cache=True,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
            )
            text = tokenizer.decode(
                got["token_ids"][0].tolist(), skip_special_tokens=True)
            print(f"\n--- {item['style']} {idx} ---")
            print("GOLD:", item["tgt"])
            print("GEN: ", text)


if __name__ == "__main__":
    main()
