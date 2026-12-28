"""Adapt the schema call decoder to the CQ encoder used by Rust serving."""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organ.cq_core_backend import CqCoreBackend
from model.pointer_copy_gen_head import PointerCopyConfig, PointerCopyGenHead
from model.schema_call_decoder import DEFAULT_MAX_TARGET_TOKENS, MAX_SOURCE_TOKENS
from training.train_schema_call_decoder import (
    encode_pair,
    evaluate_ast_em,
    load_pairs,
    truncation_ratio,
)

CACHE_DIR = ROOT / ".cache" / "modernbert-base"
BASE_HEAD = ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2.pt"
CQ_ENCODER = Path(os.environ.get(
    "REBAR_CQ_ENCODER",
    str(ROOT / "models" / "modernbert_4head" / "modernbert_4head_cq4.rbcq"),
))
TOKENIZER = CACHE_DIR / "tokenizer.json"
SO = ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so"


class CQDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad):
    B = len(batch)
    max_s = max(len(b["src_ids"]) for b in batch)
    max_t = max(len(b["dec_in"]) for b in batch)
    d = batch[0]["hidden"].shape[-1]
    src_ids = torch.full((B, max_s), pad, dtype=torch.long)
    src_mask = torch.zeros((B, max_s), dtype=torch.long)
    src_query_mask = torch.zeros((B, max_s), dtype=torch.bool)
    hidden = torch.zeros((B, max_s, d), dtype=torch.float32)
    dec_in = torch.full((B, max_t), pad, dtype=torch.long)
    labels = torch.full((B, max_t), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        s = len(b["src_ids"])
        t = len(b["dec_in"])
        src_ids[i, :s] = torch.tensor(b["src_ids"], dtype=torch.long)
        src_mask[i, :s] = 1
        src_query_mask[i, :s] = torch.tensor(b["src_query_mask"], dtype=torch.bool)
        hidden[i, :s] = b["hidden"]
        dec_in[i, :t] = torch.tensor(b["dec_in"], dtype=torch.long)
        labels[i, :t] = torch.tensor(b["labels"], dtype=torch.long)
    return {"src_ids": src_ids, "src_mask": src_mask,
            "src_query_mask": src_query_mask,
            "hidden": hidden, "dec_in": dec_in, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default=str(
        ROOT / "models" / "schema_call_decoder" / "schema_call_head_cq.pt"))
    ap.add_argument("--init", default=str(
        ROOT / "models" / "schema_call_decoder" / "schema_call_head.pt"))
    ap.add_argument("--encoder", default=str(CQ_ENCODER))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-src", type=int, default=MAX_SOURCE_TOKENS)
    ap.add_argument("--max-tgt", type=int, default=DEFAULT_MAX_TARGET_TOKENS)
    ap.add_argument("--tool-indices", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--max-truncated-ratio", type=float, default=0.5)
    ap.add_argument("--allow-truncation", action="store_true")
    ap.add_argument("--eval-samples", type=int, default=100)
    ap.add_argument("--encode-batch", type=int, default=32,
                    help="sources per batched CQ encode call (1 = per-source loop)")
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(CACHE_DIR))
    pairs = load_pairs([Path(p) for p in args.data], indexed=args.tool_indices)
    n_trunc, n_all = truncation_ratio(pairs, tok, args.max_src)
    ratio = n_trunc / max(1, n_all)
    print("source truncation: %d/%d (%.1f%%) at max_src=%d" % (
        n_trunc, n_all, 100.0 * ratio, args.max_src), flush=True)
    if ratio > args.max_truncated_ratio and not args.allow_truncation:
        raise SystemExit(
            "truncated ratio %.1f%% > %.1f%%; raise --max-src or pass "
            "--allow-truncation" % (100.0 * ratio, 100.0 * args.max_truncated_ratio))
    rng = random.Random(42)
    rng.shuffle(pairs)
    cut = max(1, int(len(pairs) * 0.9))
    train_pairs, val_pairs = pairs[:cut], pairs[cut:]
    print("pairs", len(pairs), "train", len(train_pairs), "val", len(val_pairs), flush=True)
    enc = CqCoreBackend(Path(args.encoder), Path(str(TOKENIZER)), lib_path=SO)

    def prep(pairs_):
        """Encode sources in chunks, one Rust call per chunk.

        `rb_cq_encode_batch` shares the pool dispatch across the chunk and
        `encode_states_batch` returns numpy arrays instead of Python float
        lists, so both time and peak memory stay bounded by the chunk size.
        """
        d = enc.d_model
        encoded = [encode_pair(tok, p, args.max_src) for p in pairs_]
        chunk = max(1, int(args.encode_batch))
        items = []
        for start in range(0, len(encoded), chunk):
            part = encoded[start:start + chunk]
            seqs = [ids for ids, _qmask, _trunc in part]
            try:
                states_batch = enc.encode_states_batch(seqs)
            except RuntimeError:
                # Shared library predates rb_cq_encode_batch.
                states_batch = [enc.encode_states(ids) for ids in seqs]
            for j, ((ids, qmask, _trunc), states) in enumerate(zip(part, states_batch)):
                h = torch.tensor(states, dtype=torch.float32).reshape(len(ids), d)
                p = pairs_[start + j]
                tgt_core = tok.encode(p["tgt"], add_special_tokens=False,
                                      truncation=True, max_length=args.max_tgt - 1)
                items.append({
                    "src_ids": ids, "src_query_mask": qmask, "hidden": h,
                    "dec_in": [tok.cls_token_id] + tgt_core,
                    "labels": tgt_core + [tok.sep_token_id],
                })
        return items

    print("precomputing CQ states...", flush=True)
    train_items = prep(train_pairs)
    val_items = prep(val_pairs)
    print("precomputed in %.1fs" % (time.time() - t0), flush=True)

    base_ck = torch.load(str(BASE_HEAD), map_location="cpu", weights_only=False)
    cfg = PointerCopyConfig(**(base_ck.get("config") or {}))
    head = PointerCopyGenHead(cfg).to(device)
    init = Path(args.init)
    ck = torch.load(str(init if init.is_file() else BASE_HEAD),
                    map_location="cpu", weights_only=False)
    head.load_state_dict(ck["state_dict"], strict=True)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    pad = tok.pad_token_id
    train_loader = DataLoader(CQDataset(train_items), batch_size=args.batch,
                              shuffle=True, collate_fn=lambda b: collate(b, pad))
    val_loader = DataLoader(CQDataset(val_items), batch_size=args.batch,
                            shuffle=False, collate_fn=lambda b: collate(b, pad))
    amp_dtype = torch.bfloat16 if (
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    ) else torch.float16
    for ep in range(1, args.epochs + 1):
        st = time.time()
        head.train()
        tr = 0.0
        for batch in train_loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = head(
                    enc_hidden=batch["hidden"].to(device, non_blocking=True),
                    src_input_ids=batch["src_ids"].to(device, non_blocking=True),
                    src_attention_mask=batch["src_mask"].to(device, non_blocking=True),
                    copy_source_mask=batch["src_query_mask"].to(device, non_blocking=True),
                    dec_input_ids=batch["dec_in"].to(device, non_blocking=True),
                    labels=batch["labels"].to(device, non_blocking=True),
                )
                loss = out["loss"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tr += float(loss.detach())
        sched.step()
        head.eval()
        va = 0.0
        with torch.no_grad():
            for batch in val_loader:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    out = head(
                        enc_hidden=batch["hidden"].to(device, non_blocking=True),
                        src_input_ids=batch["src_ids"].to(device, non_blocking=True),
                        src_attention_mask=batch["src_mask"].to(device, non_blocking=True),
                        copy_source_mask=batch["src_query_mask"].to(device, non_blocking=True),
                        dec_input_ids=batch["dec_in"].to(device, non_blocking=True),
                        labels=batch["labels"].to(device, non_blocking=True),
                    )
                va += float(out["loss"])
        print("epoch %d/%d %.1fs train %.4f val %.4f" % (
            ep, args.epochs, time.time() - st,
            tr / max(1, len(train_loader)), va / max(1, len(val_loader))), flush=True)

    if val_pairs and args.eval_samples > 0:
        def encode_batch(chunk):
            items = [prep_one(p) for p in chunk]
            batch = collate(items, pad)
            return (batch["src_ids"].to(device), batch["src_mask"].to(device),
                    batch["src_query_mask"].to(device), batch["hidden"].to(device))

        head.eval()
        metrics = evaluate_ast_em(
            head, tok, val_pairs, encode_batch, limit=args.eval_samples)
        print("held-out generated AST-EM %.3f parsed %.3f (n=%d)" % (
            metrics["ast_em"], metrics["parsed"], int(metrics["n"])), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.__dict__, "state_dict": head.state_dict()}, args.out)
    print("saved", args.out, "wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
