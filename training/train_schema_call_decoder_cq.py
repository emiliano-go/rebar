"""Adapt the schema call decoder to the CQ encoder used by Rust serving."""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path("/home/eclipse/Documents/GitHub/rebar")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organ.cq_core_backend import CqCoreBackend
from model.pointer_copy_gen_head import PointerCopyConfig, PointerCopyGenHead
from training.train_schema_call_decoder import load_pairs

CACHE_DIR = ROOT / ".cache" / "modernbert-base"
BASE_HEAD = ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2.pt"
CQ_ENCODER = Path("/data/agent-work/tmp/modernbert_4head_cq4.rbcq")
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
    hidden = torch.zeros((B, max_s, d), dtype=torch.float32)
    dec_in = torch.full((B, max_t), pad, dtype=torch.long)
    labels = torch.full((B, max_t), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        s = len(b["src_ids"])
        t = len(b["dec_in"])
        src_ids[i, :s] = torch.tensor(b["src_ids"], dtype=torch.long)
        src_mask[i, :s] = 1
        hidden[i, :s] = b["hidden"]
        dec_in[i, :t] = torch.tensor(b["dec_in"], dtype=torch.long)
        labels[i, :t] = torch.tensor(b["labels"], dtype=torch.long)
    return {"src_ids": src_ids, "src_mask": src_mask,
            "hidden": hidden, "dec_in": dec_in, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default="/data/agent-work/tmp/schema_call_head_cq.pt")
    ap.add_argument("--init", default="/data/agent-work/tmp/schema_call_head.pt")
    ap.add_argument("--encoder", default=str(CQ_ENCODER))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-src", type=int, default=238)
    ap.add_argument("--max-tgt", type=int, default=160)
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(CACHE_DIR))
    pairs = load_pairs([Path(p) for p in args.data])
    rng = random.Random(42)
    rng.shuffle(pairs)
    cut = max(1, int(len(pairs) * 0.9))
    train_pairs, val_pairs = pairs[:cut], pairs[cut:]
    print("pairs", len(pairs), "train", len(train_pairs), "val", len(val_pairs), flush=True)
    enc = CqCoreBackend(Path(args.encoder), Path(str(TOKENIZER)), lib_path=SO)

    def prep(pairs_):
        out = []
        for p in pairs_:
            src_ids = tok.encode(p["src"], add_special_tokens=False,
                                 truncation=True, max_length=args.max_src)
            ids = [tok.cls_token_id] + list(src_ids) + [tok.sep_token_id]
            states = enc.encode_states(ids)
            d = enc.d_model
            h = torch.tensor(states, dtype=torch.float32).reshape(len(ids), d)
            tgt_core = tok.encode(p["tgt"], add_special_tokens=False,
                                  truncation=True, max_length=args.max_tgt - 1)
            dec_in = [tok.cls_token_id] + tgt_core
            labels = tgt_core + [tok.sep_token_id]
            out.append({"src_ids": ids, "hidden": h,
                        "dec_in": dec_in, "labels": labels})
        return out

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
                        dec_input_ids=batch["dec_in"].to(device, non_blocking=True),
                        labels=batch["labels"].to(device, non_blocking=True),
                    )
                va += float(out["loss"])
        print("epoch %d/%d %.1fs train %.4f val %.4f" % (
            ep, args.epochs, time.time() - st,
            tr / max(1, len(train_loader)), va / max(1, len(val_loader))), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.__dict__, "state_dict": head.state_dict()}, args.out)
    print("saved", args.out, "wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
