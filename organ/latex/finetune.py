"""LoRA adaptation of TrOCR to corrected handwriting lines. CPU only.

Input: a JSONL file of {"image": path, "text": corrected transcription}.
The split is made by the caller: train and held-out must be disjoint lines.
Output: a PEFT adapter directory plus a JSON report with CER before and after
on the held-out lines (same lines, same decoding).

Usage:
  python -m organ.latex.finetune TRAIN.jsonl HELDOUT.jsonl OUT_DIR [--epochs N]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

from PIL import Image

from .htr import DEFAULT_MODEL, TrOCRLines
from .metrics import cer

TARGETS = ["query", "value", "q_proj", "v_proj"]


def _load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [(r["image"], r["text"]) for r in rows]


def _eval(model: TrOCRLines, rows):
    hyps = model.recognize([Image.open(p) for p, _ in rows])
    return sum(cer(t, h) for (_, t), h in zip(rows, hyps)) / len(rows), hyps


def train(train_rows, model: TrOCRLines, epochs: int, lr: float, bs: int, seed: int):
    import torch
    from peft import LoraConfig, get_peft_model
    # The checkpoint config lacks pad/start ids needed to build decoder labels.
    gc = model.model.generation_config
    mc = model.model.config
    mc.pad_token_id = model.processor.tokenizer.pad_token_id
    mc.decoder_start_token_id = gc.decoder_start_token_id
    mc.decoder.pad_token_id = mc.pad_token_id
    mc.decoder.decoder_start_token_id = gc.decoder_start_token_id
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=TARGETS, bias="none")
    pm = get_peft_model(model.model, cfg)
    pm.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=lr)
    rnd = random.Random(seed)
    tok = model.processor.tokenizer
    pm.train()
    for ep in range(epochs):
        order = list(range(len(train_rows)))
        rnd.shuffle(order)
        total = 0.0
        for s in range(0, len(order), bs):
            batch = [train_rows[i] for i in order[s:s + bs]]
            px = model.processor(images=[Image.open(p).convert("RGB") for p, _ in batch],
                                 return_tensors="pt").pixel_values
            lab = tok([t for _, t in batch], padding=True, truncation=True, max_length=96,
                      return_tensors="pt").input_ids
            # Generation starts from the decoder-start token and emits the text
            # directly (the leading <s> is not a target), so drop it from labels.
            lab = lab[:, 1:]
            lab[lab == tok.pad_token_id] = -100
            loss = pm(pixel_values=px, labels=lab).loss
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(batch)
        print(f"epoch {ep + 1} loss {total / len(train_rows):.4f}", flush=True)
    pm.eval()
    return pm


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("train"); ap.add_argument("heldout"); ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    tr, ho = _load(a.train), _load(a.heldout)
    os.makedirs(a.out, exist_ok=True)
    m = TrOCRLines(model_dir=a.model)
    before, hyp_before = _eval(m, ho)
    t0 = time.time()
    pm = train(tr, m, a.epochs, a.lr, a.bs, a.seed)
    m.model = pm
    pm.save_pretrained(os.path.join(a.out, "adapter"))
    after, hyp_after = _eval(m, ho)
    rep = {"train_lines": len(tr), "heldout_lines": len(ho), "epochs": a.epochs, "lr": a.lr,
           "heldout_cer_before": round(before, 4), "heldout_cer_after": round(after, 4),
           "train_sec": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
