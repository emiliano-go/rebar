#!/usr/bin/env python3
"""Dory-style depth distillation for the looped T5 composer.

Student loop k samples on-policy (k in 1..k_max); the same weights run k+1
produce the teacher distribution on that sample; advantage =
log p^(k+1)(tok) - log p^(k)(tok) (detached), and the student maximizes
advantage * log p^(k)(tok).  No extra teacher weights are needed.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from transformers import AutoTokenizer  # noqa: E402
from training.looped_composer import load_looped  # noqa: E402


class PromptDataset(Dataset):
    def __init__(self, path, tok, max_input, limit=0):
        self.rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
                    if limit and len(self.rows) >= limit:
                        break
        self.tok = tok
        self.max_input = max_input

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.tok(self.rows[i]["prompt"], truncation=True,
                        max_length=self.max_input)["input_ids"]


def collate(batch, pad_id):
    m = max(len(x) for x in batch)
    ids = [x + [pad_id] * (m - len(x)) for x in batch]
    mask = [[1] * len(x) + [0] * (m - len(x)) for x in batch]
    return torch.tensor(ids), torch.tensor(mask)


def gather_lp(logits, labels):
    lp = F.log_softmax(logits.float(), dim=-1)
    return lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", default="data/answer_head_pairs/train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-input", type=int, default=384)
    ap.add_argument("--max-target", type=int, default=96)
    ap.add_argument("--k-max", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained("google-t5/t5-small", local_files_only=True)
    model, _ = load_looped(args.ckpt, device=args.device)
    model.eval()
    ds = PromptDataset(args.train, tok, args.max_input, args.max_rows)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    pad = tok.pad_token_id or 0
    step = 0
    t0 = time.time()
    while step < args.steps:
        for batch in dl:
            if step >= args.steps:
                break
            ids, mask = batch[0].to(args.device), batch[1].to(args.device)
            ids = ids.long()
            mask = mask.long()
            k = random.randint(1, args.k_max)
            with torch.no_grad():
                samples = model.sample_generate(ids, mask, k=k,
                                                max_new_tokens=args.max_target)
                dec_in = samples[:, :-1]
                labels = samples[:, 1:].clone()
                labels[labels == pad] = -100
                enc_h = model.base.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
                teacher_logits = model.decode(enc_h, dec_in, encoder_attention_mask=mask,
                                              k=k + 1)
                teacher_lp = gather_lp(teacher_logits, labels.clamp(min=0))
            student_logits = model.decode(enc_h, dec_in, encoder_attention_mask=mask, k=k)
            student_lp = gather_lp(student_logits, labels.clamp(min=0))
            adv = (teacher_lp - student_lp).detach()
            valid = (labels != -100).float()
            loss = -(adv * student_lp * valid).sum() / valid.sum().clamp(min=1.0)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            step += 1
            if step % 10 == 0 or step == 1:
                print("step %d/%d k=%d loss=%.4f mean_adv=%.4f %.1fs" % (
                    step, args.steps, k, float(loss),
                    float((adv * valid).sum() / valid.sum().clamp(min=1.0)),
                    time.time() - t0), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    print("saved", out, "steps", step, "wall", round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
