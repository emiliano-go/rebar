#!/usr/bin/env python3
"""Cache frozen SigLIP2 states for the cross-attention VQA head.

Runs the frozen image and text towers once and stores their last hidden
states, so training the small head later is fast and does not re-encode
images. The encoder is never updated here.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/data/agent-work/wt-vision-bench")
sys.path.insert(0, "/data/agent-work/wt-vision-bench/bench/multibench")

DATA = "/data/agent-work/tmp/multibench-data"
OUT = "/data/agent-work/tmp/vqa_features"


def parquet_files(root):
    return sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True))


def read_rows(root, limit):
    rows = []
    for path in parquet_files(root):
        rows.extend(pq.read_table(path).to_pylist())
        if len(rows) >= limit:
            break
    return rows[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-limit", type=int, default=1000)
    ap.add_argument("--val-limit", type=int, default=1000)
    ap.add_argument("--max-answers", type=int, default=500)
    ap.add_argument("--max-question-tokens", type=int, default=32)
    ap.add_argument("--skip-vqav2", action="store_true")
    ap.add_argument("--gqa-limit", type=int, default=0,
                    help="also cache this many GQA val_balanced questions")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    from organ.visual_encoding import (_image_to_pixel_values,
                                       _load_local_clip, _read_preproc_config)
    from organ.visual_image import load_image_input

    backend, model, tokenizer, device, preproc = _load_local_clip()
    if model is None:
        raise SystemExit("no local vision model; set REBAR_VISION_MODEL")

    if args.skip_vqav2:
        vocab = json.load(open(os.path.join(OUT, "vocab.json")))["vocab"]
        ans_idx = {a: i for i, a in enumerate(vocab)}
        train, val = [], []
    else:
        train = read_rows(os.path.join(DATA, "vqav2_train"), args.train_limit)
        val = read_rows(os.path.join(DATA, "vqav2_sample"), args.val_limit)
        counts = Counter(str(r.get("multiple_choice_answer") or "").strip().lower()
                         for r in train)
        vocab = [a for a, _c in counts.most_common(args.max_answers) if a]
        ans_idx = {a: i for i, a in enumerate(vocab)}

    def encode(rows):
        img_states, q_states, q_masks, keep = [], [], [], []
        for i, row in enumerate(rows):
            try:
                payload = load_image_input(row["image"]["bytes"])
                px = _image_to_pixel_values(payload, preproc, device)
                with torch.no_grad():
                    img = model.vision_model(pixel_values=px).last_hidden_state[0]
                tok = tokenizer(
                    [row["question"]], padding="max_length",
                    max_length=args.max_question_tokens, truncation=True,
                    return_tensors="pt", return_attention_mask=True)
                tok = {k: v.to(device) for k, v in tok.items()}
                if "attention_mask" not in tok:
                    tok["attention_mask"] = (tok["input_ids"]
                                             != tokenizer.pad_token_id).long()
                with torch.no_grad():
                    q = model.text_model(**tok).last_hidden_state[0]
            except Exception:
                continue
            img_states.append(img.detach().cpu().half().numpy())
            q_states.append(q.detach().cpu().half().numpy())
            q_masks.append(tok["attention_mask"][0].detach().cpu().numpy())
            keep.append(i)
            if (i + 1) % 100 == 0:
                print(f"  encoded {i + 1}/{len(rows)}", flush=True)
        return (np.stack(img_states), np.stack(q_states), np.stack(q_masks),
                keep)

    import torch  # after the encoder loaded

    if not args.skip_vqav2:
        print("train", len(train), flush=True)
        tr_img, tr_q, tr_qm, tr_keep = encode(train)
        tr_y = np.asarray([ans_idx.get(str(train[i].get("multiple_choice_answer") or "")
                                      .strip().lower(), -1) for i in tr_keep],
                          dtype=np.int64)
        print("val", len(val), flush=True)
        va_img, va_q, va_qm, va_keep = encode(val)
        va_answers = [val[i].get("answers") or [val[i].get("multiple_choice_answer") or ""]
                      for i in va_keep]

        np.savez_compressed(os.path.join(OUT, "train.npz"),
                            image=tr_img, question=tr_q, question_mask=tr_qm,
                            answer=tr_y)
        np.savez_compressed(os.path.join(OUT, "val.npz"),
                            image=va_img, question=va_q, question_mask=va_qm)
        json.dump({"vocab": vocab}, open(os.path.join(OUT, "vocab.json"), "w"))
        json.dump({"answers": va_answers},
                  open(os.path.join(OUT, "val_gold.json"), "w"))
        print("wrote", OUT, "train", tr_img.shape, "val", va_img.shape)

    if args.gqa_limit:
        import glob as _glob

        inst_files = sorted(_glob.glob(os.path.join(
            DATA, "gqa", "val_balanced_instructions", "*.parquet")))
        img_files = sorted(_glob.glob(os.path.join(
            DATA, "gqa", "val_balanced_images", "*.parquet")))
        images = {}
        for f in img_files:
            for row in pq.read_table(f).to_pylist():
                images[row["id"]] = row["image"]["bytes"]
        questions = []
        for f in inst_files:
            questions.extend(pq.read_table(f).to_pylist())
        questions = questions[:args.gqa_limit]
        pseudo = [{"image": {"bytes": images[r["imageId"]]},
                   "question": r["question"]}
                  for r in questions if r["imageId"] in images]
        gold = [r["answer"] for r in questions if r["imageId"] in images]
        print("gqa", len(pseudo), flush=True)
        g_img, g_q, g_qm, _keep = encode(pseudo)
        np.savez_compressed(os.path.join(OUT, "gqa_val.npz"),
                            image=g_img, question=g_q, question_mask=g_qm)
        json.dump({"answers": gold}, open(os.path.join(OUT, "gqa_gold.json"), "w"))
        print("wrote GQA", g_img.shape)


if __name__ == "__main__":
    main()
