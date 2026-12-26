#!/usr/bin/env python3
"""k=1 parity: LoopedT5Composer must reproduce T5-small logits before training."""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402
from training.looped_composer import LoopConfig, LoopedT5Composer  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else " " + str(detail)))
    if not cond:
        fails += 1


def main():
    torch.manual_seed(0)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        "google-t5/t5-small", local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-small", local_files_only=True)
    model = LoopedT5Composer(base, LoopConfig()).eval()
    prompts = [
        "question: In which year was Zhejiang University founded? || answer: 1897 || evidence: [S1] Zhejiang University was founded in 1897.",
        "question: who wrote hamlet || answer: william shakespeare || evidence: [S1] Hamlet was written by William Shakespeare.",
    ]
    maxdiff = 0.0
    for prompt in prompts:
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=64)
        dec = tok("The answer is 1897 [S1].", return_tensors="pt").input_ids[:, :-1]
        with torch.no_grad():
            ref = base(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                       decoder_input_ids=dec).logits
            got = model(enc.input_ids, enc.attention_mask, dec, k=1)
        diff = float((ref - got).abs().max())
        maxdiff = max(maxdiff, diff)
    gate("k=1 max |delta logit| < 1e-4", maxdiff < 1e-4, maxdiff)

    # zero-init conditioning must be identity at k=1 as well
    enc = tok(prompts[0], return_tensors="pt", truncation=True, max_length=64)
    dec = tok("The answer is 1897 [S1].", return_tensors="pt").input_ids[:, :-1]
    with torch.no_grad():
        ref0 = base(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                    decoder_input_ids=dec).logits
        z1 = model(enc.input_ids, enc.attention_mask, dec, k=1)
    d1 = float((ref0 - z1).abs().max())
    gate("zero-init conditioning preserves k=1", d1 < 1e-4, d1)
    ad = LoopedT5Composer(base, LoopConfig(use_adaptive_delta=True)).eval()
    with torch.no_grad():
        y1 = ad(enc.input_ids, enc.attention_mask, dec, k=1)
        y4 = ad(enc.input_ids, enc.attention_mask, dec, k=4)
    gate("adaptive-delta forward is finite at k=1 and k=4",
         y1.shape == ref0.shape and y4.shape == ref0.shape
         and bool(torch.isfinite(y1).all()) and bool(torch.isfinite(y4).all()))
    print("LOOPED-COMPOSER-TESTS %s fails=%d" % ("PASS" if not fails else "FAIL", fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
