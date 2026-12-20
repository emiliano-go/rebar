# Sources for 10-byte-clock-distillation

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2611.39489 | Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM | 2026-11-29 | https://arxiv.org/abs/2611.39489 |
| 2611.31790 | Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters | 2026-11-24 | https://arxiv.org/abs/2611.31790 |

## Exact quoted numbers

**2611.39489 Cross-tokenizer byte-clock KD**
- Abstract: "centered top-64 PCA modes in group-32 INT4 (110 B/tok; 7.05x smaller than INT8-256, 1.76x smaller than uncompressed Top-32 logits) lower 3-seed GPT-2 perplexity from 150.06 +/- 1.08 (CE-only) to 134.76 +/- 0.40 (Welch p = 5.05 x 10^-4; fresh test 150.42 -> 134.49, BPB Welch p = 3.68 x 10^-4)"; "a same-tokenizer GPT-2-124M teacher (137.11 +/- 0.66) recovers 84.6% of this gain ... while cross-tokenizer Llama-3.2-3B adds -2.35 PPL (Welch p = 0.010 ...)"; "PCA truncation (256 -> 64, -3.09 PPL) as the accuracy driver while INT4 is lossless (p = 0.52)."
- Table 5 section: "single-teacher StepAlign 1T at w = 0.60 achieves the lowest point estimate on both splits (1.94288 val BPB, -0.05253 vs. Byte SFT, 0/100K, pt = 8.14 x 10^-14; 1.92931 fresh BPB, -0.06681 vs. Byte SFT, pt = 1.25 x 10^-17) at 101.3K tok/s"; "At matched weight w = 0.50 (single teacher), StepAlign (1.95260 BPB, 92.4K tok/s) significantly beats monotonic Wave-v2 Real (1.98055 ...)".

**2611.31790 Byte patches vs BPE**
- Abstract: "BPE-8K leads overall/text/code/math with relative gaps -5.2%, -4.9%, -9.3%, -6.1%"; "CharBench equal fine-tuning favors LOCAL 64 (53.7% vs 40.0%), fact200 favors BPE-8K (16.5% vs 7.0%), and PIQA ... and ARC-Easy length-normalized favor BPE-8K after Holm correction"; "Evaluation pitfalls that changed conclusions include context-length extrapolation past the BPE pack, bits/token reported as BPB, and inconsistent byte denominators."

## Notes on reliability
- 2611.39489 is a single-author paper but reports all 98 runs and saved checkpoints; the GPT-2 claims are 3-seed with Welch tests. The byte260 arms are single-seed - treat those BPB deltas as provisional.
- 2611.31790 explicitly lists its limits (one size, one seed, fixed 8k vocab, embedding-init difference). Its main contribution is the evaluation protocol, not a verdict on byte models.
