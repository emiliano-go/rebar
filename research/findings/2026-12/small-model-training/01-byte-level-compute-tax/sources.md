# Sources for 01-byte-level-compute-tax

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2609.12303 | Breaking the Token Ceiling: Distilling Smaller, Stronger Byte Models | 2026-09-11 | https://arxiv.org/abs/2609.12303 |
| 2611.31790 | Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters | 2026-11-24 | https://arxiv.org/abs/2611.31790 |
| 2611.13607 | One Byte, One Token: Byteifying a 27B Hybrid-Attention LLM with Self-Generated Data | 2026-11-10 | https://arxiv.org/abs/2611.13607 |
| 2612.03368 | Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level | 2026-12-02 | https://arxiv.org/abs/2612.03368 |

## Exact quoted numbers

**2609.12303**
- Abstract: "Token-1B models outperform byte models (End-Of-Token-1B and Bytes-1B) in the low-FLOP regime but eventually plateau; byte models start worse yet surpass Token-1B models with more compute, reaching a higher downstream task performance ceiling."
- Abstract: "predicts that, asymptotically, distilled End-Of-Token-1B outperforms distilled Token-1B by up to 4% on averaged downstream task performance. They are also far more data efficient, matching the performance of distilled Token-1B using only one-sixth of the training data."
- Abstract: "reducing logit storage costs to roughly one-fifth".
- Intro: "the \approx 30.94% additional compute it spends per unit of data (one <eot> every approx 4.5 bytes)".

**2611.31790**
- Abstract: "BPE-8k leads overall/text/code/math with relative gaps -5.2%, -4.9%, -9.3%, -6.1% (overall, text, code, math; paired bootstrap)."
- Abstract: "CharBench equal fine-tuning favors local64 (53.7% vs 40.0%), fact200 favors BPE-8k (16.5% vs 7.0%)".
- Table 2 discussion: "The byte model is therefore 4.7% larger in total".
- Abstract limits: "one size, one seed, one 8k vocabulary fixed before the runs".

**2611.13607**
- Abstract (translated from the Chinese original): byteification keeps most abilities within the paired bootstrap interval; C-Eval and non-thinking IFEval drop 4-6 points.
- Table A2: C-Eval thinking 89.9 -> 85.4 (-4.5); GSM8K thinking 97.0 -> 93.0 (-4.0).
- Main char-task table: CUTE 75.2 -> 84.0; EXECUTE-zho 81.6 -> 93.9; strokes 69 -> 34; pinyin 99 -> 88.
- Abstract: throughput cost, about 1/4 Chinese characters per second of the original; 64K-byte prefill 6.5x slower.

**2612.03368**
- Abstract: "A Nepali-only tokenizer needs 6% fewer Nepali tokens, yet Ancoda's model has 4% lower bits per byte."
- Abstract: "the best models came from the two tokenizers trained on text like the models' own; our design for keeping letters intact added nothing to bits per byte."

## Notes on reliability
All four are single-scale studies. 2611.31790 is one seed; 2612.03368 uses three seeds at 59M; 2611.13607 is one conversion of one model. The direction (byte interface is viable; sequence length is the cost) is consistent; the magnitude at 3M is not established.
