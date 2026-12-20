# Sources for 10-distillation-transfers-style

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.10488 | Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers | 2026-12-09 | https://arxiv.org/abs/2612.10488 |
| 2612.21617 | Beyond Teacher Preference: Adapting On-Policy Distillation to Student Capability | 2026-12-14 | https://arxiv.org/abs/2612.21617 |
| 2612.17319 | On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models | 2026-12-10 | https://arxiv.org/abs/2612.17319 |
| 2612.20878 | DIGE: Granularity-Decoupled On-Policy Distillation for Reasoning Tasks | 2026-12-13 | https://arxiv.org/abs/2612.20878 |
| 2612.15491 | Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers | 2026-12-09 | https://arxiv.org/abs/2612.15491 |
| 2611.39489 | Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM | 2026-11-29 | https://arxiv.org/abs/2611.39489 |
| 2612.22025 | Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents | 2026-12-14 | https://arxiv.org/abs/2612.22025 |

## Exact quoted numbers

**2612.10488 style not capability**
- Abstract: "Regenerated answers contain markdown in 97.0% of training rows versus 0.0% for original answers; students inherit this deterministically (95.9-98.1% vs. 0.0% in thinking mode)."
- Abstract: "A classifier recovers the answer source with AUC 1.000 after removing length and 0.999 on a length-matched subsample ... length alone achieves AUC 0.772."
- Abstract: "the effect is invariant to question type: it is as large on factoid questions requiring no reasoning as on reasoning questions, and it vanishes entirely without thinking."
- Abstract: "stripping markdown markers while preserving every character of prose collapses one judge's measured effect from +0.192 to +0.005, while two other judges are essentially unaffected."
- Abstract: "the answer-source effect spans +0.131, +0.204, +0.199, and +0.292."

**2612.21617 SCOUT-OPD**
- Abstract: "replacing the teacher Top-1 token with a Top-2-4 candidate rescues up to 23.6% of failed Top-1 branches."
- Abstract: "Top-1's lead over Top-2 narrows in Q1 and Q3 and virtually vanishes in Q2 (16.8% vs. 16.6%)."
- Abstract: "absolute gains of 2.95%, 4.20%, and 4.66% in macro Pass@8 ... across the 0.6B, 1.7B, and 4B Qwen3 students."
- Abstract: "correcting only ~0.004% of tokens, reducing training cost by 2.0-7.6x."

**2612.17319 thinking collapse**
- Abstract: "the longer and more relevant to the answer the privileged context is, the more the student shortens its reasoning. Yet this shortening turns into collapse when the privileged context is a model-generated rollout for the task, most strongly the model's own."
- Abstract: "it cuts most where the model reasoned longest before training, leading to performance degradation as task difficulty increases, even outside the training domain."
- Abstract: "students inherit the teacher's trust in context, which makes them easier to misalign when that context is malicious."

**2612.20878 DIGE**
- Abstract: "improving the initial 4B and 8B models by 24.33 and 21.77 percentage points, respectively."

**2612.15491 CRISP**
- Abstract: "steering the negative teacher toward incorrect or non-rigorous reasoning substantially improves the contrastive reward's effectiveness for student training, whereas positively steering the teacher using privileged information or behavioral descriptions yields only marginal gains."
- Abstract: "when increasing the size of steered teachers from 14B to 32B, the performance gains of CRISP scale reliably, whereas positive steering does not."

**2611.39489 byte clock**
- Abstract: "Centered top-64 PCA modes in group-32 INT4 (110 B/tok; 7.05x smaller than INT8-256, 1.76x smaller than uncompressed Top-32 logits) lower 3-seed GPT-2 perplexity from 150.06+/-1.08 (CE-only) to 134.76+/-0.40 (Welch p=5.05x10^-4)."
- Abstract: "a same-tokenizer GPT-2-124M teacher (137.11+/-0.66) recovers 84.6% of this gain ... while cross-tokenizer Llama-3.2-3B adds -2.35 PPL (Welch p=0.010)."
- Abstract: "within-batch factorization isolates PCA truncation (256->64, -3.09 PPL) as the accuracy driver while INT4 is lossless (p=0.52)."

**2612.22025 Nanbeige4.3-3B**
- Abstract: "Across 41 benchmarks spanning coding, tool use, professional office work, deep search, and complex reasoning, Nanbeige4.3-3B outperforms all <=4B baselines by a wide margin and takes the overall lead over larger 9B and 15B models."

## Notes on reliability

- 2612.10488's effect sizes are judge scores on a 1-5 scale, not accuracy; the format intervention is the
  load-bearing evidence, not the absolute numbers.
- 2612.21617's student-continuation scouting is expensive at scale even if it corrects few tokens.
- 2611.39489's students are 54.7M and 86.7M, 18-28x larger than Rebar; the byte-clock method transfers, the
  measured gain does not.
- 2612.22025 is a model report with a curated benchmark suite; the OPD ablation is inside the report.
