# Sources for 09-tiny-scale-verdicts

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2609.29397 | Baseline Shape Decides the Verdict: A Controlled Re-Examination of Ternary Language Models at 60K Parameters | 2026-09-24 | https://arxiv.org/abs/2609.29397 |
| 2612.04560 | What Standard Evaluation Misses in Small-Model RLVR: Evidence from 30 Countdown Training Runs | 2026-12-02 | https://arxiv.org/abs/2612.04560 |
| 2611.06206 | Loop Before You Leap: What Recurrent Depth Can and Cannot Buy in Data-Limited Pretraining | 2026-11-04 | https://arxiv.org/abs/2611.06206 |
| 2609.27581 | Does Step Law Transfer to Small-Scale Language Models? An Empirical Recalibration Below 59M Parameters | 2026-09-23 | https://arxiv.org/abs/2609.27581 |

## Exact quoted numbers

**2609.29397**
- Abstract: "at a 16M-byte budget, param-matched transformers span 2.835-3.477 nats/byte purely by depth/width choice (a 22.6% span, far larger than any architecture effect we measure at that budget)".
- Abstract: "at a 130M-byte budget the routed model does win, by 22.2-24.0% over each of the three transformer shapes ..., but a plain gated diagonal-SSM block beats it by a further 9.1% in full precision, and the routed model's own router puts most of its weight on its recurrent pathway".
- Abstract: ternary penalty "+5.3% for the best transformer shape against +19.5% routed and +28.1% gated SSM".
- Abstract: the 90/10 schedule "beats all-ternary training here, but only with a stage-2 learning rate about 10x the pretraining peak; at a conventional fine-tuning rate the same schedule looks 15.3% worse".

**2612.04560**
- Abstract: "Mean Countdown accuracy rose from below 5% before training to 36.9-40.4%, but runs of one method differed by up to 52 points."
- Abstract: "Eighteen runs shortened their responses early and averaged 26 points below the others."
- Abstract: "Large strict GSM8K gains mainly reflected formatting: flexible accuracy did not rise, and a format instruction alone produced a similar strict gain in the base model."
- Abstract: "22 of 30 checkpoints solved fewer MATH-500 problems within 64 attempts than the base model in any of five sampling runs."

**2611.06206**
- Abstract: "a 12-layer stack repeated four times exceeds a standard 48-layer Transformer by 5.4 BLiMP percentage points at matched inference compute."
- Abstract: "multimodal training lowers BLiMP accuracy by about 3.8 points in both architectures".
- Results: gain over the parameter-matched 12-layer model about one point, 95% interval includes zero.

**2609.27581**
- Abstract: recalibration below 59M shows significantly shallower exponent on N and significantly steeper exponent on batch size; optimal batch size remains independent of N (p=0.87).
- Results: 29 (N,D) cells and 935 analysis-ready runs, N 519K-5M; Step Law overestimates the optimal learning rate at small scale.

## Notes on reliability
2609.29397 is the most directly relevant (byte-level, sub-1M, three seeds, 98 runs) and the most carefully controlled. 2612.04560 is RL-specific but the variance lesson is general. 2609.27581 is single-seed and says so.
