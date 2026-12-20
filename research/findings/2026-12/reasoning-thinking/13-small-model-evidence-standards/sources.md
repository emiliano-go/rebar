# Sources for 13-small-model-evidence-standards

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.04560 | What Standard Evaluation Misses in Small-Model RLVR | 2026-12-02 | https://arxiv.org/abs/2612.04560 |
| 2612.22800 | Does PROF Fix What It Claims? | 2026-12-14 | https://arxiv.org/abs/2612.22800 |
| 2612.11064 | Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR | 2026-12-07 | https://arxiv.org/abs/2612.11064 |
| 2612.10488 | Style, Not Capability | 2026-12-09 | https://arxiv.org/abs/2612.10488 |
| 2612.27501 | Keep or Fold? Routed Memory in a Small Speech Encoder, and Two Pitfalls of Small Architecture Comparisons | 2026-12-16 | https://arxiv.org/abs/2612.27501 |
| 2612.25872 | Can Weight-Space Programming Replace GRPO for LLM Post-Training? | 2026-12-15 | https://arxiv.org/abs/2612.25872 |
| 2612.02408 | Do Causal-Inspired Optimizers Improve Optimization Quality and Consistency? A Negative Result in Software Optimization | 2026-12-01 | https://arxiv.org/abs/2612.02408 |

## Exact quoted numbers

**2612.04560**
- Abstract: "runs of one method differed by up to 52 points."
- Abstract: "22 of 30 checkpoints solved fewer MATH-500 problems within 64 attempts than the base model in any of five sampling runs."
- Abstract: "Large strict GSM8K gains mainly reflected formatting: flexible accuracy did not rise, and a format instruction alone produced a similar strict gain in the base model."

**2612.22800**
- Abstract: "our baseline GRPO run does not measurably improve pass@1 over the base model (p=0.88; 95% CI [-1.4,+1.2]pp)."
- Abstract: "up to 70% of rollout groups have zero reward variance and contribute no gradient."
- Abstract: "Two RAC judges from different model families disagree on the sign of the PROF-GRPO gap and are nearly uncorrelated (r=0.12)."

**2612.27501**
- Abstract: "a speaker filter that removes 99.998% of training data through multiple comparisons, repaired by a pseudo-speaker centroid test, and a seed-spread tie margin that stops discriminating when one run fails."
- Abstract: "routed-memory configuration raised KSC2 Test WER from 65.8% to 68.7% at 12,000 steps ... 2.1x the training GPU-hours."

**2612.25872**
- Abstract: "on questions with a parsed base answer, WSP improves only one of 20 settings, whereas GRPO improves 12."
- Abstract: "the gains from constrained decoding, which needs no training and modifies no weights, match those of WSP."

**2612.10488**
- Abstract: "the answer-source effect spans +0.131, +0.204, +0.199, and +0.292."

## Notes on reliability

- 2612.04560 studies one model family and one task; the spread is a warning, not an estimate for Rebar.
- 2612.27501 is a speech paper; its two pitfalls are methodological and transfer, its WER result does not.
- 2612.02408 is outside reasoning (software configuration optimization); it is cited only as an example of a well-run negative result.
