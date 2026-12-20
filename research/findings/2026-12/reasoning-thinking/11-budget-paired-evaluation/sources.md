# Sources for 11-budget-paired-evaluation

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2610.25908 | CALM: Consistency-Aware Logit Masking in Decoding Space for Mitigating Overthinking of Large Reasoning Models | 2026-10-19 | https://arxiv.org/abs/2610.25908 |
| 2611.05919 | Routes of Reasoning: Reading and Reshaping Test-Time Compute in MoE Models | 2026-11-03 | https://arxiv.org/abs/2611.05919 |
| 2612.19764 | Kerf: Paired Evaluation of Early Stopping and Trajectory-Specific Timing in Reasoning Models | 2026-12-12 | https://arxiv.org/abs/2612.19764 |
| 2612.04220 | StratEdit: Curbing Overthinking Across 8B-550B LLMs via <0.3% Static Weight Edits Without RL | 2026-12-16 | https://arxiv.org/abs/2612.04220 |
| 2611.01740 | How Does Chain-of-Thought Supervision Teach Models to Reason? A Theoretical Analysis | 2026-11-01 | https://arxiv.org/abs/2611.01740 |
| 2608.21860 | ChainPrune: Evaluating and Reducing Redundancy in Long Chain-of-Thought Reasoning | 2026-08-22 | https://arxiv.org/abs/2608.21860 |
| 2607.09786 | Length Penalties Make Chain-of-Thought Less Monitorable | 2026-09-21 | https://arxiv.org/abs/2607.09786 |

## Exact quoted numbers

**2610.25908 CALM**
- Abstract: "CALM reduces token consumption by 18.6%-25.0% compared with full CoT reasoning while maintaining performance, and can even improve accuracy by 0.07%-1.48%."

**2611.05919 Routes of Reasoning**
- Abstract: "this intervention reduces the number of generated tokens by a median of 30.4% (and up to 63.3%) ... Accuracy never drops by more than 0.5 percentage points, and frequently improves."

**2612.19764 Kerf**
- Abstract: "early stopping ... turned ten wrong answers into right ones and two right answers into wrong ones, raising the correct count from 68 to 76. Mean policy latency fell from 41.90 seconds ... to 32.74 seconds."
- Abstract: "accuracy was 0.78 percentage points lower with each trace's own stop than with the swapped assignment (95% confidence interval ... [-3.91,2.34])."

**2612.04220 StratEdit**
- Abstract: "StratEdit shortens average output by 21.15% while raising accuracy by 2.17 percentage points, cutting the easier group by 30.39% versus 15.15% on the harder group."
- Abstract: "a single static weight edit modifying fewer than 0.3% of backbone weights ... with zero inference overhead."

**2611.01740 CoT theory**
- Abstract: "with short training contexts, increasing the training CoT budget can worsen long-horizon error before eventually stabilizing reasoning."
- Abstract: "we further distinguish two mechanisms of overthinking, error accumulation and error amplification."

**2608.21860 ChainPrune**
- Abstract: "token-length reward strategies ... often result in pseudo-conciseness, where token count is reduced, yet redundant reasoning persists."
- Abstract: "significant reductions in step length and computational overhead, while maintaining or even enhancing accuracy."

## Notes on reliability

- CALM and Routes are inference-time interventions on large reasoning models; their token savings depend on how
  verbose the base model is, which a 3M byte model is not.
- Kerf's sample is 128 held-out questions; its assignment null is the important part, and it is underpowered for
  small positive effects.
- StratEdit is a weight edit at 8B-550B; it is cited as evidence that length is partly a low-dimensional direction,
  not as a method Rebar can run.
- 2611.01740 is a stylized linear-regression analysis, not an LLM experiment.
