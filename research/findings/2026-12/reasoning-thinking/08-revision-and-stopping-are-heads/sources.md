# Sources for 08-revision-and-stopping-are-heads

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.21468 | Do Reasoning Models Learn When to Revise, or Only How Often? | 2026-12-13 | https://arxiv.org/abs/2612.21468 |
| 2612.21529 | SteerNavy: A Small Navigator That Learns When to Accept and How to Repair LLM Reasoning | 2026-12-14 | https://arxiv.org/abs/2612.21529 |
| 2612.00480 | Learning to Redirect and Stop: Self-Teaching Control for Reasoning Models | 2026-12-01 | https://arxiv.org/abs/2612.00480 |
| 2612.12575 | LiTe: A Linear Probe Is Enough to Stop Latent Reasoning | 2026-12-08 | https://arxiv.org/abs/2612.12575 |
| 2612.03069 | Learning Reusable Skills from Self-Correction for Mathematical Reasoning | 2026-12-03 | https://arxiv.org/abs/2612.03069 |
| 2612.19764 | Kerf: Paired Evaluation of Early Stopping and Trajectory-Specific Timing in Reasoning Models | 2026-12-12 | https://arxiv.org/abs/2612.19764 |

## Exact quoted numbers

**2612.21468 when to revise**
- Abstract: "Only a split is a gain in when. Across six model lineages up to 32B parameters, imitation stages (SFT and distillation) consistently produce strong splits, whereas preference optimization fails to split on errors the text leaves unflagged and outcome-reward RL yields far smaller gains in discrimination, acting predominantly through shift or sharpening."
- Abstract: "Every imitation stage ... raising error discrimination by a factor of 1.4 to 3.7."
- Abstract: "Outcome-reward stages reach at most a factor of 1.28 and trail imitation on every lineage that includes both. Applied directly to a base model, reinforcement learning moves the propensity to revise toward high-value states a tenth as far as supervised fine-tuning does."
- Abstract: "adjustments reading no new state information cannot beat the best constant revision rate."

**2612.21529 SteerNavy**
- Abstract: "the navigator learns when to accept the current attempt and, otherwise, how to guide its repair."
- Abstract: "Across mathematical reasoning, code generation, and tool-use tasks, SteerNavy outperforms strong prompting, refinement, test-time search and workflow-learning baselines while achieving a better performance-inference-cost trade-off."
- Abstract: "The learned navigator also generalizes across tasks and transfers across executor models."

**2612.00480 SeDER**
- Abstract: "a decision-token head selectively intervenes at uncertain reasoning transitions ... without requiring a stronger teacher, a separate process reward model, or reinforcement learning."
- Abstract: "Experiments across multiple reasoning benchmarks with DeepSeek-R1-Distill-Qwen-1.5B and 7B demonstrate consistent accuracy improvements while substantially reducing reasoning length. SeDER achieves the highest accuracy among the evaluated baselines across all benchmarks."

**2612.12575 LiTe**
- Abstract: "Across 20 frozen models (five backbones, four methods), LiTe reduces latent steps by 30% on average and by up to 73% while keeping average accuracy within 0.31 points of the original models."
- Abstract: "trains in minutes rather than tens of GPU-hours."

**2612.19764 Kerf**
- Abstract: "early stopping with DeepSeek-R1-Distill-Qwen-7B turned ten wrong answers into right ones and two right answers into wrong ones, raising the correct count from 68 to 76."
- Abstract: "accuracy was 0.78 percentage points lower with each trace's own stop than with the swapped assignment (95% confidence interval ... [-3.91,2.34])."
- Abstract: "The answer limit was reached in 1,042 of 1,055 scored records."

## Notes on reliability

- 2612.21468's shift/sharpen/split decomposition is a measurement framework; the imitation-vs-RL contrast is across
  lineages and stages, not a randomized intervention.
- 2612.21529's navigator is 2B, three orders of magnitude larger than Rebar; the *architecture* (small policy over
  a frozen executor) transfers, the capacity does not.
- 2612.19764 is a 128-question paired study; the assignment null has a wide CI that includes small positive effects.
