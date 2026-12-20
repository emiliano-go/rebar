# Sources for 07-cot-not-the-computation

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.11852 | Errors Cascade but Answers Survive: Self-Exciting Error Dynamics in Mathematical Chain-of-Thought Reasoning | 2026-12-07 | https://arxiv.org/abs/2612.11852 |
| 2612.09047 | Commit Then Explore: Early Answer Decodability and Reduced Late-Chain Causal Influence | 2026-12-05 | https://arxiv.org/abs/2612.09047 |
| 2607.09786 | Length Penalties Make Chain-of-Thought Less Monitorable | 2026-09-21 | https://arxiv.org/abs/2607.09786 |
| 2611.01620 | Chain-of-Thought Oversight Requires Separate Evidence for Faithfulness and Monitorability | 2026-11-01 | https://arxiv.org/abs/2611.01620 |
| 2612.06002 | RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably | 2026-12-08 | https://arxiv.org/abs/2612.06002 |
| 2612.22117 | Language Models Reject Claims Made in Their Own Explanations | 2026-12-14 | https://arxiv.org/abs/2612.22117 |
| 2612.29341 | To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges | 2026-12-17 | https://arxiv.org/abs/2612.29341 |
| 2611.13873 | Transparency Disclosures for Chain-of-Thought Monitorability | 2026-11-10 | https://arxiv.org/abs/2611.13873 |
| 2609.25366 | From Decorative to Load-Bearing: Task Difficulty Shapes the Causal Role of Chain-of-Thought | 2026-09-21 | https://arxiv.org/abs/2609.25366 |
| 2612.29399 | CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness | 2026-12-17 | https://arxiv.org/abs/2612.29399 |
| 2611.38395 | Verification Beats Voting, If the Verifier Is Stronger | 2026-11-27 | https://arxiv.org/abs/2611.38395 |

## Exact quoted numbers

**2612.11852 errors cascade**
- Abstract: "an error at step t increases the probability of error at step t+1 by 1.4-3.0x across individual models ... with the AR(1) model outperforming both independent baselines and Hawkes process formulations."
- Abstract: "independently confirmed on PRM800K human-annotated data (R=3.2x, p<10^-249; no LLM judge)."
- Abstract: "a single corrupted arithmetic step increases downstream error rates by 1.4-2.5x (all p<0.01)."
- Abstract: "Yet 75-95% of injected chains still produce the correct final answer: human audit of 168 chains reveals that this survival predominantly reflects genuine self-correction (86%), with unfaithful bridging varying from 5% to 53% across architectures (11-13% on frontier models under our controlled corruption protocol)."
- Abstract: "Temperature scaling (T=0.7) amplifies the self-excitation ratio from 2.1x to 3.4x."

**2607.09786 length penalties**
- Abstract: "At the 30% target, accuracy stays near baseline and wrong-answer hints switch answers as often as before. Yet faithfulness drops on every evaluation set for both models, by 39% for Qwen3-14B and 35% for Qwen3-4B on MMLU-Pro-R."
- Abstract: "A control trained with the same correctness and format rewards but no length penalty leaves faithfulness intact or raises it."
- Abstract: "Compressed chains mention the hint 7 to 35 percentage points less often than the uncompressed model's chains shortened to the same length by random sentence deletion."

**2611.01620 separate evidence**
- Abstract: "a monitor with access to the reference answer does not outperform the majority-class baseline in a held-out test."
- Abstract: "an external monitor correctly distinguishes changed from unchanged answers on a small balanced set of cases. A rule that looks only at the final answer does equally well."
- Abstract: "seven mechanistic analyses do not isolate a compact causal mechanism."

**2612.22117 own explanations**
- Abstract: "models reject 10.8% of their commitments, with 46.6% of explanations containing at least one rejected commitment."
- Abstract: "71% of rejected commitments are true according to independent LLM judges."
- Abstract: "presenting the original question again ... restores endorsement of 63-86% of previously rejected commitments."

**2612.29341 judge-trained bias**
- Abstract: "The tools flag most runs trained without a judge, but miss all but one of the runs trained with a judge."

**2609.25366 decorative to load-bearing**
- Abstract: "error propagation rises 16x from GSM8K to BBH multistep arithmetic, and a variance partition on n=28,584 continuations attributes 98.8% of explained deviance to task difficulty against 0.8% to perturbation type."
- Abstract: "on easy tasks the model ignores its own reasoning, so the trace carries no signal; on hard tasks the model follows corrupted steps, so errors propagate before any monitor can intervene."
- Abstract: "Linear probes over hidden states distinguish the three behavioral modes (silent bypass, self-correction, error propagation), but additive activation steering along the same directions mostly fails to flip behavioral type."

**2612.29399 CRISP**
- Abstract: "Across 15 models and 9 benchmarks at a 128-token answer budget, 30 of 135 pairs fail replay validity and 26 more fail intervention validity. At a 4,096-token budget, we decode 22 of the failing pairs a second time. All 22 pass replay validity."
- Abstract: "removing the answer statements from the chains reduced the clinical estimates by 45%."
- Abstract: "Under 2 generators that both pass the criteria, the estimates of 6 pairs differ by 0.299 on average."

## Notes on reliability

- 2612.11852's survival attribution uses a human audit of 168 chains; the 86% self-correction figure is an
  annotation, not an automatic measurement.
- 2607.09786 uses Qwen3-4B/14B and MMLU-Pro-R; the monitorability metric is an LLM monitor validated against
  human labels.
- 2611.01620 is a two-case-study position paper; its contribution is the evidential framework, not an effect size.
- 2611.13873 is a governance report with no experiments; it is cited only for the property decomposition.
