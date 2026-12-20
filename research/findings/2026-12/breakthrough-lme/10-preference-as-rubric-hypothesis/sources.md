# Sources

1. **2604.17886** - Latent Preference Modeling for Multi-Session Personalized Tool Calling (PRefine). 20 Apr 2026. https://arxiv.org/abs/2604.17886
   - Abstract: MPT benchmark, 4,695 instances over 459 multi-session histories; preference Recall/Induction/Transfer; PRefine maintains a textual hypothesis revised by generate-verify-refine; only method to surpass full-history prompting on Preference Transfer.
2. **2605.31545** - Preference-Aware Rubric Learning for Personalized Evaluation (PARL). 29 May 2026. https://arxiv.org/abs/2605.31545
   - Abstract: rubric induction from raw histories, self-validation, discriminative RL contrasting user-authored and model responses.
3. **2604.13029** - Visual Preference Optimization with Rubric Rewards (rDPO). 14 Apr 2026. https://arxiv.org/abs/2604.13029
   - Abstract: instance-specific rubric checklists; rubric filtering 82.69 vs 81.14 base vs 75.82 outcome filtering; 30B-A3B judge close to GPT-5.4 on reward benchmarks.
4. **2602.13576** - Rubrics as an Attack Surface: Stealthy Preference Drift in LLM Judges (RIPD). 14 Feb 2026. https://arxiv.org/abs/2602.13576
   - Abstract: benchmark-compliant rubric edits shift judge preferences; up to 9.5% (helpfulness) and 27.9% (harmlessness) target-domain accuracy reduction; bias propagates into post-training.
5. **2610.29491** - RubricOpt: Self-Revision of Semantic Rubrics for Preference Optimization. 21 Oct 2026. https://arxiv.org/abs/2610.29491
   - Abstract: policy revises its rubric during DPO, rubric removed at evaluation; gains and regressions vary; matched continuation shows mixed incremental effects.
6. **2601.08654** - Rulers. 13 Jan 2026. https://arxiv.org/abs/2601.08654
   - Abstract: criteria transfer; fixed rubric, evidence-grounded structured judgments, calibration to human score boundaries.
7. `research/lme_llm_judge/REPORT.md` - 20 sampled preference cases: independent judge 16/20, rubric proxy 12/20, mean coverage .525, 13/28 criteria hit, cross-tab 11/1/5/3.
