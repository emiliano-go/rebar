# Sources - 12 inference-time reviewer

## arXiv:2604.27233 - Reinforced Agent: Inference-Time Feedback for Tool-Calling Agents (2026-04-29)
https://arxiv.org/abs/2604.27233
- "Our best configuration achieves +5.5% on irrelevance detection (84.9% -> 90.4%), +1.6% on the relevance suite (90.9% -> 92.5%) on BFCL (Table 5), and +7.1% on tau2 Bench (48.7% -> 55.8%; Table 8)." (Results)
- "Using our Helpfulness-Harmfulness metrics, we find that reasoning models (o3-mini) outperform standard language models as reviewers, achieving a 3:1 benefit-to-risk ratio (36.8% helpfulness, 11.7% harmfulness)." (Results)
- "Reinforced Agent [20] separates the tool-calling agent from a reviewer that checks every provisional call, and shows that reviewers both fix and introduce errors, with harm on up to 14.2% of tasks." (as summarized in 2612.17231)
- "Automated prompt optimization via GEPA provides an additional +1.5-2.8%." (Abstract)

## arXiv:2612.17231 - Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents (2026-12-10)
https://arxiv.org/abs/2612.17231
- "On BFCL Non-Live, our 4B planner matches the reviewer system (91.2 vs. 91.8 relevance, and above the 90.9 of GPT-4o alone) while using 9.5x fewer reviewer calls, 19x less harm (0.6% vs. 11.7%) and a 2.9x higher help : harm ratio (9.1:1 vs. 3.1:1)." (Abstract)

## arXiv:2611.18622 - RGFC (2026-09-17)
https://arxiv.org/abs/2611.18622
- "Repeated feedback improves some grounding metrics but adds substantial token cost and does not consistently improve end-to-end F1." (Abstract, paraphrased in the paper's own wording: "produces smaller, less consistent gains in end-to-end F1")

## arXiv:2611.02978 - CAREFUL-Bench (2026-11-02)
https://arxiv.org/abs/2611.02978
- "A judge-free replay scorer re-scores any logged BFCL run, reproduces BFCL's results on all 800 reference trajectories." (Abstract)
