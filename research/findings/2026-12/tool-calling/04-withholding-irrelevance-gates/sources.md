# Sources - 04 withholding and irrelevance gates

## arXiv:2611.41747 - T-Lens: Explainable Tool-Call Withholding Beyond Uncertainty (2026-11-30)
https://arxiv.org/abs/2611.41747
- "On BFCL, T-Lens stops 52% of inappropriate calls at a 5% false positive rate, compared with at most 37% for label-free baselines at the same rate." (Abstract)
- "The advantage carries over to RelyToolBench and MetaTool: using the same directions, T-Lens prevents 55% and 17% of inappropriate calls, respectively, compared with at most 23% and 13% for baselines requiring no extra model calls." (Abstract)
- "At a matched cost of 5% necessary calls blocked across 14 BFCL configurations, T-Lens prevents 52% of inappropriate calls, compared with 35% for output entropy and 37% for the U-Lens." (Abstract)
- "Rejections that name applicability are correct 76% of the time, while those that name only entropy, general uncertainty, or conflicting evidence are correct 51% of the time." (Section 5)
- Evaluation: "official BFCL v4 single-turn generations and verdicts on 3,035 items ... 1,226 source groups ... calibration 20%, evaluation 40%" (Section 4).

## arXiv:2612.15508 - A List a Model May Read Is Not a Lookup: In-Context Tool Registries Fix Over-Refusal but Not Fabrication (2026-08-22)
https://arxiv.org/abs/2612.15508
- "Putting the complete registry in the context window, together with an explicit statement that it is exhaustive, removes false denial of real tools (71% -> 0% for the base model, 76% -> 5% for its domain fine-tune, p <= 2e-11) - and leaves fabrication of non-existent tools statistically unchanged (43% -> 54%, p = 0.14; 3% -> 5%, p = 0.72)." (Abstract)
- "Across four rounds of contrastive SFT and one DPO round, abstention on plausible fakes plateaus at 4-14% against 43% [33, 52] for the un-specialized base model." (Abstract)
- "The effect reproduces on a second, independently built agent at 14B (46% against 0/109)." (Abstract)
- "A zero-training architectural gate reaching 100% at zero false-refusal cost." (Contributions)

## arXiv:2612.11826 - Orthogonal Scaling in Agentic AI ... 0.8B Small Language Model ... on Safety Guardrails (2026-12-04)
https://arxiv.org/abs/2612.11826
- "Scaling Llama-3 by 70x (1B to 70B) raises Python AST accuracy from 75.0% to 96.2%, yet degrades Live Irrelevance abstention from 67.3% to 40.38%." (Abstract, comparing published BFCL V4 leaderboard scores of 109 external models; not re-run by the authors)
- "leaves missing-parameter abstention at 14.50%." (Abstract)
- Caveat: "working preprint", "preliminary empirical results", local CPU execution of YPipe vs official leaderboard scores.

## arXiv:2604.27233 - Reinforced Agent: Inference-Time Feedback for Tool-Calling Agents (2026-04-29)
https://arxiv.org/abs/2604.27233
- "Our best configuration achieves +5.5% on irrelevance detection (84.9% -> 90.4%), +1.6% on the relevance suite (90.9% -> 92.5%) on BFCL (Table 5), and +7.1% on tau2 Bench (48.7% -> 55.8%; Table 8)." (Results)

## arXiv:2510.07248 - PA-Tool (2025-10-08)
https://arxiv.org/abs/2510.07248
- "The most substantial gains appear in Reliability (up to 17.0%, e.g., Llama3.2-3B: 43.6 -> 60.6%), where models must recognize when no suitable tool exists." (Section 5)
- MetaTool Reliability subtask definition: "Reliability assesses whether models can directly indicate when no suitable tool is available rather than hallucinating." (Section 4.1)

## Local artefact - Rebar BFCL official subset
`/home/eclipse/tmp/bench-w04/bfcl-official-w04-base.json`: irrelevance 229/240 = 95.4%; route 388/400 = 97.0% (12 tool-required cases not routed, the current over-refusal/under-routing budget).
