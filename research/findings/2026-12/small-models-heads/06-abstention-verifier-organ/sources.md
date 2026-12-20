# Sources for 06-abstention-verifier-organ

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.28037 | How Much Can Small Language Models Learn on the Job? Notes, Retrieval and LoRA for Tool Use | 2026-12-17 | https://arxiv.org/abs/2612.28037 |
| 2612.00790 | Latent Tools and Latent Context: Grounding Generation in Deterministic Sources | 2026-12-01 | https://arxiv.org/abs/2612.00790 |
| 2612.17231 | Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents | 2026-12-10 | https://arxiv.org/abs/2612.17231 |
| 2612.11854 | When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents | 2026-12-07 | https://arxiv.org/abs/2612.11854 |
| 2612.25461 | SkipStop: Self-Distilling Whether and How Long to Think without a Verifier | 2026-12-15 | https://arxiv.org/abs/2612.25461 |

## Exact quoted numbers

**2612.28037 SLM on the job**
- Sec. 4.3: "Correct abstention fell by 31 to 75 points for all six models under teaching, and by 30 for LFM2.5 and 63 for Qwen3.5 under judging, all significant."
- Abstract: "Fine-tuning on expert answers also taught every model to call tools when none fits and cost a reasoning model other skills."
- Sec. 5.1: "For the reasoning model, judging was also the only LoRA arm without harm".

**2612.00790 zmem**
- Abstract: "on a private tool table and an engineering handbook the model answers 3/16 and 0/12 correctly without sources, and every wrong answer is fabricated".

**2612.17231 Typed Plans**
- Abstract: "our 4B planner matches the reviewer system (91.2 vs. 91.8 relevance, and above the 90.9 of GPT-4o alone) while using 9.5x fewer reviewer calls, 19x less harm (0.6% vs. 11.7%) and a 2.9x higher help : harm ratio (9.1:1 vs. 3.1:1). LoRA tuning raises relevance to 94.9, and typed IR is broken less by the reviewer than a graph plan (help : harm 9.1:1 vs. 3.7:1)."

**2612.25461 SkipStop**
- Abstract: "thinking that leaves its answer distribution unchanged cannot change its expected accuracy, so a frozen copy of the model can act as a teacher that tells, without reference answers, whether to think and where in the thinking the answer settles"; "a single model generates 40% fewer tokens than thinking mode at nearly the same accuracy"; "only SkipStop saves more than 20% of the thinking tokens on every test while staying within 3 points of thinking mode" in multi-turn code and tool use.

## Notes on reliability
- 2612.28037's abstention measurement is across six models and two feedback regimes - the strongest evidence in this folder.
- 2612.17231 is an LMA final report (student project) with a single evaluation setup; the cost/harm comparison is meaningful but not multi-seed.
- The toy experiment below is mine and is a mechanism check, not evidence about Rebar.
