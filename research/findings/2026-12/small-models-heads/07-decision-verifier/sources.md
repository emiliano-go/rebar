# Sources for 07-decision-verifier

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.17231 | Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents | 2026-12-10 | https://arxiv.org/abs/2612.17231 |
| 2612.25461 | SkipStop: Self-Distilling Whether and How Long to Think without a Verifier | 2026-12-15 | https://arxiv.org/abs/2612.25461 |
| 2608.27729 | Below the Noise Floor: Bimodal Seed Collapse and Distinct Failure Modes in Small-Model Knowledge Distillation | 2026-08-27 | https://arxiv.org/abs/2608.27729 |

## Exact quoted numbers

**2612.17231 Typed Plans**
- Abstract: "our 4B planner matches the reviewer system (91.2 vs. 91.8 relevance, and above the 90.9 of GPT-4o alone) while using 9.5x fewer reviewer calls, 19x less harm (0.6% vs. 11.7%) and a 2.9x higher help : harm ratio (9.1:1 vs. 3.1:1). LoRA tuning raises relevance to 94.9, and typed IR is broken less by the reviewer than a graph plan (help : harm 9.1:1 vs. 3.7:1)."

**2612.25461 SkipStop**
- Abstract: "thinking that leaves its answer distribution unchanged cannot change its expected accuracy, so a frozen copy of the model can act as a teacher"; "a single model generates 40% fewer tokens than thinking mode at nearly the same accuracy"; "only SkipStop saves more than 20% of the thinking tokens on every test while staying within 3 points of thinking mode."

**2608.27729 Below the Noise Floor**
- Abstract: "(i) per-seed standard deviation ranges from 2.8 to 48.7 percentage points, swallowing every claimed KD gain below five points; (ii) three of seven KD variants exhibit bimodal collapse, with at least one in three to five seeds falling below 55% accuracy".

## Notes on reliability
- 2612.17231 is a student final report with one main evaluation; numbers are promising but not independently replicated.
- SkipStop is a single paper with a clean conceptual argument (frozen teacher, distribution comparison); the mechanism is verifiable in principle.
