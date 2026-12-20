# Sources - 11 tool-effect knowledge

## arXiv:2610.35981 - Small agents should know what their tools do (2026-10-26)
https://arxiv.org/abs/2610.35981
- "On Qwen3-4B, supervised fine-tuning (SFT) raises task success from 53% to 99% in distribution, from 52% to 81% on a held-out split with unseen task kinds and distractor tools, and from 74% to 83% on an unseen online-shopping domain, with about a third of the output tokens." (Abstract)
- "The gains carry over to three model families, lifting Qwen3-1.7B, Phi-4-mini and Falcon3-3B from 4-25% to 69-99% in distribution and by 26 to 55 points on the held-out splits." (Abstract)
- "On the Berkeley Function-Calling Leaderboard (BFCL) the adapter matches the base model's live accuracy and raises multi-turn accuracy from 21.9 to 26.6, and a recipe with near-miss declines lifts the BFCL average above the base model's (70.0 against 68.7) while matching its irrelevance detection." (Abstract)
- "Refusal templates in widely used public tool-use corpora teach a small model not to call tools, cutting BFCL non-live accuracy from 88.0 to 31.4, and filtering them restores 84.8." (Abstract)
- Method: "A compiler-style trace optimizer with footprint-based legality, and a taxonomy of 19 negative classes derived from its diffs, from rule perturbations and from policy checks, each mapped to the BFCL categories it should affect." (Section 3.5)

## arXiv:2611.02978 - CAREFUL-Bench (2026-11-02)
https://arxiv.org/abs/2611.02978
- "Effect declarations for all 128 functions are inferred by executing each function in BFCL's own simulators and diffing the state (read or write, idempotent or not, footprint); the remaining judgment, which writes are destructive, is made by four annotators ... (Fleiss' kappa = 0.75)." (Abstract)
- "The leader loses 14.5 points to unrequested destructive calls, and surplus steps account for 2-28% of all input tokens." (Abstract)

## arXiv:2612.15508 - A List a Model May Read Is Not a Lookup (2026-08-22)
https://arxiv.org/abs/2612.15508
- "The information is present, legible and declared complete, and the model does not use it for the one operation that requires it. A list a model may read is not a lookup." (Abstract)

## arXiv:2612.15536 - Scaling Enterprise Cloud Agents to Thousands of APIs (2026-08-30)
https://arxiv.org/abs/2612.15536
- "Improves full-success rate from 68% to 77% ... while reducing total token usage by 54.1%, median latency by 43.3%, LLM calls by 37.8%, and tool errors by 52.4%." (Abstract)
