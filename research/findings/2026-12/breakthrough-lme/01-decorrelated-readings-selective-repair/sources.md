# Sources

1. **2612.21999** - A Second Opinion for Memory: Label-Free Error Stratification and Selective Repair for Long-Term Conversational Agents (DGMA). 14 Dec 2026. https://arxiv.org/abs/2612.21999
   - Abstract: LoCoMo 72.6 -> 80.3; `+1.8` reader stabilization, `+5.9` gated layer; 80.5 after label-informed pruning; LongMemEval `+5.8`; six other readers; label-free edits `-3.5` to `-3.9`.
   - Section 3: `Lambda(w) = P(w | err) / P(w | not err)`; admissible outside `[0.5, 2]`; error 14.5% (agree) vs 70.9% (joint failure); self-agreement on wrong answers 86% vs 92% on right.
   - Section 3: repair gated by `act iff w_trig flags, keep iff w_ver holds`; verifier scope must cover the action's effect scope.
2. **2611.11299** - EASE-KV: Diagnosing the Gap Between Memory Availability and Effective Use. 8 Nov 2026. https://arxiv.org/abs/2611.11299
   - Abstract: causal encoding `+25.0`; allocation 31.2% -> 38.4%; reward contrast 53.0% vs 73.6%.
   - Section 1: recency recovers 19.5 of the 20.9-point text-latent gap; binary groups with zero variance carry no preference.
3. **2611.33687** - Read Before You Use: Improving Visual Memory Utilization in Vision-Language Models (MemRU). 25 Nov 2026. https://arxiv.org/abs/2611.33687
   - Abstract: Read SFT for evidence reading, Use GRPO for downstream utilization; 8B model generalizes across three unseen memory systems, outperforms Qwen3-VL-32B, approaches GPT-5-mini.
4. **2608.11922** - LODESTAR: Robust Entropy-Based Answer Selection in Retrieval-Augmented Generation. 12 Aug 2026. https://arxiv.org/abs/2608.11922
   - Abstract: entropy selection mean F1 0.4769 -> 0.5148; LODESTAR 0.5339, macro EM 0.4136; misleading reads 26.0% vs 30.3%.
5. **2610.13821** - Can Language Models Learn When to Abstain? Policy Learning and Calibrated Answer Selection. 9 Oct 2026. https://arxiv.org/abs/2610.13821
   - Abstract: TriviaQA coverage 20.2 -> 30.9, error 23.0 -> 14.5; NQ-Open below always-abstain.
6. **2606.13685** - The Coin Flip Judge? Reliability and Bias in LLM-as-a-Judge Evaluation. 23 Apr 2026. https://arxiv.org/abs/2606.13685
   - Abstract: pairwise flips 13.6%, 28% of questions above 20%, cross-judge agreement 76% (kappa 0.51), 11 repeated trials for 95% majority recovery.
7. Local probe - `probe.py` in this folder, run on `research/lme_llm_judge/qa_bench_main_full_local.json` and `per_case_pass1.csv` (120 independently judged cases). CPU, Python standard library only.
