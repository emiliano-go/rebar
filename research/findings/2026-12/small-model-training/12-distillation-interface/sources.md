# Sources for 12-distillation-interface

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2609.33816 | Dual-Vocabulary Language Model for Cross-Tokenizer Distillation | 2026-09-27 | https://arxiv.org/abs/2609.33816 |
| 2612.03006 | Distilling Language Knowledge Across Generative Processes | 2026-12-02 | https://arxiv.org/abs/2612.03006 |
| 2612.24101 | Reverse-Verify-then-Forward: Building Optimal Synthetic Data for Training Small Language Models on Incremental Clinical Note Generation | 2026-12-15 | https://arxiv.org/abs/2612.24101 |
| 2611.27436 | THRIFTY: Cost-Constrained Reasoning-Data Synthesis for Small Language Models | 2026-11-20 | https://arxiv.org/abs/2611.27436 |

## Exact quoted numbers

**2609.33816**
- Abstract: "different teacher-student tokenizers introduce misalignment in both input tokenization (#1) and output logits (#2)."
- Results: vocabulary overlap ratios with the teacher are about 83.8% and 59.5% for the two students.
- Results: DVLM beats ALM, GOLD, BPM and TokAlign; TokAlign "substantially degrades student performance in cross-tokenizer distillation on challenging reasoning tasks."

**2612.03006**
- Results: at 4B, MMLU 71.4% -> 78.5%, GSM8K 85.8% -> 92.5%, MATH-500 68.2% -> 78.8% over OPDLM.
- Results: "At 4B, CrossDLM exceeds OPDLM on all 12 benchmarks in Table 1."
- Results: 90.73 h vs OPDLM's 87.15 h at the same update budget (4.1% overhead); K=1->4 lowers mean TV from 0.186 to 0.160.

**2612.24101**
- Abstract: "a combined training mix of one-shot notes and backward-verified incremental deltas achieves 0.936 RoBERTa F1 on stepwise fidelity and 0.883 on end-to-end note composition."
- Results: forward notes are preferred in 87.9% of comparisons, while backward notes preserve more one-shot information at every step.
- Results: in the 9-model pairwise tournament, all three fine-tuned 0.6B variants beat the Kimi-K2.5 teacher on one-shot and self-chaining.
- Judge calibration: Qwen-122B distance 0.434 (most calibrated), Qwen-397B 0.666 (least), despite being the second-best generator.

**2611.27436**
- Abstract: "THRIFTY gathers up to 22% more diverse correct trajectories per generation token than both the standard uniform-sampling recipe and the strongest adaptive baseline".
- Results: uniform sampling beats both adaptive bandit baselines in 5 of 9 cells; calibration stage consumes 9-12% of budget.

## Notes on reliability
These are four different tasks (tokenizer distillation, AR-to-diffusion, clinical notes, reasoning data) at 0.6B-4B. The convergence is on mechanism, not magnitude. 2612.24101 uses LLM judges with a calibration analysis, which is better than most but still judge-dependent.
