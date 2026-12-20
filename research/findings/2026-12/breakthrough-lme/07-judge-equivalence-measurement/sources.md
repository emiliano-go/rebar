# Sources

1. **2606.13685** - The Coin Flip Judge? Reliability and Bias in LLM-as-a-Judge Evaluation. 23 Apr 2026. https://arxiv.org/abs/2606.13685
   - Abstract: pairwise flips 13.6%, 28% of questions above 20%, one at 56%; first-position bias 72% (p=0.024); cross-judge agreement 76% (kappa 0.51); 11 repeated trials for 95% majority recovery, 15 for high-variance questions.
2. **2611.25588** - Rubric Semantics or Numerical Priors? Auditing Scale-Direction Bias in LLM Judges. 19 Nov 2026. https://arxiv.org/abs/2611.25588
   - Abstract: 7 judges x 5 benchmarks; semantic faithfulness violated; floor normalization; bidirectional anchor averaging.
3. **2611.16300** - SAGE-QA: Semantic-Aware, Grounded Evaluation for Closed-Context Question Answering on SQuAD 2.0. 12 Nov 2026. https://arxiv.org/abs/2611.16300
   - Abstract: EM can reflect paraphrase rather than error; SES and RVS tiers; frontier EM 85.21/86.66; fine-tuned open 90.94/87.47/94.24.
4. **2608.24258** - Beyond Accuracy: A Dual-Judge Evaluation Protocol for Vision-Language Models in Legally Grounded Tasks. 25 Aug 2026. https://arxiv.org/abs/2608.24258
   - Abstract: quality vs binary equivalence judge; point-biserial r=0.644; Type-II pattern 8.0% of 4,680 evaluations.
5. **2606.02640** - D-Judge: Disrupting Multi-Turn Jailbreaks using Semantics-Preserving Output Rewriting. 31 May 2026. https://arxiv.org/abs/2606.02640
   - Abstract: semantics-preserving rewrites misalign the attacker judge's feedback signal.
6. **2605.26156** - Turning Bias into Bugs: Bandit-Guided Style Manipulation Attacks on LLM Judges (BITE). 24 May 2026. https://arxiv.org/abs/2605.26156
   - Abstract: >65% attack success; 1-2 points on a 9-point scale while preserving semantic equivalence.
7. **2606.16541** - The Faithfulness Gap: Certifying Semantic Equivalence Between Natural-Language and Formal Mathematical Statements. 15 Jun 2026. https://arxiv.org/abs/2606.16541
   - Abstract: 89.6% drift detection at 3.0% false positives vs 41.2% typecheck and 63.3% LLM judge; decoding reduces drift 47%.
8. **2601.08654** - From Rubrics to Reliable Scores: Evidence-Grounded Text Evaluation with LLM Judges (Rulers). 13 Jan 2026. https://arxiv.org/abs/2601.08654
   - Abstract: criteria transfer; fixed rubric specification, evidence-grounded execution, calibration to human score boundaries.
9. **2608.30258** - Stratified Consistency Distillation for Natural Language Formalization. 31 Aug 2026. https://arxiv.org/abs/2608.30258
   - Abstract: cluster K translations by semantic equivalence; majority vote / judge / unification by entropy.
10. Local audit - 29 rows of `per_case_pass1.csv` with independent judge yes and EM 0, categorized by lexical containment, number overlap and F1.
