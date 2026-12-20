# Sources

1. Sibling scan - `research/findings/2026-12/memory-organs/07-fast-judge-gate/README.md`
   - Decision model AUC 0.942 vs 0.900/0.853 for LLMs, 3-11x faster; multiple-testing bound `-ln(1-alpha)/N`; 5% at N=8 grows to 84-100% at N=2048; conformal gate 3-6% on LME.
2. **2611.06806** - Measuring Risk, Not Harm: Detecting Psychological Harm Risk Factors in LLM Conversations. 4 Nov 2026. https://arxiv.org/abs/2611.06806
   - Abstract: classifier-judge cascade macro precision 0.86, recall 0.76, F1 0.79; 97.1% fewer LLM-judge calls on WildChat than direct judging.
3. Sibling scan - `research/findings/2026-12/eval-continual/04-panels-not-better/README.md`
   - Majority-vote judge panels can trail one calibrated judge; aggregate agreement hides subpopulation failures.
4. Sibling scan - `research/findings/2026-12/eval-continual/02-validate-the-instrument/README.md`
   - Raw judge numbers are biased and overconfident; correct with per-class error rates on blinded human labels.
5. **2606.13685** - The Coin Flip Judge? 23 Apr 2026. https://arxiv.org/abs/2606.13685
   - Abstract: pairwise flips 13.6%; 11 repeated trials for 95% majority recovery.
6. **2610.23255** - SPLIT. 16 Oct 2026. https://arxiv.org/abs/2610.23255
   - Abstract: exact allocation formula under imperfect verifiers; fixed rules lose >= 2.5 points somewhere; more LLM judges can lower precision.
7. Local probe - finding 01's `probe.py`: local judge precision .977, recall .729, Lambda 0.02.
