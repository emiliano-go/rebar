# Sources

1. Local simulation - `sim.py` in this folder (bivariate probit, numpy + stdlib). Agreement-gate error vs best single view for p1 in {.2,.3,.4}, p2 in {.2,.3,.4,.5,.6,.7}, rho in {0,.3}.
2. **2610.23255** - Sample, Mix, or Verify? Allocating Test-Time Compute under Imperfect Verifiers (SPLIT). 16 Oct 2026. https://arxiv.org/abs/2610.23255
   - Abstract: exact formula for submit-correct probability under accept/reject and top-score selection; within 0.02-0.8 points of the best hindsight allocation; every fixed rule tested loses >= 2.5 points in some setting; explains when more LLM judges lowers precision.
3. Sibling scan - `research/findings/2026-12/cross-domain/04-verifier-guided-fusion/README.md`
   - VGSC 63.1 vs 60.7 strongest non-VGSC and 59.4 weighted self-consistency; over-aggressive pruning with a noisy verifier can be worse than none.
4. **2611.38395** - Verification Beats Voting, If the Verifier Is Stronger (ESV). 28 Nov 2026. https://arxiv.org/abs/2611.38395
   - Strong checker +8-15, self-check -3, structured form loses to free-form (as recorded in the sibling QA scan).
5. Sibling scan - `research/findings/2026-12/eval-continual/04-panels-not-better/README.md`
   - Majority-vote judge panels can trail one calibrated judge; agreement hides subpopulation failures.
6. **2612.10167** - What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking. 7 Dec 2026. https://arxiv.org/abs/2612.10167
   - Abstract: models matched in accuracy can collapse in 0% vs 100% of runs under the same imperfect verifier; susceptibility is hidden from static accuracy.
7. **2612.24033** - Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry. 15 Dec 2026. https://arxiv.org/abs/2612.24033
   - Abstract: with systematic verifier errors, confusion-matrix statistics are insufficient; gradient geometry improves prediction.
8. **2611.13218** - Wrong the Same Way: Cross-Prompt Sharing Both Suppresses and Amplifies Reward Hacking in RLVR. 9 Nov 2026. https://arxiv.org/abs/2611.13218
   - Abstract: two patches removing equally many errors can differ by up to 38 points of true accuracy depending on how errors are shared across prompts.
