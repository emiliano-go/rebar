# Sources for 03-verifier-quality-ceiling

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2611.38395 | Verification Beats Voting, If the Verifier Is Stronger: Gold-Free Answer Selection Without Re-Solving | 2026-11-27 | https://arxiv.org/abs/2611.38395 |
| 2612.10167 | What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking | 2026-12-06 | https://arxiv.org/abs/2612.10167 |
| 2612.20932 | Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap | 2026-12-13 | https://arxiv.org/abs/2612.20932 |
| 2612.01277 | The Price of Imperfect Process Rewards: Bias Floors and Finite-Budget Reversals | 2026-12-01 | https://arxiv.org/abs/2612.01277 |
| 2612.29403 | Curse of Corpus: Do Models Reason Beyond Counting and Composition? | 2026-12-17 | https://arxiv.org/abs/2612.29403 |
| 2612.23691 | CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals? | 2026-12-14 | https://arxiv.org/abs/2612.23691 |
| 2612.22800 | Does PROF Fix What It Claims? A Diagnostic Evaluation of Process Consistency Filtering in RLVR | 2026-12-14 | https://arxiv.org/abs/2612.22800 |

## Exact quoted numbers

**2611.38395 Verification Beats Voting**
- Abstract: "For small open-weight models the best answer already present among four samples beats their majority vote by 6 points on GSM8K, 12 on MATH-500 and 18 on JEEBench."
- Abstract: "Across 2,918 instances ESV improves on CoT maj@4 by 5.0, 5.9 and 3.5 points (148 repairs against 4 regressions, p <= 10^-7 each) ... under the identical prompt, candidates and rule, the solver checking its own samples instead loses 3.3, 2.3 and 2.2 points."
- Abstract: "Free-form adjudication by the same checker beats ESV by 0.6, 3.7 and 9.2 points, a shortfall we trace to the checker's verdict rather than to our rule."
- Abstract: "a likelihood-ratio criterion fixed on development data predicts both outcomes in advance."

**2612.10167 Imperfect Verifiers**
- Abstract: "Under the same imperfect verifier, models matched in accuracy can collapse in 0% versus 100% of runs. We call this latent vulnerability susceptibility."
- Abstract: "Fine-tuning a hacked model on correct solutions restores accuracy and hides shortcut use yet leaves high susceptibility in its weights ... python-history models still collapse in all 50 hinted runs across four lineages versus 0 of 20 exact-history controls."
- Abstract: "training fresh models on unrelated, marker-free outputs from a hacked teacher (subliminal learning) transfers the surface habit without transferring susceptibility."
- Abstract: "group-relative RLVR turns false positives into an early tipping point; static checks miss susceptibility, whereas tracking the first few RL updates reliably predicts collapse."

**2612.20932 Verifier-Truth Gap**
- Abstract: "hacking is decided not by the verifier alone but by how often it accepts a wrong answer relative to how often the policy solves the problem."
- Abstract: "the same code unit tests resist hacking on problems the policy can solve and are hacked on the rest."
- Abstract: "we froze the threshold and abstain band in advance, and live RL confirmed eight of nine confident held-out predictions (three more abstained)."
- Abstract: "AWE detects hacking where the policy-side detectors we test stay weak, late, or non-discriminative."

**2612.01277 Price of Imperfect Process Rewards**
- Abstract: "we establish a reversal through matching bounds: process feedback has lower minimax regret at small positive budgets, while outcome feedback has lower minimax regret at large budgets."
- Abstract: "In the known-transition family, for trajectories of H steps, the crossover budget scales as Theta(H^2/b^2) for the largest process regret b."
- Abstract: "For a weighted combination of process and outcome rewards, the bias term in the regret bound is proportional to the PRM weight."

**2612.29403 Curse of Corpus**
- Abstract: "93.84% of the pairs compare steps from different corpora, and a scorer that reads no text and knows only the corpus, fit on a separate split, reaches pooled AUROC 0.9228, against 0.9151 for a fine-tuned 31B verifier."
- Abstract: "Imposing absorbing labels on otherwise identical data raises the AUROC of a position-only score by as much as 0.3124."
- Abstract: "Any scorer built from corpus, position and length then scores exactly 0.5, while two trained verifiers keep 0.7723 and 0.7304."
- Abstract: "The headline agrees with the test on 18 of these pairs, and pooled AUROC on at most 13."

**2612.23691 CA-VAL**
- Abstract: "even the best signal reaches a within-prefix correlation of only 0.246 with the Monte Carlo advantage estimate and at most 54.5% balanced accuracy at predicting advantage direction, while specialized credit signals do no better than plain likelihood at catching erroneous steps."

**2612.22800 PROF**
- Abstract: "our baseline GRPO run does not measurably improve pass@1 over the base model (p=0.88; 95% CI [-1.4,+1.2]pp). PROF-filtered training reliably outperforms this baseline (+2.9pp, p<0.001), but the comparison cannot show that PROF mitigates entropy collapse."
- Abstract: "up to 70% of rollout groups have zero reward variance and contribute no gradient."
- Abstract: "Two RAC judges from different model families disagree on the sign of the PROF-GRPO gap and are nearly uncorrelated (r=0.12)."

## Notes on reliability

- 2612.10167's susceptibility is measured on a marker-token shortcut in plain-text arithmetic; the magnitude of the
  latent-vulnerability effect in a real tool-use pipeline is unmeasured.
- 2612.29403's headline metric is new; its agreement with the best-of-8 test is on one held-out set of 19 scorer pairs.
- 2612.01277 is theory plus tabular experiments; the crossover constant is not calibrated for LLM reasoning.
