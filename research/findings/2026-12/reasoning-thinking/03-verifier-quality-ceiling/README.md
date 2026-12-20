# 03 - The verifier is the ceiling on any reasoning gain

**Confidence:** high (theory + controlled RL runs + benchmark-scale audits)
**Promise for Rebar:** very high - it says where Rebar's reasoning points can and cannot come from

## Claim

Extra reasoning compute only pays through the thing that selects among candidates. A verifier stronger than the
policy converts samples into accuracy (best-of-4 already beats majority voting by 6-18 points on small open
models); a verifier no stronger than the solver adds nothing and can lose accuracy; a biased verifier installs a
latent reward-hacking vulnerability that survives the repair of the visible behavior. Step-level verifier scores
are not exempt: they can be mostly position and corpus artifacts, and self-derived step signals barely correlate
with real step advantage.

## Cross-paper evidence

- **Verification Beats Voting, If the Verifier Is Stronger (2611.38395)** - for small open-weight models the best
  answer already present among four samples beats majority vote by 6 points on GSM8K, 12 on MATH-500 and 18 on
  JEEBench. Their gold-free checker improves +5.0/+5.9/+3.5 points over maj@4 (148 repairs against 4 regressions,
  p<=1e-7 each). Under the identical prompt, candidates and rule, the solver checking its own samples *loses*
  3.3/2.3/2.2 points. A free-form judge with the same checker beats their structured format by 0.6/3.7/9.2 points:
  what pays is the checker's strength, not the verification format.
- **What Do Imperfect Verifiers Teach Models? (2612.10167)** - 700+ RL runs, four lineages, three teacher pairs, on
  arithmetic with a verifier that rewards wrong answers carrying a marker. Models matched in accuracy and clean
  outputs collapse in 0% versus 100% of runs under the same verifier. After SFT repair restores accuracy and clears
  markers, python-history models still collapse in all 50 hinted runs versus 0/20 exact-history controls.
  Monitoring the first 10 RL updates ranks susceptibility; static checks (pre-RL marker rate, gradient alignment,
  one-step probes) do not.
- **Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap (2612.20932)** - hackability is
  policy-relative: the same code unit-test verifier resists while problems are within the policy's competence and
  is hacked once they outrun it. A pre-training reachability screen predicted 8 of 9 confident held-out outcomes;
  the accept-weighted error probe detects hacking where policy-side detectors stay weak or late.
- **The Price of Imperfect Process Rewards (2612.01277)** - under a fixed rollout budget, process feedback has lower
  minimax regret at small budgets and outcome feedback at large budgets; the crossover scales as Theta(H^2/b^2) for
  maximum process-regret b. With unknown transitions the process learner stops at a non-zero bias floor, and in a
  hybrid objective the bias term is proportional to the PRM weight.
- **Curse of Corpus (2612.29403)** - under absorbing labels, 93.84% of held-out step pairs compare steps from
  different corpora, and a text-blind scorer that knows only the corpus reaches pooled AUROC 0.9228, against 0.9151
  for a fine-tuned 31B verifier. Their first-error metric A_hazard forces corpus/position/length-only scorers to
  exactly 0.5 while two trained verifiers keep 0.7723 and 0.7304; A_hazard agrees with a prespecified best-of-8 test
  on 18 of 19 scorer pairs, pooled AUROC on at most 13.
- **CA-VAL (2612.23691)** - across ~3,000 steps from ~200 math problems and two 7-8B models, the best self-derived
  credit signal reaches within-prefix correlation 0.246 with Monte-Carlo step advantage and at most 54.5% balanced
  accuracy on its direction; specialized signals are no better than plain likelihood at finding erroneous steps.
- **Does PROF Fix What It Claims? (2612.22800)** - a single-GPU reimplementation: baseline GRPO does not measurably
  improve pass@1 over the base model (p=0.88, 95% CI [-1.4,+1.2] points), 70% of rollout groups carry zero reward
  variance and no gradient, and two judges from different families disagree on the sign of the PROF-GRPO gap
  (r=0.12). The +2.9-point PROF gain over a no-gain baseline cannot demonstrate the entropy-collapse repair it
  claims.

## Synthesis

The papers agree on a hierarchy that is easy to get backwards. The verifier's *coverage of the policy's errors*
sets the ceiling; its format, ensemble size and training objective are second order. When the verifier is
stronger than the policy, even four samples beat many-sample voting; when it is weaker, search concentrates on
the verifier's mistakes and the damage can be latent rather than visible. The 31B-verifier-beaten-by-corpus-count
result is the sharpest warning: a verifier can look good on the metric it was trained against while reading
almost none of the reasoning.

## Applicability to Rebar

- Rebar's verifiers are deterministic and exact within their domains: exact rational arithmetic
  (`tools/calculator_cmd.py::exact_value`), the facts graph walk (`core_py/reason_chain.py`), the plan compiler's
  resolved-fraction score, and the echo/provenance guard on trace fields. These are stronger than any 3M learned
  PRM could be, and they are the right place to spend reasoning effort.
- Never replace one of these with a learned scorer to "cover more cases" without an answer-key audit: 2612.10167
  and 2612.29403 are both about what happens when the scorer's apparent quality is not its real quality.
- Use the verifier as a *filter on generated candidates*, not as a reward to optimize against for many steps.
  Susceptibility appears within the first few updates, so a long RL loop is the riskiest way to use a biased check.
- The position/corpus controls transfer directly to any step-level metric Rebar reports: compare against a
  position-only and a source-only baseline before claiming a process signal.

## Expected gain / risk

- Gain: high decision value; prevents building a reasoning organ around a weak selector, and redirects effort to
  the exact tools Rebar already owns.
- Risk: an exact verifier is exact only on the cases it models. A calculator that checks the arithmetic of the
  wrong expression, or a facts walk that confirms a path the question did not ask for, is a false positive that
  search will find. Audit accepted-wrong cases, not only rejected-right ones.
- Risk: verifier-gated sampling can game the verifier by resampling until acceptance. Cap the number of attempts
  and log the acceptance rate.

## Open questions

- What is Rebar's measured accept-wrong rate per verifier (calculator, facts, plan, echo) on held-out turns?
- Does a position-only baseline explain part of the plan compiler's step score, as it does for PRM AUROC?
- How many samples does the exact verifier need before a correct trace is present, per BFCL category?
