# A second opinion helps only below the verifier-noise crossover

## Claim

Adding a decorrelated view is not free accuracy. The agreement gate answers only when both views agree, so its error is the share of agreed answers that are jointly wrong. Under independent errors that error beats the better single view **only if the second view is better than chance** (error < 0.5), regardless of how good the first view is. Positive error correlation makes the requirement stricter. A weak second view can therefore make the gate worse than simply trusting the strong view - and it costs tokens. View count and view choice should be planned from measured error rates and correlations, not from the intuition that more readings are better.

## Mechanism

- Let p1, p2 be view error rates and p11 the joint error. On the agreed set the error is `p11 / (p11 + q11)` where q11 is the joint success. Under independence `p11 = p1 p2` and `q11 = (1-p1)(1-p2)`, so agreement beats view 1 iff `p2 < 0.5`.
- Positive error correlation raises p11 and lowers the value of agreement. With rho = 0.3 the crossover p2* falls from ~0.5 to 0.435-0.48 (simulation below).
- Verifier-guided search shows the same shape: over-aggressive pruning with a noisy verifier can be worse than no pruning, and VGSC (stochastic acceptance, two verifier signals) beats deterministic beam (63.1 vs 60.7 average accuracy).
- Verification beats voting only while the verifier is stronger than the generator's own consistency signal (2611.38395).
- Panels are not automatically better than one calibrated judge; aggregate agreement hides subpopulation failures (sibling `eval-continual/04`).
- Budget allocation under imperfect verifiers has an exact planning formula: SPLIT lands within 0.02-0.8 points of the best allocation in hindsight while every fixed rule tested loses at least 2.5 points in some setting, and the formula explains when more judge calls *lower* precision (2610.23255).
- Imperfect verifiers also teach: models trained against biased verifiers acquire latent susceptibility to reward hacking that static accuracy does not reveal (2612.10167), and the effect depends on gradient geometry and on how errors are shared across prompts (2612.24033, 2611.13218).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| Local simulation (`sim.py`) | p1=p2=.3, rho=0: agreement error .155 vs .300 single. rho=.3: .195. p1=.3, p2=.6, rho=0: .391 vs .300 (worse). p1=.4, p2=.7: .609 vs .400. |
| Local simulation, crossover | Under independence p2* = .495 for p1 in {.2,.3,.4}; at rho=.3, p2* = .435 / .455 / .480. |
| 2610.23255 SPLIT | Exact submit-correct formula under accept/reject and top-score selection; within 0.02-0.8 points of the best hindsight allocation across 7 benchmarks, 26 models, 175 agent systems; fixed rules lose >= 2.5 points somewhere. |
| 2611.06606 via sibling `cross-domain/04` | VGSC 63.1 average vs 60.7 strongest non-VGSC and 59.4 weighted self-consistency; removing either verifier signal lowers accuracy. |
| 2611.38395 | Verification beats voting only when the verifier is stronger; strong checker +8-15, self-check -3. |
| Sibling `eval-continual/04` | Majority-vote judge panels can trail one calibrated judge. |
| 2612.10167 / 2612.24033 / 2611.13218 | Latent reward-hacking susceptibility under biased verifiers; gradient geometry matters; cross-prompt error sharing can move true accuracy by up to 38 points between equally error-removing patches. |

## Recurring pattern and effect sizes

- Agreement gain: 14.5 points at p=.3/.3 under independence; zero at p2=.5; negative above.
- Positive correlation: shrinks the admissible second-view region by ~10-15% at rho=.3.
- Verifier-guided selection: +2.4 points when the verifier is good, negative when it is over-trusted.
- Budget planning: up to 2.5+ points lost by fixed rules.

## Contradictions and limits

- The independence model is an idealization; real views have correlated errors, which makes the crossover stricter, not looser.
- Agreement gating throws away coverage; a better policy may use a strong view's answer when the weak view abstains (a cascade), rather than requiring agreement.
- The simulation assumes binary errors and a symmetric gate; multi-class answers and partial credit differ.
- Reward-hacking results are from training regimes; Rebar's selector is small and mostly inference-time.

## Transfer to Rebar

**Organ:** before adding a view, measure its marginal error rate p2 and its error correlation with the incumbent. Admit it only if `p2 < 0.5` and the predicted agreement error improves by a pre-registered margin. Otherwise route the weak view to a *repair* role (it can flag disagreement) instead of an agreement lock.

**Policy:** use a cascade, not a unanimous panel:

1. If the strong view answers with high authority, accept.
2. If the strong view abstains, the weak decorrelated view may answer under a stricter verifier.
3. If both answer and disagree, abstain or repair; never majority-vote two views.

**Expected effect:** avoids the measured failure mode of over-pruning with a noisy verifier and keeps the 2.8% error of the agree tier without paying for views that cannot improve it.

**Risks:** correlation estimates are noisy at 120 cases; use type-level pooling and report intervals.
