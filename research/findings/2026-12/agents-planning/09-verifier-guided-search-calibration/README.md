# 09 - Verifier-guided search: keep diversity, match granularity, calibrate the instrument

**Claim.** A verifier improves search only under three conditions: it is calibrated enough that its ranking beats chance at the margin, the search keeps multiple trajectories instead of deterministically maximising a noisy score, and the verification granularity (outcome vs step) matches the horizon and budget. The failure modes are as consistent as the gains: deterministic beam over-concentrates and amplifies verifier errors, step-level scores compound noise over the horizon, and a weak verifier with a strong generator is worse than no guidance.

## Cross-paper evidence

- **CF-Beam (2609.38672, 2026-09).** Theory for beam search where the model likelihood scores prefixes and an external reward model scores only complete responses. Vanilla beam needs **Omega(C*(x)^2)** samples for the optimal response to survive; confidence-filtered beam search reduces the dependence to nearly linear under prefix competitiveness. Beam search's coverage advantage over Best-of-N/Majority is **polynomial vs exponential in horizon L**. Toy: Empirical CF-Beam **0.388 at 16.2k budget vs Vanilla-Beam 0.372 at 18.6k** (+1.6 pp with less compute); largest gain on the hardest setting (p=0.01), comparable on easy ones once the budget is large. Caveat: the guarantee needs prefix alignment between likelihood and final reward.
- **VGSC (2611.06606, 2026-11).** Stochastic verifier-guided decoding: propose candidates at each step, combine step-level correctness with a future-outcome estimate in an acceptance/resampling rule, keep multiple trajectories for final self-consistency. This approximates sampling from a verifier-tilted distribution, avoiding beam's over-concentration and verifier-error amplification. Qwen2.5-Math-1.5B + 7B PRM: **63.1% average at alpha=10**, above the strongest non-VGSC baseline; at alpha=5, **81.2% with 13,839 tokens vs 77.4% with 19,837 (-30.2%)**. Joint step+future guidance lifts beam 46.0 -> 53.6 and beam+SC 57.0 -> 60.8. Guidance is less helpful where the verifier is weak (CommonsenseQA).
- **GRACE (2606.19354, 2026-06).** Optimal verification granularity between ORM (g=0) and PRM (g=1) as a function of difficulty, verifier accuracy and compute budget; proves a **phase transition**: fine-grained verification dominates at large budget or high difficulty, coarse-grained at low budget on easy problems. Adaptive granularity beats fixed baselines by up to **3.1% at matched compute** (AIME +3.4, GSM8K +1.4); removing adaptive granularity is the largest ablation drop (**-3.3%**).
- **GAR (2610.16427, 2026-10).** For recursive reasoning models, a failed trajectory carries its failure in the *answer* state, not the reasoning state. At equal compute, resampling the answer state recovers more failures than perturbing the reasoning state, and the gap widens with budget: after 64 restarts it recovers **96% / 54%** of failures on Sudoku-Extreme / PPBench vs **85% / 27%** for reasoning-state resampling and **85% / 33%** for a per-step noise baseline that uses **42-197x** the compute. Gated resampling (restart only what the halting head rejects) takes Sudoku-Extreme **85.9% -> 99.4%** and PPBench **68.8% -> 85.6%** at 2.03x / 7.08x the cost of a standard pass.
- **When to Trust the Cheap Check (2602.17633, 2026-02).** Weak (cheap, noisy) vs strong (expensive, reliable) verification: optimal policies have a two-threshold structure, and calibration and sharpness govern the value of the weak verifier. An online algorithm controls type-I and type-II errors without assumptions. On MATH it achieves **43.1% accuracy at alpha=beta=0.01 with 2.87 strong calls, a 46% reduction** in strong-verifier load, and reaches 60% accuracy with 2 calls vs the oracle's 2.8 calls for 63.5%.

## Recurring pattern

- **The verifier is an instrument, not an oracle.** Its noise enters the search; the more deterministically the search exploits it, the more it amplifies.
- **Keep a population.** Stochastic acceptance/resampling and self-consistency across trajectories beat argmax beam when the verifier is noisy.
- **Granularity follows the regime.** Step-level pays at high budget/hard problems and when the step verifier is much sharper than the outcome verifier; outcome-level pays when the verifier is uniformly noisy.
- **Spend compute where the error lives.** GAR's answer-state result is the cleanest statement: resample the state that carries the failure, not the one that looks like "reasoning".
- **Two thresholds.** Cheap checks decide most cases; the expensive check is reserved for the ambiguous band, with error control.

## Contradictions and failure modes

- **Beam can lose to plain sampling.** The toy below: at equal sample count, step-level beam with an equally noisy verifier loses badly to sampling plus outcome selection; it wins only with a much sharper step verifier and a wide beam.
- **More verifier calls do not imply better answers.** GRACE and GAR both show granularity/placement effects that dominate raw call count.
- **Verifier quality is domain-dependent.** VGSC's gains shrink on CommonsenseQA; a PRM trained on math may not transfer.
- **Calibration is assumed, not measured.** Most papers assume the verifier is calibrated; When to Trust is one of the few that makes the guarantee explicit and distribution-free.

## Applicability to Rebar

Rebar has an unusual verifier mix: deterministic organs are *perfect* verifiers for some properties (schema, types, exact match, postcondition) and useless for others (answer relevance). The design:

1. **Verifier hierarchy.** Tier 0: deterministic checks (free, no model). Tier 1: exact-match/consistency across candidate answers. Tier 2: a calibrated model score for the residual. Only Tier 2 needs calibration data.
2. **Do not beam on Tier 2 alone.** Use it for acceptance/resampling with a diversity floor (VGSC), or as a tie-breaker among self-consistency votes. A 3.08M model's scores will be noisy; deterministic maximisation is the wrong use.
3. **Adaptive granularity.** Use step-level checks only where a step has a checkable postcondition (Tier 0); otherwise verify at the outcome. This is GRACE's phase transition expressed in Rebar's terms: the step verifier is only sharp where an organ can check it.
4. **Resample the answer state.** In Rebar's iterative refinement, the analogue of GAR is to resample the *answer draft* while keeping the accumulated evidence state, rather than perturbing the evidence.
5. **Budget cap.** Beam width x depth is a token budget; log it and compare against self-consistency at matched cost.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| LME | ~24.9 EM | +0.3 EM | +1.0 EM | outcome verification + self-consistency |
| BFCL non-live | ~39.5% | +1 pp | +4 pp | deterministic argument checks |
| BFCL multi-turn | 0% | +2 pp | +6 pp | prefix validity check |
| Overall BFCL v3 | ~24.5% | +0.5 pp | +2 pp | section means |

The main value at Rebar's scale is avoiding the *negative*: deterministic beam with a noisy learned verifier can be worse than plain sampling.

## Risk

- **Verifier over-trust.** A model score used as a hard constraint prunes correct paths; keep it as a soft weight.
- **Diversity collapse.** Track unique-answer rate and pass@k alongside pass@1; a beam that converges to one answer early has lost the search.
- **Cost blow-up.** Beam search multiplies calls by width; the toy's flat baseline is cheaper per accuracy point in most regimes.
