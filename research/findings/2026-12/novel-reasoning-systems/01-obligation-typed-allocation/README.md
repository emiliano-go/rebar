# 01 - Obligation-typed certified allocation (OTCA)

**Claim.** For a 3M-parameter model with deterministic organs, the reasoning system's main
leverage is not a longer chain of thought but an *allocation* over typed obligations: run the
check that buys the most certified failure-mass reduction per unit cost, and stop when no
remaining check can buy any. The allocation problem has a provable stop rule, and its
certificate is a lower bound that can be measured but not exceeded.

**Confidence.** High for the allocation/stop theory (machine-checked), medium for the LME/BFCL
transfer (no Rebar measurement in this run).

## Novelty versus prior work

Closest work found in the scan:

- UAB ([2605.26849](https://arxiv.org/abs/2605.26849)) allocates a sampling budget *across
  questions* by marginal-greedy on a concave surrogate, using vote entropy as difficulty.
- Budgeted submodular packing in RAG ([2607.00725](https://arxiv.org/abs/2607.00725)) allocates
  context tokens to evidence, not checks to obligations.
- JASCO ([2612.06384](https://arxiv.org/abs/2612.06384)) cascades judges under a shared error
  budget with a conditional asymptotic error bound.
- Selected-Tail Reliability in verifier-guided best-of-N (NeurIPS 2026) and finite-budget
  reward hacking ([2610.34375](https://arxiv.org/html/2610.34375)) show selection can *decline*
  as the budget grows.
- Confidence-gated tiering has a closed-form feasibility condition
  ([2611.05394](https://arxiv.org/abs/2611.05394)); submodular design shows greedy can be up
  to 51% off optimum outside the cardinality case
  ([2612.12148](https://arxiv.org/abs/2612.12148)).

Difference: the unit of allocation here is an **obligation** (a typed demand the answer must
satisfy), not a question or a token. The value is the probability that *all* obligations are
discharged, so the objective is an AND-criterion rather than an average, and the decision to
stop is certified rather than heuristic. This is the piece the scanned work does not do: they
optimise average accuracy under a budget; OTCA optimises a lower bound on the conjunction.

## Mechanism

An obligation set `O` with per-view false-accept rates `e[v][i]` and costs `c[v]`.
For an allocation `A`:

```
r_i(A) = prod_{v in A} e[v][i]          residual failure mass of obligation i
f(A)   = 1 - sum_i r_i(A)               certified success lower bound (union bound)
```

`f` is monotone submodular, because each term `exp(-sum log 1/e)` is concave in a modular sum.
Three consequences:

1. **Allocate** by marginal gain per cost while the gain is positive.
2. **Stop** when every remaining view has marginal gain below `λ·cost`: no continuation can
   improve the Lagrangian (proved, `stop_bound`).
3. **Report the bound, not the point estimate**; it is a certificate, so a measured success
   rate below it is a bug, and the gap is the price of not knowing the dependence structure.

## Evidence

- Rust: `research/prototypes/reasoning/cascade-alloc` - 5 tests pass; deterministic benchmarks
  in `results/bench.md`.
  - Greedy-by-density vs exact subset DP on 300 random instances: mean gap 0.047, exact
    optimum in 212/300.
  - Separable views (each check touches one obligation) with unit costs: **exactly optimal in
    300/300**, matching the exchange argument.
  - Stop rule: **0 Lagrangian violations over 18,160 brute-forced extensions**.
  - Union-bound slack (exact independent success minus certified bound, non-vacuous trials):
    0.058 at m=2, 0.085 at m=3, 0.138 at m=4, 0.181 at m=6. The bound is exact at m=1.
  - The certificate is vacuous (negative) in 16/100 instances at m=6 with 5 views: at 3M
    parameters a long obligation list needs broad view coverage before the bound says
    anything.
- Lean 4 (`research/proofs/reasoning`, `lake build` exit 0):
  - `Diminishing` (submodularity in additive form, no truncated subtraction).
  - `stop_bound`: if no single check improves the Lagrangian at `A`, then for every
    duplicate-free continuation `T` disjoint from `A`,
    `f (A ++ T) ≤ f A + λ · cost T`.
  - `stop_lagrangian`: `f (A++T) + λ·cost A ≤ f A + λ·cost (A++T)`.

## Falsifiable predictions

1. On Rebar's saved LME rows, an OTCA controller that stops by the certified rule uses fewer
   organ calls than a fixed ladder at equal or better EM. If it does not, the per-view error
   estimates are miscalibrated (the bound would be loose, not wrong).
2. The measured success rate is never below the certified bound on held-out rows. A single
   violation falsifies the conditional-independence assumption for that view set.
3. At 3.08M parameters the bound is vacuous for question types with many obligations unless
   views cover most of them; the prediction is that `multi-session` (many demands) is vacuous
   more often than `single-session-user`.
4. Greedy should be exactly optimal whenever each organ testifies about one obligation; the
   Rust test asserts this and any counterexample would falsify the exchange argument.

## Expected effects on Rebar

- LME EM: +0.5 to +1.5 if demands can be typed from the question and views are organ checks
  with error < 0.5. Upper bound, transferred from larger-model allocation results.
- BFCL: +1 to +3 overall (3-9 pp in multi-turn) if obligations are argument slots, because
  a slot either has support or does not.
- Measurement: the certified bound is the main deliverable; it makes a run's claim auditable
  without a judge.

## Risks

- Views are not conditionally independent; the union bound stays valid but the product model
  inside each obligation does not. The bound is then optimistic, not conservative.
- At 3M parameters `m` is large relative to coverage and the certificate is vacuous.
- The Rust optimum uses subset DP up to 20 views; real organ sets may be larger, so the
  greedy gap measured at n ≤ 10 may not transfer.
- Extracting typed obligations from a byte-level question is itself a model capability that
  has not been demonstrated here.
