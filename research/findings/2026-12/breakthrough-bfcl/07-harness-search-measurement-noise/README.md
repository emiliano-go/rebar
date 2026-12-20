# Harness edits are the only lever at 3M, but BFCL deltas below ~5 points are noise

**Claim.** With weights fixed, prompt and tool-boundary middleware edits have produced held-out
lifts of 10-15 points on BFCL multi-round, while semantics-preserving prompt
changes alone produce score movement 11-58x larger than rerun noise. The harness
is the lever, but evaluation must be paired and decision-preserving, or every
small change looks like progress.

## Mechanism

- Harness edits: prompts, tool descriptions, middleware at the tool boundary
  (validation, retry, observation formatting), state handling, recovery logic.
- Noise: frozen decoding is nearly deterministic on reruns, but prompt
  paraphrases, formatting and serving adapters move scores far more. Marginal
  accuracy therefore hides both instability and a changing failure mode.

## Evidence

- [2608.22331] Noise Floor Audit, official BFCL multiple and parallel
  categories, matched AST grading: ever-flip fractions 0.7%, 2.0%, 2.7% across
  three endpoints; mean run correlations 0.997, 0.966, 0.961; median
  perturbation paired SD is 11x to 58x the rerun paired SD; malformed-output
  failures are 30%, 7% and <1% of failures depending on endpoint.
- [2609.05736] Beyond Prompts: PRISM finds mean held-out lifts of 14.2
  (BFCL multi-round), 14.9 (τ2-Retail), 10.1 (τ2-Telecom) percentage points,
  with positive RelLift95 on all three; the ablation attributes the margin
  mainly to failure-surface routing and the edit-pattern constraint.
- [2609.01736] HEART: a planning/grounding/validation harness beats SFT-based
  models by about 10% on average and three commercial models on BFCL v4
  search/memory calling.
- [2610.28785] Measure First, Then Allocate: Discord tests harness edits with
  exact paired inference and decision-preserving early stopping - only
  disagreeing paired outcomes favor one harness; BRACE transfers to BFCL and
  NESTFUL without further training.
- [2611.11216] Replay Fidelity: replayed traces reconstruct only part of an
  execution; hidden state and test oracles matter. A 12-case BFCL pilot showed
  no discrepancy, a useful negative control.
- [2611.23239] ETA: early exit on tool arrival gives 1.13x on BFCL v4
  multi-turn and reduces wrong-state failures 47 -> 37 with quality inside the
  calibrated noise floor.
- [2610.15993] Handoff Curves: on BFCL, later handoff adds no established
  benefit over initial selection - routing complexity must earn its keep.

## Why it matters for Rebar

At 3M the model cannot be improved by training in this environment, so every
point must come from the harness. The risk is optimizing noise. A practical
protocol:

1. Freeze a 400-item development subset per section and store per-item outcomes.
2. Evaluate every harness edit paired on the same items; report McNemar
   discordant counts, not just means.
3. Stop as soon as the discordant pairs are balanced (decision-preserving
   early stopping).
4. Only accept an edit if the paired interval excludes 0 and the failure-mode
   mix does not shift into malformed output.

Measured power: at n=400 the unpaired 95% half-width is 4.9 pp; detecting 2 pp
needs about 2400 items. The 400-case subset can therefore only resolve large
effects - which is fine for multi-turn (0 -> anything) and parallel, not for
2-point argument tweaks.

## What transfers to 3M Rebar+rules, what does not

- Transfers: paired evaluation, tool-boundary middleware, failure-surface
  routing, edit-pattern constraints.
- Transfers: early stopping on balanced discordance.
- Does not transfer: harness optimizers that need many rollouts of a large
  model; learned routers; handoff policies. Rebar is cheap, but a search over
  prompts without paired controls will overfit the subset.

**Confidence:** high. **Effort:** S (protocol), M (search).
