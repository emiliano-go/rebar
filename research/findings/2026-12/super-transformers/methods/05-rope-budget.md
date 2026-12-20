# 05 - RoPE-Budget: per-layer rotary allocation and NoPE tail

**Status:** candidate, not trained. **Evidence:** local per-layer RoPE ablation plus layer-wise RoPE
allocation and length-extrapolation papers. **Promise:** medium. **Confidence:** medium.

## Claim

Positional demand is not uniform across depth. On the shipped arm, removing RoPE from a single layer costs
0.70, 1.42, 2.83, 1.24, 0.61, 0.32, 0.18 and 0.11 nats (L0..L7): the last layers barely need position, the
second needs it most. At head_dim 32 there are only 16 rotary pairs, so spending them where demand is zero
is pure waste.

## Measurement (this scan)

KL of the output distribution when one layer's RoPE is replaced by identity, averaged over 6 texts
(repo docs, code, intent-style sentences):

| Layer | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|
| RoPE-off KL | 0.704 | 1.416 | 2.831 | 1.236 | 0.608 | 0.319 | 0.178 | 0.106 |

The demand profile is front-loaded and drops ~27x from L2 to L7.

## Mechanism

- Allocate the 16 rotary pairs per layer under a fixed total: e.g. L2 16, L0/L1 12, L3 12, L4 8, L5 4, L6/L7 0
  (NoPE). Fewer pairs means fewer sin/cos multiplies in the Rust on-the-fly rotation, so this is also a
  small decode speedup.
- Alternative form: keep all layers rotary but scale frequencies per layer (the "coverage" view in
  2610.39223), which is a buffer change rather than a shape change.
- Pair with the conv stem (finding 06): a local conv supplies short-range order, which is what the NoPE
  tail loses least.

## Novelty versus prior work

- Layer-wise RoPE allocation (2610.39223) profiles 130M-1B models and reallocates rotary *dimensions* per
  layer under a budget, with profiles transferring within a family. Here the measurement is on a 3M
  byte-level model with head_dim 32, where the pair budget is 16 rather than 64-128, and the intervention
  includes exact NoPE layers.
- NoPE (Kazemnejad et al.) removes positional encoding entirely and relies on the causal mask; the
  length-extrapolation study (2611.40623) warns that NoPE can still overfit absolute-position patterns.
  The proposal is a hybrid, not pure NoPE.
- The repo has no positional-encoding finding; this is new territory for Rebar.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| perplexity | -0.5% to -1.5% | reallocation plus a regularized tail |
| LME/BFCL | neutral | positional changes mostly affect long-context behavior |
| decode speed | +1% to +3% | fewer rotary operations, especially at the tail |
| long-context extrapolation | better | NoPE tail degrades less beyond the trained window |

## Falsifiable predictions

1. Reallocating pairs from L6/L7 to L1/L2 lowers held-out CE versus the uniform 16-pair arm.
2. A NoPE tail (L6/L7) loses <0.05 nats versus full RoPE on 128-byte contexts (the measured KL sum is 0.28,
   so this is a tight test).
3. On a 512-byte context (4x the trained window) the NoPE-tail arm degrades less than the uniform arm.
4. If per-layer KL does not predict the retrained result (correlation <0.4 across layers), the ablation is
   not a reliable allocation signal and the idea is rejected.

## Implementation sketch

- Python: `rotary_pairs` per layer in the arm config; `OnFlyRoPE` takes a pair count and slices.
- Rust: `decoder-rs` computes sin/cos on the fly per head; a per-layer pair count is a loop bound change.
  The prefix cache must record the pair counts in its geometry tag (already a geometry tag concept).

## Risks

- One-layer KL is not a counterfactual for retraining: a layer can compensate when its neighbor loses position.
- RoPE pair changes alter the weight geometry that the shipped checkpoint depends on; this must be trained
  from scratch or fine-tuned, not applied to the shipped weights.
- Small expected effect: rank it below 01-04 unless the length-extrapolation test is the goal.
