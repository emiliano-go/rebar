# Tropical / free-energy fast-weight memories are not dot-product attention

Date: 2026-12-21 (second cycle of the day). Arm: Rebar intent 3.08M byte model.
Branch `research/math-transformers`. CPU-only, one thread.

Status labels: **measured** = ran on the shipped arm or in a counted numerical
experiment; **modeled** = follows from the stated math but was not measured;
**open** = not settled.

## Hypothesis tested

Attention is a kernel read, and the softmax is a smooth maximum. The natural
"next mathematical structure" is therefore the tropical (max-plus) semiring:
replace the sum over keys by a max, and the attention layer becomes a
Bellman-Ford / dynamic-programming update (2601.09775), while the dense
associative memory with a log-sum-exp energy is its finite-temperature
version (2612.18354). The candidate mechanism was a **tropical carry**: a
`d x d_v` fast-weight state

    M[a,b] = max_i ( k_i[a] + v_i[b] ),      read:  y[b] = max_a ( q[a] + M[a,b] )

which has the same state size and the same `d^2` read cost as the Hebbian
carry, but replaces interference-accumulating sums by a max. If it worked, it
would be free capacity in the carry.

## Result: falsified, three ways

### 1. The state is a max-plus-score memory, not tropical dot-product attention

The read of `M` is

    max_a (q[a] + M[a,b]) = max_i ( max_a (q[a] + k_i[a]) + v_i[b] ).

So the score is the max-plus product `max_a (q_a + k_i,a)`, not the dot
product `sum_a q_a k_i,a`. Hard dot-product attention is
`max_i (sum_a q_a k_i,a + v_i[b])`, and the two orderings differ already in
two dimensions: `q=(1,1)`, `k=(2,-1)` gives dot product 1 and max-plus score
3. The max-plus read can express at most `d` distinct linear pieces per
output coordinate (its slopes are one-hot), while a bank of `T` associations
has up to `T`. No choice of the `d x d_v` entries fixes this: the family of
functions representable by the state is strictly smaller than the family
representable by `T` stored keys once `T > d`. **Modeled** (the counting
argument), with the score mismatch **Lean-checked** below.

### 2. The exactness margin never holds on the arm's real KV

Max-plus retrieval is exact when the target dominates every other score by
more than the value spread:

    for all i != j:  mp(q,k_i) + max_b (v_i[b] - v_j[b]) < mp(q,k_j).

That condition is a theorem (`isGreatest_of_forall_le` in Lean), but on the
shipped arm it holds **0 times in 76,160** sampled (layer, head, position)
triples.

### 3. Measured reconstruction on the arm's own KV

`probe_reads.py`, 8 documents x 8 layers x 4 heads, `q = k_j`, best scalar
rescaling fitted per read, cosine to the stored `v_j` (mean +- s.e.):

| read | state | cos | mse |
|---|---|---|---|
| softmax (full bank) | `T d_v` | 1.0000 +- 0.0000 | 0.0000 |
| PSD (second moment) | `d^2 d_v` | 0.6830 +- 0.0006 | 0.2285 |
| PSD, whitened values | `d^2 d_v` | 0.7079 +- 0.0004 | 0.6707 |
| Hebbian (first moment) | `d d_v` | 0.5395 +- 0.0008 | 0.2979 |
| Hebbian, whitened values | `d d_v` | 0.5474 +- 0.0008 | 0.9026 |
| **max-plus** | `d d_v` | **0.0092 +- 0.0007** | 0.4428 |
| **LSE read, beta = 1,2,4,8** | bank | **0.0027 +- 0.0007** | 0.4431 |

The LSE (free-energy) read fails for a structural reason: its weight on item
`i` is `exp(beta (q.k_i + v_i[b]))`, so the value coordinate being predicted
enters the routing. It is a thermodynamic free energy, not an associative
read of `v` from `q`.

Synthetic capacity probe at `d = d_v = 32`, unit Gaussian keys, 8 seeds
(`probe_capacity.py`): max-plus identification accuracy is 0.141 at `T=8`
(power-law keys), 0.010 at `T=128` and 0.001 at `T=512`, against 1.000 /
0.776 / 0.235 for the raw PSD read and 0.443 / 0.049 for Hebbian at
`T=128 / 512` on isotropic keys. Max-plus is not a competitive associative
memory on dense keys.

## Lean check

`research/proofs/math-transformers/MathTransformerProofs/Tropical.lean`,
compiled headless with `lake env lean MathTransformerProofs/Tropical.lean`
(Mathlib v4.38.0-rc2): **exit 0**.

- `isGreatest_of_forall_le`: if `x j` dominates every score, then `x j` is the
  greatest value in `Set.range x` - the margin condition under which the
  tropical read is exact.
- `maxplus_score_ne_dot`: for explicit `q, k : Fin 2 -> R`,
  `sum_a q_a k_a != max (q_0+k_0) (q_1+k_1)` - the max-plus state is not a
  dot-product-attention memory.

## Compute constraint on the next matched-arm test

Measured on the 3.08M arm, batch 8 x 128 bytes, forward+backward+AdamW:
**1.2 s/step at one thread** and **18.6 s/step at four threads** (thread
oversubscription; the model is too small to amortise the synchronisation).
A pre-registered 3-seed x 2-arm x 1k-step matched run is therefore about two
hours of single-thread CPU. This cycle did not spend it on a read that had
already failed three tests; the next substantive run should test a mechanism
that survives its cheap probe first.

## Falsifiable prediction and kill criterion

**Prediction.** A carry read with a learned temperature and a value-side
whitening (PSD or Hebbian) improves held-out byte CE by at least 2% over the
matched baseline after 2k steps at 3.08M parameters, because it raises the
measured cosine (0.54 -> 0.71 for PSD) without adding sequence cost.

**Pre-registered kills.** Any tropical/LSE carry variant: kill if the margin
rate on real KV stays below 50% or cosine below 0.5 (already measured at 0%
and 0.009, so this family is closed). For the whitened-value PSD read: kill if
the 3-seed matched CE delta is below 1%, or if the document-level split shows
no improvement on held-out documents.

## Assumptions and limits

- The read comparison uses `q = k_j` (the stored key as query), which is the
  cleanest identification test but not what a trained layer sees.
- The support-function counting argument is stated, not formalised; only the
  two-dimensional score mismatch is Lean-checked.
- The real-KV probe uses one checkpoint and repo text; the conclusion is about
  this arm, not about tropical attention in general (the tropical transformer
  paper concerns the forward-pass limit, not a fast-weight memory).

## Measured / modeled / open

- **Measured:** max-plus and LSE reads reconstruct the arm's `v_j` at cosine
  0.009 / 0.003 versus 0.68 for PSD and 0.54 for Hebbian over 76,160 samples;
  max-plus identification is at most 0.141 at `T=8` and collapses to ~0.001
  at `T=512`; the exactness margin holds 0/76,160; 1.2 s/step single-thread
  training cost.
- **Modeled:** no `d x d_v` max-plus state can represent `T > d` distinct
  dot-product associations; the read has at most `d` linear pieces.
- **Open:** whether a whitened-value PSD carry pays after matched training;
  whether any semiring state can match softmax at `T > d` with `o(T d)` work.
