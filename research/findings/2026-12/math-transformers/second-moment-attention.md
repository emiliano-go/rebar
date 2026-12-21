# Second-moment attention: exact capacity, whitening, and what it costs

> **Update 2026-12-21 (dedicated 3.08M-arm whitening test, external to this worktree):** M1 is **killed**. Matched 1k-step arms, 3 seeds: base CE 1.5152 / BPB 2.1860 / PPL 4.55; base + temperature 1.5145 / 2.1849 / 4.547; whitened 1.9122 / 2.7588 / 6.768; whitened + temperature 1.8672 / 2.6939 / 6.470. Primary contrast whitened+temperature vs base+temperature: **-23.3%, mean +0.3570 nats, sd 0.0176**. The zero-shot -5.2% reported above is score-scale recalibration: the best global temperature on whitened scores (-0.4888) beats the matched whitening+temperature variant (-0.4507), and the whitening direction alone is -0.0285. Measured capacity interference is 1.71x, not 16x. Lean/parity checks exit 0. M2 remains open: trained A = 2.43-2.59 (the A < 1.5 clause is not triggered) and the needle test was not run.

Date: 2026-12-21. Arm: Rebar intent 3.08M byte model (`rebar-intent-v3d.pt`, d128/8L/4H/hd32,
window 128+sinks+carry). CPU-only probes, no training. Branch `research/math-transformers`.

Status labels: **measured** = ran on the shipped arm or in a counted numerical experiment;
**modeled** = follows from the stated math but was not measured; **open** = not settled.

## Mechanism in one paragraph

Attention is an associative memory read. The arm's memory state is a first-moment (Hebbian)
object: a `d x d_v` matrix per head. Replacing it with the second-moment (rank-one PSD) state
`S = sum_i (k_i k_i^T) v_i^T`, read as `q^T S q`, is an exact kernel memory with kernel
`(q.k)^2` (Born-attention family). At fixed key width `d=32` this raises exact identification
capacity from `d=32` to `d(d+1)/2=528`. But the PSD state costs `d^3` floats and `d^2 d_v`
multiply-adds per read instead of `d^2` and `d d_v`, and at matched state floats or matched
compute it is *worse* than a first-moment memory. Its real home is the fixed-width carry,
not the in-window attention. The capacity that survives is governed by the *angular*
spectrum of the keys: for key covariance eigenvalues `lam`, the expected squared degree-2
interference is proportional to `sum lam^2`, so whitening keys/queries by `Sigma^{-1/2}`
attains the isotropic minimum. The shipped arm's keys have anisotropy factor
`A = d sum(lam^2)/(sum lam)^2` of 2.2-3.5, so whitening is worth that factor, not orders of
magnitude.

## Paper basis

30 fresh 2026 arXiv papers ingested and read this cycle
([papers-read.md](papers-read.md); scan in `papers-scan.tsv`). The load-bearing ones:

- **KATA** (2607.17419): associative capacity is a spherical packing problem; rank-one PSD
  features give `Theta(p)` address capacity below the `1/p` Welch scale; softmax capacity is
  exponential in `1/temperature`.
- **Linear Attention Has Superlinear Capacity** (2612.03155): for the Hebbian read with
  `d_k=d_v=d`, exact-reconstruction capacity is exactly `d`, but identification and
  approximate reconstruction are superlinear (`Omega(d^{3/2-eps})` lower bound, `O(d^2)`
  counting upper bound).
- **Born Attention is Linear** (2612.02459): `|<Q,K>|^2 = tr(rho_Q rho_K)` is an exact finite
  kernel with rank-one PSD density features, giving an exact `O(T d^2)` recurrence and
  constant-state decoding.
- **On State Reduction in Linear Attention** (2602.04852): the recurrent state of trained
  linear-attention models is empirically low-rank; the rank is set by keys and values.
- **Sliding-window beats linear attention** (2608.28444) and **Eliciting the Recall Capacity
  of Linear Attention** (2611.32969): at matched memory the local window is a strong
  baseline, and recall is set by state size.

## Math

### 1. The PSD read is an exact kernel memory

With `phi(k) = k k^T` (symmetric rank-one features),

    <phi(q), phi(k)>_F = tr(q q^T k k^T) = (q.k)^2.

So `y = q^T S q = sum_i (q.k_i)^2 v_i` is kernel regression with the squared dot-product
kernel, no approximation. The feature space is `Sym(d)`, of dimension `d(d+1)/2`; orthogonal
features give zero interference, hence exact capacity `d(d+1)/2` versus `d` for the
first-moment read. This is the Born/KATA mechanism and it is not new here.

### 2. Resource frontier (the part the capacity papers do not state)

Let the input width be `d`, value width `d_v`, and let a memory store `N` associations.

| memory | state floats | mult-adds per read | exact `N` | `N` per float | `N` per read-op |
|---|---|---|---|---|---|
| first moment | `d d_v` | `d d_v` | `d` | `1/d_v` | `1/d_v` |
| second moment | `d^2 d_v` | `d^2 d_v` | `d(d+1)/2` | `(d+1)/(2 d d_v)` | `(d+1)/(2 d d_v)` |

At `d=32, d_v=32`: the PSD memory has 16x the exact capacity but 32x the state and 32x the
read cost, i.e. **2x worse capacity per float and per multiply-add**. The superlinear-capacity
claim is a statement at *fixed key width*, not at fixed memory or compute. For Rebar this
matters: the in-window softmax already has exponential-in-`d` address capacity at `T <= 128`
for `T d` cost, cheaper than the PSD read for `T < d`. The PSD state only pays where `d` is
frozen by the architecture and `T` is large: the carry.

### 3. Whitening minimises interference

For unit keys with covariance eigenvalues `lam_a`, independent key pairs have
`E[(k_i.k_j)^2] = tr(Sigma^2)/d^2` (Gaussian keys), and `sum_a lam_a` is fixed by the state
trace. Cauchy-Schwarz gives

    (sum_a lam_a)^2 <= d * sum_a lam_a^2,

so the isotropic spectrum minimises expected degree-2 interference. The excess factor is
exactly the anisotropy `A = d sum(lam^2)/(sum(lam))^2 >= 1`, so whitening by `Sigma^{-1/2}`
recovers the isotropic capacity up to `A`.

### 4. What the shipped arm looks like

Post-RoPE keys and queries of `rebar-intent-v3d.pt` over 400-byte streams from real repo
files, all 8 layers, 4 heads (`arm_key_spectrum.json`):

| quantity | keys | queries |
|---|---|---|
| anisotropy `A` | 2.33 - 2.69 | 2.24 - 3.52 |
| participation ratio (of 32) | 12.0 - 13.8 | 9.3 - 14.3 |
| condition number | 197 - 501 | 317 - 664 |

So the arm is anisotropic enough for whitening to matter by 2-3.5x, not by an order of
magnitude.

## Lean check

`research/proofs/math-transformers/MathTransformerProofs/Basic.lean`, compiled headless with
`lake env lean MathTransformerProofs/Basic.lean` (Mathlib v4.38.0-rc2): **exit 0**.

- `psd_feature_identity`: `(sum_i q_i k_i)^2 = sum_i sum_j (q_i q_j)(k_i k_j)` - the exact
  kernel identity of section 1.
- `interference_minimised_by_isotropic`: `(sum_i lam_i)^2 <= d * sum_i lam_i^2` for
  `lam : Fin d -> R` - the whitening bound of section 3, from Mathlib's
  `sq_sum_le_card_mul_sum_sq`.

## Code probes (all CPU, one thread, deterministic seeds)

`probe_capacity.py` (7 s, exit 0): `d=32`, `d_v=32`, unit keys, random unit values,
identification accuracy of the stored value from the query `q=k_j`, 8 seeds
(`results/capacity.json`).

| keys | T | first moment | PSD | whitened PSD |
|---|---|---|---|---|
| isotropic | 128 | 0.443 | 1.000 | 1.000 |
| isotropic | 512 | 0.049 | 0.868 | 0.868 |
| pow-law `1/i` | 128 | 0.195 | 0.776 | 1.000 |
| pow-law `1/i` | 512 | 0.016 | 0.235 | 0.868 |
| pow-law `1/i^2` | 128 | 0.044 | 0.192 | 1.000 |

Whitened PSD reconstruction MSE at `T=128`, pow-law keys: 0.011 versus 0.055 for raw PSD
and 0.299 for the first moment. **Measured:** whitening restores exactly the isotropic
capacity (0.868 at 512) under strong anisotropy, and the anisotropy penalty of the raw PSD
read is 2-4x at `T=128..512`.

`probe_ce_ablation.py` (9 s, exit 0): zero-shot next-byte CE of metric changes inside the
shipped arm's attention, 2.4 kB of held-out repo text (`results/ce_ablation.json`).

| variant | CE | delta |
|---|---|---|
| base | 8.7062 | - |
| Mahalanobis scores (whiten q and k) | 8.6777 | -0.0285 |
| whitening + row temperature match | 8.2555 | **-0.4507 (-5.2%)** |
| query-only / key-only whitening | 8.4739 | -0.2323 |
| best global temperature (1.5x) | 8.3934 | -0.3128 |
| entmax-1.5 | 8.7049 | -0.0012 |

The gain is real on this corpus but part of it is temperature recalibration: a single global
temperature recovers -0.31 of the -0.45. Whitening plus calibration beats the best global
temperature by 0.14 nats. One corpus, out of domain, no retraining: this is a calibration
signal, not a PPL result.

`probe_attention_structure.py` (exit 0): attention rows have normalised entropy 0.43-0.65,
participation ratio 22-33 of 128 keys, and 22-72% of mass inside a 64-byte band; the head
bilinear forms `M_h = W_q,h^T W_k,h` are skew-dominated (`||M-M^T||/2||M||` = 0.69-0.71) and
full rank at layer 0.

## Falsifiable prediction and kill criterion

**Prediction (M1, whitening).** Giving each head a running key covariance and a learned
scalar temperature on whitened scores improves held-out byte CE by at least 3% over the
matched-temperature baseline after 1k steps at 3.08M parameters, because it removes the
2-3x anisotropy penalty while keeping the softmax address capacity.

**Prediction (M2, PSD carry).** Replacing the pooled carry summaries with a whitened
second-moment state at 2 layers (not all 8) improves needle recall beyond 256 bytes by at
least 10 percentage points at equal parameters, because exact capacity goes from 32 to
~528 per head while the in-window path is unchanged.

**Pre-registered kill criteria.** M1: < 1% CE improvement after 1k steps, or whitening
without a learned temperature loses to the plain temperature baseline. M2: < 5 pp needle
gain, or the measured `A` after training drops below 1.5 (no anisotropy left to whiten).
Both die if the PSD carry's measured compute (about 2x the FFN at 8 layers) pushes decode
throughput below the arm's current 5.6 kB/s without a compensating accuracy gain.

## Assumptions and limits

- Keys are treated as Gaussian for the interference formula; the arm's measured `A` uses the
  empirical covariance, which is assumption-free, but the expected-interference step is not.
- Identification accuracy at `T=512` is near the exact-capacity edge; it is a capacity probe,
  not a language-model loss.
- The CE ablation is one out-of-domain corpus; the temperature confound is only partly
  removed.
- The PSD carry was not built into the arm this cycle, so its PPL/needle effect is **open**.

## Measured / modeled / open

- **Measured:** capacity 16x at fixed `d` (0.868 vs 0.049 at `T=512`); 2x worse per float and
  per read-op; whitening restores isotropic capacity; arm key anisotropy 2.3-3.5;
  whitening+calibration CE -5.2% zero-shot on held-out text; Lean bound exit 0.
- **Modeled:** exact `d(d+1)/2` capacity; `A >= 1` minimality; the resource-frontier table.
- **Open:** whether a trained whitened/PSD carry improves PPL or LME/BFCL; whether the carry
  is capacity-limited at all; the `d^{3/2}` to `d^2` capacity gap for any fixed-state read.

## Next cheapest test

Train two 1k-step matched arms (base vs whitened scores with a learned temperature) on the
same data and compare held-out CE; that is the M1 kill criterion and it needs no new
architecture, only the `Sigma` buffer and a scalar per head.
