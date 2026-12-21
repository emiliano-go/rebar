# 09 - Ternary QAT on a realistic byte corpus: does the toy gap survive?

**Confidence:** medium (2 seeds, 1,200 steps, one corpus) - better than the 8-byte toy but
not the real arm.
**Promise for Rebar:** medium-high for the deployment question: ternary weights are the
only compression that changes the *compute* regime (weight bandwidth), which is Rebar's
measured decode bottleneck.

## Claim

The ternary-QAT toy (8-byte window MLP) shows a dense-to-ternary BPB gap of +0.0382 and the
super-decode relay reports +0.0240 at 5 seeds - but the toy near-memorises. The open
question is whether ternary QAT survives a realistic corpus and a transformer with
attention, embeddings and a full byte vocabulary. This probe trains the same 3-layer byte
transformer on the repository corpus, dense vs ternary (weights only; embeddings, head and
norms stay full precision), with the per-tensor absmean scale and a straight-through
estimator.

## Mechanism

`w_q = a * clamp(round(w / a), -1, 1)` with `a = mean(|w|)` per tensor, used in the forward
pass; the backward pass is the identity on the latent weight (STE). Every `nn.Linear`
inside the blocks is ternarized; the tied embedding/head is not (it is the measured
quantization-sensitive tensor in the arm).

## Machine-checked invariants (`lean/ternary_qat.lean`, `lean` exit 0)

- Storage: `3^8 < 2^13` and `13 * 19 < 256` - eight ternary weights fit in 13 bits, so 19
  ternary blocks still fit in the 256 bits of eight fp32 weights (>19x compression).
- Error: `absI (w - tern w a) ≤ absI w` for every integer weight `w` and scale `a > 0`
  (proved for the general rounding function, by case analysis on the clamp and the sign).
  Summing squares gives the Frobenius statement: the ternary tensor is never worse than
  the zero tensor elementwise.
- A concrete instance is checked by computation.

The bound is weak on purpose: it says QAT cannot explode, not that it is harmless. The
measured BPB is what decides.

## Prototype (byte corpus, d96/3L/4H, 1,200 steps, heldout `val.bin` BPB)

| Arm | seed 0 | seed 1 | seed 2 | seed 3 | mean | spread |
|---|---|---|---|---|---|---|
| dense | 1.7369 | 1.7335 | 1.7164 | 1.7198 | 1.7123 (seed 4) | 1.7238 (5 seeds) |
| ternary QAT | 1.9916 | 1.9911 | 1.9703 | 1.9924 | 1.9968 (seed 4) | 1.9884 (5 seeds) |

Ratio 1.1535, gap +0.2647 BPB (5 seeds each). The pre-registered band (keep <=1.05, kill >1.15)
is exceeded, so the arm is KILLED on the ratio rule, but the gap is 12x the pooled seed spread, so the
effect is real: ternary QAT costs ~15% BPB at this scale. The 8-byte toy's 1.75x gap
overstated the damage on real bytes; the arm's real cost is smaller but not small.

Pre-registered: **keep** if ternary mean `<=` dense mean x 1.05; **kill** if `>` dense mean
x 1.15; otherwise unresolved. (Absolute thresholds from the 8-byte toy do not transfer; the
ratio is the scale-free form.)

## Falsifiable predictions

1. The relative gap on real bytes is larger than the toy's (the toy near-memorises), i.e.
   ternary `> dense x 1.10`.
2. The gap is smaller with the embedding/head kept full precision than with everything
   ternarized - the arm's measured int8 sensitivity is concentrated in `emb`.
   (Prediction 1 - that the real gap would exceed the toy's - is falsified: it is 1.15x
   here versus 1.75x on the toy.)
3. A 2-bit or 4-bit arm interpolates between the two: the loss is monotone in bit width.

## Expected gain / risk

- Gain if the gap is small: 19x smaller weights with a modest quality cost, which for a
  decode-bandwidth-bound 3M model could be a real speed win (this is the super-decode
  question, not re-measured here).
- Risk: at 3M, weight noise matters more than at 100M because there is no redundancy to
  absorb it; the toy already shows 1.75x BPB.

## Residual

- Two seeds, 1,200 steps, one corpus; not the shipped arm.
- Only per-tensor absmean scaling; per-row scales or learned scales may close part of the gap.
- No downstream/TF evaluation of the ternary arm yet (the stack task is the natural one).
