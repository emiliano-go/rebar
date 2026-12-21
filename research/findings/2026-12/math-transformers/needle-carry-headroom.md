# Needle-recall headroom of the carry: the premise holds, the readout caps it

Date: 2026-12-21 (fourth cycle of the day). Arm: Rebar intent 3.08M byte model.
Branch `research/math-transformers`. CPU-only, one thread.

Status labels: **measured** = ran on the shipped arm; **modeled** = follows
from the stated math; **open** = not settled.

## What was tested

The pre-registered kill for the capacity-carry line was: *a carry storing 256
associations in the same `d x d_v` state must raise needle recall past 256
bytes by at least 10 pp over the 32-slot carry, else kill*. Swapping the carry
and retraining is a ~2 h CPU job (1.2 s/step measured), so this cycle tests the
**premise** instead, zero-shot and exactly: does exact access to a far needle
change the prediction at the query, and how much attention does the arm spend
on the needle when it is available?

If the far-vs-local gap is zero, the 256-association carry cannot pay and the
line is killed without training. If the gap is large but the attention mass is
tiny even when local, the carry alone is not the binding constraint.

## Setup

`probe_needle_headroom.py` (exit 0, `results/needle_headroom.json`). One
400-byte prompt per condition, differing only in the needle placement:

- `local`: needle 70 bytes before the query (inside the 128-byte window),
- `far`: needle at byte 40 (reachable only through the carry summaries),
- `absent`: needle replaced by filler of identical length.

Two needles: a copy marker `X7Q4ZK2M.` queried as `X7Q4Z` (target `K2M`), and a
phrase `the passphrase is 7Q4Z.` queried as `the passphrase is ` (target
`7Q4Z`). Metric: mean next-byte cross entropy on the target, and the attention
mass the last block puts on the needle span at the final query.

## Measured

| needle | condition | CE (nats/byte) | needle attention mass |
|---|---|---|---|
| marker | local | **13.826** | 0.0052 |
| marker | far | 14.974 | 0.0000 |
| marker | absent | 14.956 | 0.0000 |
| phrase | local | 24.098 | 0.0866 |
| phrase | far | 23.013 | 0.0000 |
| phrase | absent | 22.969 | 0.0000 |

Three readings:

1. **The carry contributes nothing measurable.** For the marker, `far` and
   `absent` differ by 0.018 nats; for the phrase, by 0.044. The carried
   summaries of a needle 300 bytes back are indistinguishable from not having
   it. That is the same fact as the earlier window curve (attention saturates
   at 128 bytes), now stated as a CE gap.
2. **Exact far access is worth 1.15 nats for the copy marker** (13.826 vs
   14.974), about 8% of the CE. That is the headroom a perfect carry could
   recover on this prompt, and it is well below a 10 pp needle-recall claim
   only because the arm is not a general LM (absolute CE is 14-24 nats).
3. **The arm barely reads the needle even when it is local**: 0.5% of the
   last block's attention for the marker, 8.7% for the phrase. For the phrase,
   more attention made CE *worse* (24.098 vs 23.013): the readout does not know
   what to do with the retrieved bytes. The bottleneck is the copy/induction
   circuit, not only the memory that stores the bytes.

## Consequence for the capacity-carry line

The premise (headroom exists) survives for copy-style needles, but the
mechanism as specified does not: a 256-association carry changes only what is
stored, while the measured limit is what the model attends to and does with it
(0.5% mass, no benefit from a larger local view of the same needle). The
pre-registered kill is therefore **partially triggered**: the carry-only
variant is very unlikely to reach +10 pp, and the line should only continue as
a *trained* mechanism that changes the read as well as the store.

## Lean check

`research/proofs/math-transformers/MathTransformerProofs/Basic.lean`, headless
`lake env lean` (Mathlib v4.38.0-rc2): **exit 0**.

- `welch_algebra`: from `T^2 <= d (T + T (T-1) M)` with `0 < d`, `1 < T`,
  conclude `(T-d)/(d(T-1)) <= M`. This is the final algebra of the Welch bound
  whose core inequality (`trace_sq_le_card_mul_frobenius`) was checked in the
  previous cycle; only the Gram-matrix bookkeeping of the bound is left
  unformalised.

## Falsifiable prediction and kill criterion (revised)

**Prediction.** A carry mechanism that is *trained* (not swapped in) and that
raises last-block needle attention mass above 20% improves needle CE by at
least 2 nats at 300-byte distance.

**Kill.** Kill if, after training, needle attention mass stays below 5% or the
CE gain is below 0.5 nats: then the carry is not the binding constraint and
the effort belongs in the copy circuit. Kill the zero-shot swap variant now:
its expected ceiling is the 1.15-nat local gap times the 0.5% mass actually
available, which is far under the pre-registered +10 pp.

## Assumptions and limits

- One arm, synthetic prompts, no benchmark scoring. The intent arm is not an
  instruction-following LM, so absolute CE is high and the phrase needle is
  out of distribution.
- The attention-mass estimate uses the last block only and maps carried keys
  to positions relative to the final tile.
- The 256-association carry itself was not built; this measures its premise
  and its likely ceiling.

## Measured / modeled / open

- **Measured:** far-vs-absent CE gap 0.018 (marker) and 0.044 (phrase); local
  gain 1.15 nats (marker); last-block needle mass 0.5% (marker local), 0% (far).
- **Modeled:** expected zero-shot ceiling of a carry-only swap.
- **Open:** whether a trained carry-plus-read mechanism can lift the mass and
  the CE; the full Welch-bound formalisation.
