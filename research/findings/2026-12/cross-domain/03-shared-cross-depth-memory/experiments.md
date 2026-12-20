# Experiments

## Hypothesis
A single shared workspace read/written by all layers improves multi-step tool tasks
more than the same parameter count spent on per-layer private memory, and centroid
routing captures most of the benefit of a learned router without an auxiliary
balancing loss.

## Test plan on Rebar
- Datasets: BFCL v3 multi-turn, LME, a synthetic "carry state across N steps" task
  (e.g. nested JSON edits), and a slot-probing set that checks which layer wrote
  which slot.
- Arms: (a) baseline; (b) shared workspace + centroid routing; (c) shared workspace
  + learned top-k router with aux loss; (d) per-layer private memory, parameter
  matched; (e) shared workspace without cross-layer reads (write/read restricted to
  own layer) as the key control.
- Metrics: task accuracy, slot utilization entropy, cross-layer read rate, and
  training steps to a fixed loss.
- Controls: (e) is the critical ablation - it isolates sharing from capacity.
  Parameter-match all arms; keep data order fixed.
- Leakage: synthetic tasks use disjoint entity pools per split; BFCL uses official
  splits only.
- Kill criterion: if (b) does not beat (e) at equal parameters, sharing is not the
  mechanism.

## Executed CPU experiment (E2, partial/inconclusive)
Command: `python3 e2_routing.py`.
Setup: 8 Gaussian clusters (32 dims, 400 points each), 16 experts, linear router
trained 800 steps with cross-entropy to 20%-noisy labels, Switch-style aux weight in
{0, 0.01, 0.1, 1.0}; k-means centroid router over the same inputs.

Results:

| router | load CV | max/mean load | purity | experts used |
|---|---|---|---|---|
| linear, aux 0.0 | 1.00 | 2.00 | 1.000 | 8/16 |
| linear, aux 0.01 | 1.00 | 2.00 | 1.000 | 8/16 |
| linear, aux 0.1 | 1.00 | 2.00 | 1.000 | 8/16 |
| linear, aux 1.0 | 0.95 | 1.99 | 0.997 | 16/16 |
| centroid (k-means) | 0.83 | 2.00 | 1.000 | 11/16 |

Interpretation: the toy is too easy - clusters are linearly separable, so aux loss
mostly splits clusters across experts instead of improving balance. It does show
the centroid router reaching perfect purity with lower load CV and no balancing
loss. Not evidence for the full claim; needs a harder stream.

## Next experiment (not run)
Train a small MoE language model (2 layers, 8 experts, tiny chars corpus) with three
routers (aux-loss, aux-free with entropy regularizer, centroid) and measure validation loss,
load imbalance, and expert specialization (mutual information between expert and
next-token class). This is CPU-feasible in under an hour at 3M parameters.
