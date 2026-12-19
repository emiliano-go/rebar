# Ark routing for Rebar: prototype, measurements, fit

ARK = Attention Routing Kernels, Bick et al., *Not Every Token Deserves Softmax*,
arXiv:2612.06276 (3 Dec 2026). Reference implementation:
<https://github.com/goombalab/ark> (MIT, Copyright 2023-2025 Songlin Yang, built on
Flash Linear Attention).

This directory holds an independent PyTorch reference of the Ark mixer, a
matched-parameter comparison against Transformer/hybrid baselines, a probe of
the shipped Rebar byte model, and the fit assessment. Nothing here is wired
into the shipped decoder.

## What the paper proposes

Each entry (one token, in one KV group, in one layer) is assigned by a learned
linear router to exactly one memory:

* **exponential kernel** - the entry stays in a KV cache and is read by later
  queries through softmax attention;
* **linear kernel** - the entry is folded into a fixed-size recurrent state
  `S += phi(k) v^T`, `z += phi(k)` and read as `S^T phi(q) / (phi(q)^T z)`.

Every query reads both memories and the outputs are merged in normalizer space
(`softmax(log Z_lin, log Z_exp)`). Both branches share one data-dependent scalar
decay per KV group. The router is trained *only* by an auxiliary loss: KL to the
full decayed softmax distribution on a few sampled queries, plus a one-sided
budget penalty (target 90% of entries to the recurrent state), with an adaptive
multiplier and a straight-through estimator. The LM loss never trains the
router, and the auxiliary loss never trains the backbone.

Paper results (400M-2B): competitive with Transformers and with GLA/GDN
hybrids while storing ~90% less than a Transformer and 25-53% less than
hybrids; at 64K decode, 1.8x faster than a GLA hybrid and 3.8x faster than
FlashAttention-4. Its own limits: routing is decided at write time, the
retention budget is input-independent, and the scalar decay is weaker than
GDN's delta rule on hard multi-key tasks.

## The reference in this directory

`ark_proto.py` keeps the paper's pieces: shared decay, per-branch QK RMSNorm,
linear-branch-only QK LoRA, per-KV-group linear router, sampled-query KL plus
adaptive one-sided budget with a straight-through estimator, normalizer-space
merge, swish output gate, gated MLP. `test_ark_proto.py` checks the two branch
limits (`all retained == softmax`, `none retained == linear`), causality,
determinism, that the router gets gradients only from its own loss, that the
budget floor is met without collapse, and the memory accounting.

Simplifications, all reported with the results: naive O(T^2) branches (exact
math, no packing or log-space chunking), threshold 0.5, one sampled query per
sequence, budget pooled over the batch rather than per sequence, `alignment_weight`
1.0 in the task matrices (the released config uses 0.01; 0.01 collapses the
router to the budget floor at this scale unless runs are long).

## Commands

```bash
PY=/home/eclipse/.venvs/rebar-gpu/bin/python   # CUDA torch; CPU-only venv otherwise
$PY -m pytest research/ark_routing/test_ark_proto.py -q

# synthetic matrix: 4 tasks x 6 variants x 2 seeds, matched params/steps/data
$PY research/ark_routing/run_experiments.py --all --tasks mqar,binding,copy,needle \
   --variants softmax,linear,hybrid,ark,ark_random,ark_periodic --seeds 2 \
   --steps 500 --batch 16 --seq 128 --pairs 16 --device cuda --jobs 3 \
   --out results_synth.json

# byte-level LM and repair at Rebar width/heads (d128, 8L, 4H, 2 KV, hd32)
$PY research/ark_routing/run_experiments.py --all --tasks lm,repair \
   --variants softmax,hybrid,ark --seeds 2 --steps 400 --batch 8 --seq 256 \
   --d 128 --layers 8 --heads 4 --kv-heads 2 --head-dim 32 --device cuda --jobs 2 \
   --out results_bytelm.json

# representation probe (fact recall + induction) on trained byte models
$PY research/ark_routing/probe_representation.py --all --steps 300 --out probe_repr.json

# probe of the shipped Rebar arm: attention concentration, routing fidelity,
# router learnability, memory crossover
$PY research/ark_routing/rebar_probe.py \
   --ckpt /path/to/rebar-intent-v3d.pt --n-seq 12 --out probe_rebar.json

$PY research/ark_routing/analyze_results.py results_synth.json results_bytelm.json
```

## Results

The full tables are in `REPORT.md`. Summary at Rebar scale: Ark matches the
Transformer/hybrid on saturated recall tasks but loses 0.5-1.1 perplexity on
byte-level LM and repair at 1M and 3.08M matched parameters while storing
2.4-3.7x less memory; f16 is unusable and bf16 costs O(1) logit error. Probing
the shipped 3.08M arm: an oracle 10% retention keeps only 14-24% of attention
mass (cosine 0.26-0.61), 50% keeps 56-69% (cosine 0.82-0.92), and a learned
linear router reaches the oracle's mass - so the router is learnable but 10%
retention is too aggressive for Rebar. Memory-wise Rebar's KV is already
window-bounded, so Ark shrinks a fixed cost (5.5-9.3x) rather than the 32K
document memory. Recommendation: reject for the shipped 128-byte arm, and only
pilot an adapted version on the 2k long-document arm at ~50% retention.
