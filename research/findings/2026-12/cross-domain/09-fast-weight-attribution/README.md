# Prove that the organ, not the training, caused the gain

Status: synthesis of 3 papers.
Themes: continual/test-time learning, fast weights, hybrid memory, methodology.

## Cross-paper findings

1. **TTT-aware training can improve a model without the fast weights doing the
   work.** `2612.20740` trains In-Place TTT variants (Frobenius, Delta, GDN, with
   and without write/decay gating) on a pretrained Qwen3-4B-Base. On RULER the
   average TTT-Effect - performance with inference-time updates on minus off within
   the same model - is 0.0, 0.1, 0.0 and -1.1 at 16K/32K/64K/128K. TTT-Benefit over
   a standard continued-pretraining baseline averages -0.3, -0.4 and -1.2 at
   32K/64K/128K. The outer loop progressively suppresses update magnitude to keep
   pretrained capabilities, and the model instead learns to attend to relevant
   evidence.
2. **"Shared memory helps" claims need the same control.** `2610.05484` reports
   +2.6/+2.1 RULER for shared over layer-private fast weights at equal state and
   active compute; the read-output Jacobian probe and write-freezing interventions
   are the reason the claim is credible. Without such interventions the gain could
   be a backbone effect.
3. **In hybrids the recurrent state may contribute almost nothing to recall.**
   `2609.33093` measures recurrent replacement recovering <1% versus >99% for KV,
   which is exactly the kind of counterintuitive attribution a mechanism paper
   needs to report.

## The transferable rule

For every organ in Rebar's mandatory fusion, report three numbers separately:

1. **Training benefit**: organ-trained model vs matched baseline trained without
   the organ (same parameters/tokens).
2. **Inference contribution**: same trained model with the organ enabled vs
   disabled at inference (the TTT-Effect analogue).
3. **Path attribution**: an intervention that isolates which part of the organ
   carries the effect (state swap, freezing writes, removing one route), not just
   an ablation of the whole organ.

If (2) is ~0 while (1) is positive, the organ is a regularizer or a backbone
change, not a memory. That is still useful, but it must not be sold as memory.

## Candidate mechanism for Rebar

**A per-organ ablation harness in the eval path, not in production.**
Each organ exposes `off`, `read-only`, `write-only` and `full` modes behind an
eval-only flag; every benchmark run records the mode, and results are stored with
the mode in the filename. The local judge scores the same traces under each mode to
separate answer changes from measurement noise.

Expected effect: no direct accuracy gain, but it prevents 3M-parameter budget
being spent on organs that are decorative - likely the highest expected value per
engineering hour at this scale.

## Experiments

See experiments.md for the exact 2x2 protocol and the decision table.
