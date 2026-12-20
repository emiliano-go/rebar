# Experiments for 08-specialist-composition-depth

## Goal
Test whether Rebar's organ specialists are better composed at intermediate depth, and whether a
learned router beats a deterministic selector.

## Design
- Arm A: final-logit distillation from specialists.
- Arm B: intermediate-layer auxiliary losses at the layers with highest specialist-student divergence.
- Arm C: B + dynamic layer selection by recent loss.
- Arm D: deterministic organ selector (rule predicate) vs learned router over the same specialists.
- Metrics: LME EM, BFCL overall, per-organ behavior accuracy (does the reader behavior appear in the right cases?), seeds >=3.

## Procedure
1. Train each specialist separately (reader, verifier, tool policy, abstention).
2. Measure per-layer KL between specialist and base on held-out data; rank layers.
3. Run A/B/C at matched compute; run D with identical specialists.
4. Measure branch-category alignment for D: do routed examples actually cluster by organ?

## Controls and leakage checks
- Same specialist checkpoints across arms.
- The layer-selection signal must not use eval labels.
- Report per-seed spread; the SpecDrop null means a small positive must be treated as noise.
- Check that the composed model does not merely average (compare to an equal-weight ensemble of specialists).

## Cheap CPU pre-check (feasible now)
Compute branch-category alignment on synthetic routing data: cluster examples by category, route by a
k-means over features, and measure adjusted mutual information. Command sketch:
`python3 routing_alignment.py --clusters 7 --features synth.npz`.
This estimates whether routing has anything to address before spending training compute.

## Expected outcome
B/C should beat A if depth matters at Rebar's size; D should beat a learned router only if alignment is high. If all arms tie, keep the simplest final-logit composition.
