# Experiments - small-model ceiling

## E1 (MEASURED) Infeasibility with a 4B-class multi-turn cap

Using the official weights from finding 01: with multi-turn = 27 and non-live =
live = 100, overall = 75.7 < 80. Reaching 80 requires multi-turn of at least 40
even at perfection elsewhere, and about 70 at realistic 85-90 section scores.

## E2 (PROPOSED) Oracle ablation to separate harness from model

On a 50-item subset per category, replace Rebar's output by the gold call on
(a) turn 1 only, (b) every turn with observations replayed, (c) every turn
without observations. The gap (b) - (c) is the harness value; (a) is the
single-turn competence. This is CPU-only and uses the official checker.

## E3 (PROPOSED) Rules-only ceiling estimate

Disable the model and let the deterministic rules layer emit when fully
resolved, otherwise suppress. Report coverage and accuracy. This gives the
floor that any future model work must beat, and shows which categories are
already rulable (routing) versus not (multi-turn arguments).

## E4 (NOT RUNNABLE HERE) Distillation data efficiency

If training is ever permitted: fine-tune a small student on verified multi-turn
trajectories from a strong teacher; measure BFCL multi-turn per 1K trajectories.
Requires GPU and model servers, out of scope in this environment.
