# 24 - Compute-saving pool elision composes with row packing; weight-saving elision does not

**Claim.** Row packing amortizes weight traffic, so an elision that only removes
weight traffic (equal mean of the two routed experts, which still computes both
experts) adds almost nothing on top of packing. An elision that removes *compute*
(top-1 expert, half the expert rows) does compose: measured **1.63x end to end**
versus the full pool, or **1.353x over row packing alone**, at KL .0161 / top-1
.948. The quality cost is real and 15x above the .001 gate, so this is a
serving-speed candidate with a quality budget, not a free win.

**Why this is not incremental.** It splits "pool elision" into two mechanisms
with opposite composition behavior, which the earlier single-number reports
could not see: equal-mean looked like the best cheap map by KL, but it is the
wrong elision once rows are packed. It also gives the row-packing line its first
measured same-configuration composition rather than a modeled one.

**Pre-registered (before the grouped runs).** Survive if the elision variant is
>= 1.2x end to end over row packing alone; kill if < 1.1x. Quality is reported
separately against the .001 KL gate.

**Measured in one configuration.**

Commands (repo venv, one torch thread, CPU only; harness copied to
`research/prototypes/super-memory/pool_elision_grouped.py` and extended with a
grouped equal-mean variant):

```
TMPDIR=/data/agent-work/tmp .venv/bin/python pool_elision_grouped.py \
  --sections quality,speed --threads 1 --out .../pool-elision-grouped     # exit 0
TMPDIR=/data/agent-work/tmp .venv/bin/python pool_elision_grouped.py \
  --sections speed --threads 1 --out .../pool-elision-grouped2            # exit 0
```

Quality (first run; the second run re-fits the student and is not used for KL):

| Variant | KL | top-1 |
|---|---|---|
| row-packed exact | 0 | 1.0000 |
| row-packed equal mean routed 2 | .015462 | .9569 |
| top-1 routed expert (already grouped) | .016142 | .9482 |
| distilled student h64 | .126441 | .8719 |
| pool off | .191001 | .8200 |

Speed, end to end (second run, ms/tile; host load shared, ratios within run):

| Variant | e2e ms | Speedup vs full | Over row packing |
|---|---|---|---|
| full pool | 51.31 | 1.00x | - |
| row-packed exact | 42.48 | 1.21x | 1.000x |
| row-packed equal mean routed 2 | 40.25 | 1.27x | **1.055x** (not survived) |
| top-1 routed expert | **31.40** | **1.63x** | **1.353x** (survived) |
| distilled student h64 | 20.22 | 2.54x | 2.10x |
| pool off | 15.51 | 3.31x | 2.74x |

Pool-only time in the same run: full 96.005 ms, grouped exact 79.833, grouped
equal mean 77.907, top-1 37.431 (2.57x vs full).

**Reading.**
- Equal-mean preserves quality best (KL .0155) but still executes two experts per
  row; row packing has already amortized that weight traffic, so it adds only
  1.055x over packing. This is the measured version of finding 23's correction.
- Top-1 halves the expert rows, so packing and elision reduce different
  resources; it adds 1.353x over packing. Its KL (.0161) is essentially the same
  as equal-mean's, so the better speed/quality point is top-1, not equal-mean.
- The .001 KL gate is missed by 15x. This is not a free approximation; it is a
  deliberate trade of ~5% top-1 for 1.35x over packed decode.

**Lean.** `Amdahl.substitute_composition` (Lean 4.37.1 core, exit 0) bounds two
speedups that act on the *same* component by `T / max s1 s2`. Here row packing
and top-1 act on different components (weight rows vs expert rows), so the
theorem's hypothesis does not apply and composition is allowed. The proof is
consistent with the measurement; it does not predict the magnitude.

**Next larger test.** Quality-gated top-1: run the arm's task battery (or the
LME saved-row replay) with top-1 elision and a calibration set, and measure the
score at KL .016. If the drop is acceptable for the deployment, promote to a
serving candidate; if the .001 gate is mandatory, this branch is closed.

**Residual.**
- Shared host; absolute ms move by up to 2x, ratios are within-run.
- Torch 64-byte-tile e2e loop, not the full serving path.
- One arm, one top-1 map; a better 1-expert map (or a 1-expert student) could
  lower KL at the same speed and is the obvious follow-up.
- The second run's equal-mean 1.055x vs the first run's 1.106x is host noise;
  both are below the 1.2x bar.

## Cycle-18 larger quality test: practical gate passes, mandatory .001 gate closes it

Pre-registered before the run: a *practical* gate of KL <= .02 and top-1 >= .93;
the repo's *mandatory* gate is KL <= .001. Both are reported; the mandatory gate
decides promotion.

Command (extended held-out set: the original 11 texts plus 8 repo documents/code files
capped at 500 bytes, never fitted on):

```
TMPDIR=/data/agent-work/tmp .venv/bin/python pool_elision_grouped.py \
  --sections quality --threads 1 --out .../pool-elision-quality-large
# exit 0
```

| Variant | KL | top-1 |
|---|---|---|
| row-packed exact | **0** | **1.0000** |
| top-1 routed expert | **.016885** | **.9437** |
| row-packed equal mean routed 2 | .019377 | .9495 |
| distilled student h64 | .149507 | .8613 |
| pool off | .207041 | .8132 |

- Practical gate: top-1 passes (KL .0169 <= .02, top-1 .9437 >= .93).
- Mandatory .001 gate: **fails** by 16.9x. Under the established gate the branch is
  **closed**; no promotion.
- Neither top-1 nor equal-mean dominates: top-1 has lower KL but lower top-1 agreement.
  `QualityGate.lean` proves dominance is transitive and that neither variant dominates
  the other on these numbers.
- The larger set confirms the trade is stable (KL .0169 vs .0161, top-1 .9437 vs .9482
  on the original set), so the result is not a small-sample artifact; it is simply not
  good enough for the .001 gate.
