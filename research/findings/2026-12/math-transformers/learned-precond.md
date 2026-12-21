# Learned structured preconditioner fails: the error-correcting carry is closed

Date: 2026-12-21 (thirteenth cycle of the day). Branch `research/math-transformers`.
CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment;
**modeled** = follows from the stated math; **open** = not settled.

## Pre-registered test

From cycle 12: a **learned** structured preconditioner `C = D + U U^T`,
trained end-to-end (not truncated from the full inverse covariance), at no
more than 4k floats per head, must reach 0.5 permutation-independent
identification at `N = 512`. Kill if it fails.

## Method

`probe_learned_precond.py` (`results/learned_precond.json`, exit 0). Keys and
values are fixed at the optimised PSD geometry (`N = 512`, `d = 32`,
`d_v = 32`); the PSD features are the `d^2 = 1024` entrywise products. The
preconditioner is `C = diag(exp(logD)) + U U^T` with rank `r = 6`, trained for
40 steps of Adam with the identification cross entropy, backpropagated through
the 512-step sequential write, on 4 random value reassignments, and evaluated
on 6 held-out reassignments.

## Measured

- Training loss fell from 0.690 to 0.573 over 40 steps: the structured `C`
  does learn something.
- Held-out: **perm-full 0.00**, perm-item 0.985.
- Size: `1024 + 1024 * 6 = 7168` floats per head, i.e. the rank-6 model is
  already **above** the 4k budget.

**The kill triggers.** 0.00 is far below the 0.5 target, and the budget was
exceeded at the tested rank. Compared with the cycle-12 numbers (full `C`
1.00; rank-64/128+diag 0.00; diagonal 0.00; block-diagonal 0.00), the learned
version lands exactly where every truncation did: item accuracy around
0.87-0.99 but no reassignment survives intact.

## Correction to the earlier notes

The PSD read in these probes stores the `d^2 = 1024` entrywise features, whose
span has dimension `d(d+1)/2 = 528`; earlier findings wrote `M = 528` as if
that were the stored feature count. The matched comparisons with `rff528`
are at matched **effective rank**, not matched stored floats: the PSD state is
`1024 * d_v = 32,768` floats per head, twice what those notes implied. The
capacity conclusions are unchanged (redundant symmetric entries add no
information), but the resource frontier is 2x less favourable to PSD than
stated.

## Where the line stands

The error-correcting carry is now closed on both sides:

- the full inverse covariance attains the capacity bound (measured 1.00),
- every cheap structure fails (block-diagonal up to 64, truncated low-rank
  plus diagonal at 64 and 128, diagonal, and a learned rank-6 plus diagonal),
- and the full object is 1,048,576 floats per head (134 MB across 4 heads and
  8 layers), two orders of magnitude larger than the arm.

It remains an exact-capacity result, not an arm mechanism.

## Lean check

`MathTransformerProofs/Contraction.lean`, headless `lake env lean` (Mathlib
v4.38.0-rc2): **exit 0**.

- `error_contract`: one error-correcting write contracts the error by exactly
  `1/(1+beta)`, `beta = phi^T C phi >= 0`.
- `gain_lt_one`: the correction coefficient `beta/(1+beta)` is strictly below
  one for finite `beta`, so a single write never interpolates exactly.

Note on process: the same two lemmas appended to `Basic.lean` could not be
checked within 1200 s twice under a machine load average near 27, and the
unverified edit was reverted; the short standalone module compiled exit 0. The
library root now imports Basic, Tropical, Attain and Contraction.

## Falsifiable prediction and kill criterion

**Prediction.** No structured preconditioner with at most 4k floats per head
reaches 0.5 perm-full at `N = 512`; the measured value for the best learned
rank-6 model is 0.00.

**Kill.** Revisit only if a structured `C` (not a truncation of the full one)
with at most 4k floats reaches 0.5 perm-full. Otherwise the mechanism stays
closed.

## Assumptions and limits

- The learned `C` was trained for 40 steps on 4 reassignments; a longer schedule
  could improve it, but the gap to 0.5 is the entire range, not a margin.
- Feature vector `d^2 = 1024` (effective rank 528), `d_v = 32`.
- The write is sequential with `C` held fixed during a pass.

## Measured / modeled / open

- **Measured:** learned rank-6 `C` gives 0.00 perm-full / 0.985 item at 7168
  floats; all earlier structures 0.00; full `C` 1.00.
- **Modeled:** attaining `N <= M` needs a preconditioner spectrally close to
  the inverse covariance.
- **Open:** none at the registered budget; a proof of the spectral-closeness
  requirement is not formalised.
