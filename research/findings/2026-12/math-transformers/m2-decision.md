# M2 decision: do not run the PSD carry as specified; re-specify or drop

Date: 2026-12-21. Branch `research/math-transformers`. Decision record, no new
compute.

## The registered M2 test

*Replace the pooled carry summaries with a whitened second-moment state at two
layers and improve needle recall beyond 256 bytes by at least 10 pp at equal
parameters.* Kill: below 5 pp, or trained anisotropy `A < 1.5`.

## Evidence now in hand

- **M1 is killed** on the real arm: whitened attention raises CE by 0.357 nats
  (sd 0.0176, 3 seeds), and the zero-shot gain was score-scale recalibration,
  not capacity (see `second-moment-attention.md`).
- **The carry contributes nothing measurable today**: needle CE at 300 bytes
  distance is 14.974 versus 14.956 with no needle at all, while local access is
  13.826 (`needle-carry-headroom.md`). The model also puts only 0.5% of its
  last-block attention on the needle even when it is local.
- **The PSD capacity advantage is small at high load**: nine-seed mean 0.278
  at `N = 512` (range 0.10-0.50), and a learned-bandwidth orthant read reaches
  0.40 with half the mathematical setup (`learned-bandwidth.md`).
- **Anisotropy is only 2.4-2.6** in the trained arm, so the `A < 1.5` kill
  clause is not triggered, but the whitening gain that motivated M2 is not
  there either.
- The matched-arm cost is 1.2 s/step single-thread (18.6 s/step at four
  threads), about two hours for 3 seeds x 2 arms x 1k steps.

## Decision

**Do not run M2 as specified.** The mechanism's two premises are both weak: the
carry's output is not used by the model (0.5% mass, far = absent), and the
second-moment read's advantage is a 0.28-versus-0 mean with overlapping
ranges. Even a successful recall improvement in the carry has to pass through
a readout that ignores it.

## Re-specification if the line continues

The only version with a mechanism-level chance is one that changes the read as
well as the store, and its pre-registered form would be: *a trained error-
correcting second-moment carry (delta-rule write) at two layers must lift
last-block needle mass above 20% and needle CE by at least 2 nats*, killed
below 5% mass or 0.5 nats. That is the same criterion already registered in
`needle-carry-headroom.md`; M2 as written (store-only, whitened) is subsumed
and dropped.

## Status

- **Measured:** M1 killed; far = absent; needle mass 0.5%; PSD mean 0.278;
  `A = 2.43-2.59`.
- **Decided:** M2 as specified is dropped; the read-and-store variant is the
  only surviving form, and it is not run yet.
- **Open:** the needle test of the read-and-store variant.
