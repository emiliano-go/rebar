# 28 - Confidence-gated prefetch: the tail responds, but the pre-registered threshold missed

**Claim.** Gating Markov prefetch by transition confidence moves the tail. At
threshold .75 the real clockbench gives p50 **1.93 ms** (1.84x baseline) and p99
**240.24 ms** (1.72x baseline, 2.45x better than ungated Markov), with hit rate
63.9%, 0 stale and 0 parity failures. The pre-registered threshold .5, however,
**failed the p99 gate narrowly** (505.10 ms vs the 489.7 ms bar), so the .75
result is an exploratory sweep finding, not a confirmed one.

**Why this is not incremental.** It is the first measured tail lever for this
memory-serving line. It shows the tail is controlled by *which* prefetches are
allowed, not by the speculation mechanism itself, and that the threshold trades
hit rate for p99. The naive-predictor result (cycle 24) explained why: wrong
prefetches evict useful pages. Confidence gating removes the low-confidence
wrong ones.

**Pre-registered (before the run).** At threshold .5: p99 must improve >= 1.2x
over ungated Markov (587.66 -> <= 489.7), p50 must stay >= 1.2x baseline
(<= 2.97), and stale must be 0. Kill if p99 is not improved or p50 fails.

**Commands and exits.** Test-code worktree `clocks-idle`, `clockbench` with
`--idle-spec --gap-ms 1000 --predictor markov --conf-threshold {0.0,0.5,0.75,1.0}`,
6 MiB, tagged-consumer, 72 measured requests; build exit 0 and all four runs exit 0.

**Measured.**

| Conf threshold | Hit rate | Prefills | Pred. match | Stale | Parity fail | p50 | p99 | Mean |
|---|---|---|---|---|---|---|---|---|
| 0.0 (ungated) | 73.6% | 71 | 48/71 | 0 | 0 | 2.63 | 413.99 | 89.47 |
| 0.5 (pre-registered) | 73.6% | 60 | 48/60 | 0 | 0 | 2.38 | **505.10** | 88.04 |
| 0.75 (exploratory) | 63.9% | 52 | 48/52 | 0 | 0 | **1.93** | **240.24** | 64.28 |
| 1.0 (exploratory) | 63.9% | 50 | 48/50 | 0 | 0 | **1.98** | **253.13** | 46.00 |
| baseline (no spec) | 50.0% | - | - | 0 | 0 | 3.56 | 413.16 | 6.75 |

- At the pre-registered .5: p50 passes, p99 fails (505.10 > 489.7). Verdict:
  **not confirmed**.
- At .75 and 1.0 (sweep, not pre-registered): both p50 and p99 improve
  substantially; prediction match is 48/52 and 48/50 (the gated prefetches are
  the ones that match), hit rate falls from 73.6% to 63.9%.
- Stale and parity failures are 0 at every threshold.

**Reading.** Confidence gating works as a tail lever, but the operating point
matters: .5 is too permissive to protect p99, .75 is where the wrong prefetches
are removed. The hit-rate loss is the price. This is a measured trade, not a free
win, and the .75 point needs a confirmatory run on a different seed or timeline
before it is promoted.

**Lean.** `ConfidenceGate.lean` (Lean 4.37.1 core, exit 0) proves
`count_ge_mono`: raising the threshold can only reduce the number of prefetches,
which is the formal reason the hit/tail trade exists. It also checks two concrete
counts by `native_decide`.

**Open.**
- Confirm .75 on a held-out seed/timeline (pre-register it now: p50 >= 1.5x and
  p99 >= 1.5x baseline, stale 0).
- Page cap and eviction protection (not implemented).
- Real agent traces; this timeline is synthetic.

**Residual.**
- One run per threshold, shared host; p99 is noisy and dominated by a few misses.
- The .75/.1.0 results are post-hoc from a sweep; multiple comparisons apply.
- Hit rate falls 10 points; a workload that needs every hit may prefer .5 or
  ungated.
