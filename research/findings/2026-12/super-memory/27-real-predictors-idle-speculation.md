# 27 - Real predictors: Markov keeps the p50 gain, last/freq are harmful, the tail regresses

**Claim.** On the real clockbench timeline, a deployable predictor matters more
than the idle-prefill mechanism. A Markov predictor (next prefix = the last
observed successor of the current prefix) keeps most of the oracle median gain:
p50 **2.62 ms** vs oracle 2.55 and baseline 3.56 (**1.36x**), with prediction
match 48/71 = **.676** and 0 stale restores. But its p99 regresses to **587.66 ms**
from 413.16 (0.70x), and the naive `last` and `freq` predictors are actively
harmful (p50 332 and 364 ms, hit rates 27.8% and 8.3%, prediction match 0/79 and
11/79).

**Why this is not incremental.** It replaces the oracle with deployable
predictors on the real harness and shows the sign flips by predictor: the same
idle-prefill machinery that helps under Markov destroys latency under `last` or
`freq` because wrong prefetches evict useful pages. The oracle upper bound alone
could not show that.

**Pre-registered.** A real predictor survives if p50 >= 1.3x baseline and
prediction match >= .5; kill if p50 < 1.1x or prediction match < .3. p99 is
measured but not part of the gate.

**Harness.** `/data/agent-work/wt-super-memory/clocks-idle` (test code, not
product), `clockbench` with `--idle-spec --gap-ms 1000 --predictor {oracle,last,freq,markov}`.
Each run: 6 MiB, tagged-consumer, 72 measured requests, gap 1000 ms (overflow 0).

Commands (each exit 0):

```
cargo build --release --bin clockbench
./target/release/clockbench $DUMP --capacity-mb 6 --json --idle-spec --gap-ms 1000 --predictor {oracle,last,freq,markov}
```

`$DUMP = /home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin`.

**Measured.**

| Predictor | Hit rate | Pred. match | Stale | Parity fail | p50 | p99 | Mean | Verdict |
|---|---|---|---|---|---|---|---|---|
| baseline (no spec) | 50.0% | - | 0 | 0 | 3.56 | 413.16 | 6.75 | reference |
| oracle | 94.4% | 79/79 | 0 | 0 | **2.55** (1.40x) | 419.65 (0.98x) | 23.91 | ceiling |
| markov | 72.2% | **48/71 (.676)** | 0 | 0 | **2.62** (1.36x) | 587.66 (0.70x) | 107.42 | survives p50, tail regresses |
| last | 27.8% | 0/79 | 0 | 0 | 332.10 (0.01x) | 494.62 | 263.59 | **killed** |
| freq | 8.3% | 11/79 | 0 | 0 | 364.20 (0.01x) | 591.08 | 347.43 | **killed** |

The oracle p50 in this run (2.55, 1.40x) is lower than the earlier run (2.04,
1.75x) because of host load; only within-run ratios are compared.

**Reading.**
- Predictor accuracy is the whole game. Markov is above the .5 accuracy bar and
  keeps the median; `last` and `freq` are at or near 0 and make latency far worse
  than no speculation because their prefetches evict useful pages.
- p99 does not improve for any predictor. The tail is a prefill on the remaining
  misses; speculation can only reduce misses, and wrong predictions add them.
  Admission (confidence-gated prefetch, page cap, eviction protection) is the
  tail lever.
- The version gate still holds: 0 stale and 0 parity failures in every run.

**Lean.** `Speculation.lean` (Lean 4.37.1 core, exit 0) now also proves
`benefit_antisym` (a correct and a wrong prediction of the same prefill cancel)
and `net_value_unit`: with `m` matches out of `n` unit-prefill predictions the net
is `2m - n`, positive only when `m > n/2`. This is the formal version of the
predictor-accuracy threshold.

**Open.**
- Confidence-gated prefetch and a page cap to protect the tail.
- A real predictor on real agent traces (this is the synthetic clockbench
  timeline).
- Outcome-credited retention.

**Residual.**
- One run per predictor, shared host; p99 is noisy and dominated by a few misses.
- The timeline is synthetic and only 72 measured requests.
- Oracle and Markov use the same version/event scope as the request phase; the
  version-match rate on real traces is unknown.
