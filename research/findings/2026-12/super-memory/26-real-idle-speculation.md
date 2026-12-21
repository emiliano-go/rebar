# 26 - Real idle-time speculation: p50 survives, p99 does not, and the gap must cover the prefill

**Claim.** With an oracle predictor and version-scoped pages on the real clockbench
harness, idle-time prefix speculation cuts TTFT p50 by **1.75x** (3.56 -> 2.04 ms)
and raises the tagged-consumer hit rate from 50% to **94.4%** with **0 stale** and
**0 parity failures**. It does **not** improve p99 (413 -> 476 ms, 0.87x), and the
"idle" assumption holds only when the gap is at least the measured prefill time
(~300-400 ms under host load): at a 20 ms gap, all 79 speculative prefills
overflowed the gap.

**Why this is not incremental.** It is the first real-harness execution of the
idle-prefill idea, not a queue simulation: the speculative prefill runs through
the actual routed decoder and the scoped prefix cache, and the hit is verified by
byte parity. The oracle predictor makes it an upper bound: a real predictor can
only reduce the hit rate.

**Pre-registered.** Survive if p50 improves >= 1.3x with 0 stale restores; kill if
< 1.3x or stale > 0. p99 was measured but not part of the gate.

**Harness patch (test code, not product).** A detached worktree at the clock test
commit (`a00b7dd9`) under `/data/agent-work/wt-super-memory/clocks-idle`:
`clockbench` gets `--idle-spec` and `--gap-ms`. Before each request, it prefills
that request's own prompt into the scoped cache during the preceding idle gap;
the request then restores it. Counters: prefills, hits, waste, prefill ms,
overflow over gap.

**Commands and exits.**

```
git worktree add --detach /data/agent-work/wt-super-memory/clocks-idle a00b7dd9   # exit 0
cd clocks-idle/decoder-rs
CARGO_TARGET_DIR=.../target cargo build --release --bin clockbench                # exit 0, 1m05s
./target/release/clockbench $DUMP --capacity-mb 6 --json                            # exit 0
./target/release/clockbench $DUMP --capacity-mb 6 --json --idle-spec --gap-ms 20     # exit 0
./target/release/clockbench $DUMP --capacity-mb 6 --json --idle-spec --gap-ms 1000   # exit 0
```

`$DUMP = /home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin`.

**Measured (tagged-consumer, 6 MiB, 72 measured requests).**

| Run | Hit rate | Stale | Parity fail | TTFT p50 | TTFT p99 | Overflow |
|---|---|---|---|---|---|---|
| baseline | 50.0% | 0 | 0 | 3.56 | 413.16 | - |
| idle-spec, gap 20 ms | 91.7% | 0 | 0 | **1.77** (2.01x) | 236.55 (1.75x) | **79/79** |
| idle-spec, gap 1000 ms | **94.4%** | **0** | **0** | **2.04** (1.75x) | 476.45 (0.87x) | **0** |

Idle counters at gap 1000: 79 prefills per config, hits 79/79/75 across three
repeats, waste 0/0/4, total prefill 24.8-31.9 s per run, overflow 0. At gap 20 the
prefill averaged ~400 ms and overflowed every time, so its p99 improvement is
not an idle-time result.

**Reading.**
- p50: survives (1.75x >= 1.3x, 0 stale). The mechanism is real.
- p99: not demonstrated (0.87x). The tail is dominated by prefill on misses; with
  4 misses in 72, the 99th percentile is still a prefill. Speculation cannot fix
  p99 unless admission reduces misses.
- The gap requirement is the practical constraint: idle speculation needs
  hundreds of milliseconds of idle time per request to be free. Agent sessions
  with tool calls or thinking pauses can provide that; a tight loop cannot.
- The oracle predictor is an upper bound. A real predictor's accuracy is the
  open parameter.

**Open.**
- Real predictor accuracy and version-match rate on agent traces.
- p99 via admission control, not speculation.
- Outcome-credited retention (which pages to keep) is still modeled.

**Residual.**
- One checkpoint, one host, shared load; the baseline p50 (3.56) differs from the
  earlier saved report (1.44) because of host load, so only within-run ratios are
  used.
- Gap is artificial (1 s before every request); the workload is not real.
- Oracle prefetch uses the exact next scope, so stale is 0 by construction; it
  tests the harness and the ceiling, not a predictor.
