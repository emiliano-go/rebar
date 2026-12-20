# 02 - Dependency-layer dispatch fusion and straggler-sized tiles

**Rank 4. Expected: 0-1% from fusing dispatches alone; 5-15% if the join is straggler-bound.**

## Claim
The 48 dispatches per token are not worth eliminating for the handshake cost - after the spin/ack pool the handshake is 0.05% of a decode step. They are worth restructuring because each join waits for the *slowest* worker, and per-band kernels have very different costs (attention vs MLP vs norm). Fuse independent kernels of one band into one job list per dependency layer, and claim 8-row tiles so the slowest kernel is spread across workers.

## Cross-paper evidence
- Local Rust prototype (`rust-dispatch`): zero-work handshake at 8 threads is **0.24 us** for a generation+ack spin barrier vs **16.9 us** for `std::sync::Barrier`; 48 dispatches = 11.5 us (0.05% of 22.9 ms) vs 0.81 ms (3.5%). A shared atomic counter costs **91 ns/op** vs **3.6 ns/op** per-thread (25x).
- `decoder-rs/src/model/runtime.rs`: generation-parity lists, batched claiming (~80 ns per fetch-add on eight cores), per-worker ack lines; pure static assignment "collapsed under load".
- Ternix (2611.36480): dependency-aware parallel scheduling is a first-class CPU deployment lever.
- vSkipper (2609.37062): layer skipping without route-guided cohort execution can decode *slower* than the base model; grouping rows by route is what turns skipped work into latency.
- VALSE (2610.07606): batched skipping clusters samples per layer into sub-batches to cut gather/scatter overhead.
- LiteCache (2511.14510): metadata/launch CPU time reached 68% of GPU compute - synchronization bookkeeping can rival the work it manages.

## Novelty vs prior work
The repo already has generation-parity job lists, batched claiming, per-worker acks, `Job::Call`/`par_rows`. This finding does not re-propose those; it changes the *granularity*: one dispatch per dependency layer (merging independent kernels) and claims sized by measured per-kernel cost rather than a fixed `n/nt` batch. vSkipper's cohort execution is the closest idea, but on a GPU serving stack; here the DAG is a single band's kernels on one CPU.

## Mechanism
Build the band DAG once (kernels are nodes, data dependencies edges), collapse to layers, enqueue each layer as one job list. Claim tiles of 8 rows from a per-layer counter. Measure per-worker layer times; if the max/mean ratio is >1.1, split the heaviest kernel first.

## Expected effects
- Handshake: 48 -> 12 dispatches saves 8.6 us/token (0.04%), not the win.
- If join idle time is 10% of a step, straggler-aware tiles recover most of it: +5-10%.
- Shared-counter contention: replacing one shared counter with per-worker counters is a 25x per-op change; if claims are hot, this removes a real serial fraction.
- CPU/RSS unchanged.

## Falsifiable predictions
1. Fusing dispatches alone changes decode by <1% (handshake arithmetic).
2. Per-worker busy-time variance across a band falls >=5x with 8-row tiles; join idle time falls proportionally.
3. If any dispatch path still parks on a futex, that path is >=3% of the step and removing it shows up as such.
4. 8 threads, not 16: siblings share vector units and cache, so 16 threads is slower on the same band.

## Implementation sketch and risks
A layer-level job list, a per-layer ticket counter, and 8-row tiles. Risks: job-list construction cost per band; over-splitting makes claim overhead (4.7-42 ns/task measured) comparable to work for tiny kernels; work must be deterministic and parity-gated.
