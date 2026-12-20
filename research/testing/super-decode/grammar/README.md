# Finding 04 - branch-tree grammar verification: measured test

Test of `research/findings/2026-12/super-decode/04-branch-tree-grammar-verify.md`
against the real Rebar checkpoint (`models/rebar-intent-v3d.pt`, band 64, tile 64,
window 128) and the shipped canonical tool-call grammar (`organ/grammar.py`
`ByteDFA` over `training/intent_data.py` CANONICALS + CODE_CANONICALS, 21
templates including `none`).

Every number below comes from the scripts in this directory run on this host;
commands and exit codes are in `COMMANDS.md`.

## Verdict

**Prediction 1 (branchpoint bytes >= 20%) is strongly confirmed: 60.1% of emitted
bytes, 91.3% of decode sweeps.** **Prediction 3 (exact parity) is confirmed:
8/8 prompts byte-identical.** **Prediction 2 (>=1.5x at b=4, D=2) is rejected on
this engine: the tree needs 7.2 rows per branchpoint and a 7-row call costs
2.96x a 1-row call, so the projected speedup is 0.76-0.81x, not 1.5x.** The
best measured configuration is narrow-and-deep, b=2 D=4: accepted 3.42 bytes
per event at 7.26 rows, 2.32x fewer sweeps, **projected 1.29x** - at the bottom
edge of the claimed range and still with optimistic acceptance. The 1.3-2x
range needs an *oracle* tree that chooses each level from the previous level's
verified logits, which one band-major forward cannot do. The measured frontier is also not the
"fan-out 2-4" the finding assumes: 90.8% of branch bytes are value-slot states
with a 121-wide frontier.

## 1. Grammar frontier structure (`dfa_battery.json`)

| quantity | value |
|---|---|
| DFA states | 447 (start 0) |
| terminal states | 64 |
| slot states / literal states | 249 / 198 |
| fan-out histogram, all states | 0:9, 1:187, 2:4, 3:1, 12:1, 64:60, 121:185 |
| fan-out histogram, slot states | 0:4, 64:60, 121:185 |
| fan-out histogram, literal states | 0:5, 1:187, 2:4, 3:1, 12:1 |

All wide frontiers are value slots (the `_SLOT_CLASS` free-value alphabet, 121
printable bytes, plus UTF-8 lead/continuation states at 64). Literal template
states are almost all forced: 187 of 198 have fan-out 1 and only 6 branch.

## 2. Real decode traces (`trace_bfcl40_seq.jsonl`)

40 BFCL-v3 simple prompts from `/data/bfcl_v3/BFCL_v3_simple.json`, decoded
greedily under the grammar with the current product loop (maximal forced runs
batched, `RB_MASKED_BATCH_FORCED` semantics), 32 new bytes max, real checkpoint.

| quantity | value |
|---|---|
| decodes / emitted bytes / sweeps | 40 / 1121 / 738 |
| mean bytes per sweep | 1.519 |
| branchpoint bytes | 674 = **60.1% of bytes**, **91.3% of sweeps** |
| branch bytes at slot states | 612 (90.8%); literal 62 |
| branch fan-out histogram | 121:612, 12:40, 2:22 (mean 110.6) |
| forced bytes | 447 (39.9%) in 57 runs, mean run 7.84, max 21 |
| terminal-state bytes | 34 |

Prediction 1 is confirmed with a wide margin. The finding's cost model
("mean branch fan-out 2-4") is not this grammar: branchpoints are dominated by
free-value slots, and the current loop already spends 91% of its sweeps there.

## 3. Tree-verify prototype (`grammartree tree`, b=4, D=2)

`decoder-rs/src/bin/grammartree.rs` in this worktree. At each branchpoint it
expands a width-4, depth-2 frontier tree, verifies every node exactly once by
snapshot/restore (prefixes shared), and commits the longest verified greedy
prefix; it falls back to a one-byte step if the tree misses the argmax.
8 prompts, 16 new bytes max, real checkpoint.

| config | events | fallbacks | parity | accepted hist | mean acc | mean nodes | rows/byte | sweeps base/tree | projected |
|---|---|---|---|---|---|---|---|---|---|
| b=4, D=2 | 30 | 0 | **8/8** | 2:27, 1:3 | 1.90 | 7.2 | 3.87 | 58 / 39 (1.49x) | **0.81x** |
| b=2, D=4 | 19 | 0 | 7/8 | 4:13, 3:2, 2:3, 1:1 | 3.42 | 7.26 | 2.18 | 58 / 25 (2.32x) | **1.29x** |

The b=2 D=4 parity miss is one prompt diverging at a 121-wide slot argmax after
13 identical bytes. Multi-row forwards reassociate their sums (the ABI says the
emitted sequence, not the logits, is the contract), so a near-tie argmax can
flip between a batched commit and sequential one-byte steps; the b=4 D=2 run is
8/8. The grammar/tree selection itself is exact: every accepted byte is checked
to be the full-frontier argmax at its node.

Actual prototype CPU: 37.9 s (b4d2) and 45 s (b2d4) vs ~1 s baseline - without
a tree attention mask each node is a separate forward plus snapshot/restore.

The prototype is exact but slow in its own right: without a tree attention mask
each node is a separate one-row forward plus a snapshot/restore, so it does 7.2
calls where a tree-masked forward would do one call of 7.2 rows.

## 4. Row cost of the real engine (`rowscale_single.csv`)

One call with n rows, single-threaded (`RB_POOL=0 RB_THREADS=1`), interleaved
round-robin over n with 40 reps, minimum over reps (the host runs many agents:
load average 60-80 during the session, so minimum CPU time is the least
contended estimator; medians are in the CSV too).

| rows | min ms | ratio to 1 row |
|---|---|---|
| 1 | 1.476 | 1.00 |
| 2 | 2.458 | 1.67 |
| 4 | 3.460 | 2.34 |
| 8 | 4.600 | 3.12 |
| 16 | 5.830 | 3.95 |
| 32 | 10.467 | 7.09 |
| 63 | 16.060 | 10.88 |

The marginal row costs 0.15-0.30 ms against a 1.48 ms one-row call: the
bandwidth-flat region is n ~ 1-2, **not** n = 7-17. A 7-row tree call therefore
costs ~2.96x a one-row call.

## 5. Projection and 1.3-2x condition

Projection method: replay the tree's own emitted bytes through the current
batched-forced loop and charge every call `t(rows)` from the table above
(baseline); charge the tree one `t(nodes)` call per event (tree, optimistic -
forced runs outside trees are omitted). This assumes the tree-masked forward
costs exactly one n-row call, which is the finding's own premise.

| config | rows/event | accepted/event | projected speedup |
|---|---|---|---|
| b=4, D=2 (measured) | 7.2 | 1.90 | **0.81x** (min-cost) / **0.76x** (median-cost) |
| b=2, D=4 (measured) | 7.26 | 3.42 | **1.29x** (min-cost) |

For a 1.5x win with D accepted bytes the tree must satisfy
`t(N) <= D*t(1)/1.5`: D=2 needs N <= 2 rows, D=4 needs N <= 4, D=8 needs
N <= 8. A width-b beam needs N ~ 1+b*D rows, so only b=1 satisfies it - and a
b=1 tree cannot be built before the forward (each level needs the previous
level's logits to know the greedy byte). With an oracle level-by-level tree the
projection does turn positive at depth (e.g. b=2, D=8: 8 accepted bytes at
t(17) = 6.06 ms vs 8 one-byte sweeps = 11.8 ms, ~1.95x), but that is sequential
expansion, not one band-major forward. Prediction 2 is therefore rejected for
the mechanism as specified; prediction 4 is confirmed (the win disappears once
the tree's rows leave the bandwidth-flat region).

## 6. Prediction scorecard

| # | prediction | result |
|---|---|---|
| 1 | branchpoint bytes >= 20% | **confirmed**: 60.1% |
| 2 | b=4, D=2 gives >=1.5x | **rejected**: 0.81x projected; best measured config is b=2, D=4 at 1.29x |
| 3 | exact byte parity | **confirmed**: 8/8 |
| 4 | win disappears past the row budget | **confirmed**: not bandwidth-bound at 7+ rows |

## 7. Residual

- **No tree attention mask.** The band kernel is position-anchored with no
  arbitrary mask, so the prototype verifies nodes one at a time and the
  speedup is projected from measured n-row costs, not measured end to end.
  Implementing a tree mask in the KV/band path was out of scope for a bounded
  prototype; the row-cost result already decides the question.
- **Parity is 8/8 at D=2 and 7/8 at D=4.** The D=4 miss is consistent with
  multi-row reassociation flipping a near-tie slot argmax; it is not proven.
- **Acceptance is an upper bound for a one-sweep tree.** The prototype expands
  level by level using each verified level's logits, which a single forward
  cannot do; a pre-built tree can only accept less.
- **Host contention.** Load average 60-80; pooled/deployed timings were
  unusable (e.g. rows=2 faster than rows=1), so the row curve is single-threaded
  and minimum-based. Ratios should be re-measured on an idle host.
- **Sample size.** 40 trace prompts (1121 bytes) and 8 tree prompts (30 events);
  larger samples would tighten the histograms, not the verdict.
- **No product flag.** No bounded flag was added to `abi_mask.rs`: with no tree
  mask it could only be a slower exact path, and the measurement rejects the
  premise. The prototype lives in the worktree bin only.
- The BFCL prompts were decoded under the shipped canonical battery grammar,
  not the BFCL registry-derived `BenchGrammar`; frontier structure is a
  property of the grammar family (wide slot states), not of one template set.
