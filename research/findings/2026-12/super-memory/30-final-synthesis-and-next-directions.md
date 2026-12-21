# 30 - Final synthesis: the wall is joint, and the next investment is a choice

**Status.** Cycle 33 of the super-memory line. This consolidates the measured results; it does not re-argue them. The full detail is in findings 01-29, `INDEX.md` and the per-candidate test reports under `research/testing/`.

## The one-paragraph diagnosis

On the saved 500 LongMemEval rows, the system is a perfect selector and a weak rememberer. Multi-session has `EM = judge = pool recall = .0977` exactly, and `EM | pool = 1.000`. Every answer-side mechanism (ranker, gate, action policy, certificate, bracket, verifier) can only act on what the pool contains, and the pool contains the gold answer for about a quarter of rows. The pool is weak because the memory substrate is a bag of extracted facts with no reliable event table, and because a 3.08M reader cannot bind operands or verify candidates well enough to manufacture the missing aggregates. Presence, binding and verification are one joint wall, not three independent ones.

## Family ledger (measured)

| Family | Best measured number | Verdict |
|---|---|---|
| Pool manufacture (multi-view spans) | exact pool recall .514 on oracle evidence, r@25 .098 | supply works, selection does not |
| Answer programs (CAP/TSR) | TSR r@25 .268 vs rule .100; r@10 .190; CAP judge .634 -> .644 | best LME selector signal, still far from EM |
| Certificates / stacks (CEA, S6) | stack_4 3.4% coverage, 52.9% precision; no stack beats its best single | conjunction cancels |
| Binding heads (pointer, set, residual) | single .6625; set semantic .3217 held-out; relational .4706; residual .0218-.0280 | no cheap binder clears |
| Verification (count likelihood, static, per-event, trace) | 0/27 top-1; .25; 73/73 accepted with 0 gold; 0 traced | verifier family closed |
| Clock / version memory (TCEA, VSR, IIMT) | TCEA 0 answer changes; VSR EM +0; IIMT recall -5 | benchmark clocks coincide; no transfer |
| Aggregation views (DMAV, bracket, ASC) | DMAV LME exact 0 vs flat .1778; bracket coverage .4899, width 7; ASC synthetic count +.27, real LME null | views do not fix extraction |
| Keying (raw/typed n-gram, exact slots) | margin .002 and -.0042 against controls | no question-conditioned signal |
| Serving (row packing, multirow, prefix) | 4.5x kernel; 2-2.9x multirow; 50% hit / 0 stale / p50 1.44 ms; pool elision top-1 1.63x at KL .0169 | real wins, no LME accuracy |
| Capacity (memory-first n-gram tables) | heldout BPB 1.7805 vs dense 1.9975 at equal compute | the one capacity lever that moved past seed spread |

## The four measured facts that constrain any next attempt

1. **Selection is not the problem.** `EM | pool` is 1.000 on multi-session and `judge | pool` is 1.000 on every answerable type. A better ranker cannot help until the pool contains more gold.
2. **More views do not imply better selection.** Pool recall rose .464 -> .514 when a window view was added, while r@25 fell .118 -> .098.
3. **The arm cannot verify.** Four interfaces (absolute likelihood, static embedding, per-event yes/no, free-form trace) all fail. Any mechanism that needs the reader to choose among manufactured candidates is capped by this.
4. **Decode is the one place with large, reproducible wins.** Row packing is 4.5x on the band prototype, multirow is 2-2.9x cheaper than row-at-a-time, and prefix restore is 1,991-5,363x cheaper than prefill. These do not raise LME accuracy, but they are real.

## What is closed (do not retest)

- Extraction-rule retests (content overlap, imprint entries, verb-object patterns, state transitions) and learned synthetic taggers.
- Pointer/set/residual binding heads as semantic binding.
- Bracketed aggregation, DMAV LME transfer, ASC end-to-end.
- Certificate stacks and the S6 composition.
- Count-likelihood, static-embedding, per-event and trace verifiers.
- Dormant pool as zero-training memory; confidence-gated prefetch at .75; f16 at high row counts.
- Raw/typed n-gram and exact-slot keying as question-conditioned memory.

## What survives (measured)

- Band-level row packing (4.5x kernel), multirow decode (2-2.9x), prefix restore (huge prefill win), version-scoped restore (0 stale).
- TSR certificate shortlist as a recall@10-25 selector (r@25 .268 vs .100).
- Memory-first hashed n-gram capacity (BPB 1.7805 vs 1.9975 at equal compute).
- BFCL call fusion (+.21 pp) and the contract-typed binder (13.5% vs 6.0% argument EM-equivalent).

## The next investment is a choice, not a mechanism

The loop has tested the cheap mechanisms. What remains is expensive by nature:

1. **A stronger semantic extractor.** Real-distribution event/slot extraction needs either a larger model or substantial labeled training. Every cheap parser attempt failed; the wall is semantic, not structural. This is the only path that can move presence and binding together.
2. **Finish the serving wins.** Row packing, multirow, prefix restore and pool elision are measured; the composition is not. This raises throughput and TTFT, not LME accuracy, but it is the only place where the numbers are large and reproducible.
3. **Fix the measurement.** The local judge (.357) and independent judge (.566) disagree by 21 points, preference EM is structurally zero, and `contains_gold` is lexical. Before another accuracy claim, calibrate the judge and report the intrinsic/extrinsic triple.

**Recommendation.** Do not start another LME-accuracy micro-mechanism without (1). If the goal is capability, invest in the extractor; if the goal is a shippable win, finish the serving composition; if the goal is trustworthy numbers, do (3) first.

## Residual

- The pool-conditional table is one saved run; `contains_gold` is lexical.
- Most small-sample probes have wide intervals; the kills are mostly far from their bars, but ASC-BV and the confidence-gate were close.
- No Rebar model was trained or served in this line; the serving numbers come from the separate test worktrees.
