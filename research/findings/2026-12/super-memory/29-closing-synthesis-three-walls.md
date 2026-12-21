# 29 - Closing synthesis: three walls, what survives, and the next testable direction

**Status.** This closes the current super-memory research line after cycles 1-27. It is a synthesis of measured results, not a new candidate list. The next direction is stated with a pre-registered test and a kill criterion.

## The three walls

1. **Presence / substrate.** On the saved 500 LongMemEval rows, multi-session has `EM = judge = pool recall = .0977` exactly, and `EM | pool = 1.000`. When gold is present, the system answers it. The memory does not contain a clean, question-addressable event set. Four extraction substrates fail on the same 45 addressable rows: content overlap (MAE 38.2), imprint entries (exact .024), verb-object patterns (MAE 37.2), state transitions (MAE 37.8). More views raise exact pool recall to .514 on oracle evidence but selection of that pool is .098 (r@25). Presence is the wall.
2. **Binding.** Operand binding, not answer algebra, is the failure inside presence. Lexical binding to raw documents is .098-.195 exact; to imprint entries .024. The only measured binding circuit is a pointer head over frozen states (94% top-1 for literal copy), but synonym binding on held-out pairs is .3217 and relational binding is .4706 - both below their bars. No cheap head binds held-out semantic operands.
3. **Verification.** Even when candidates are enumerated, the model cannot verify them: first-byte likelihood ranked the gold count first in 0/27 rows (MRR .221 with evidence vs .255 without, chance ~.27). A static-embedding verifier reached .25 top-1 on real MS rows, and injecting its candidates lowered MS EM (.1053 vs .1128). The oracle ceiling is +.188 on 56 rows, so the prize is real and the verifier is missing.

## What survives (measured)

- **Decode row packing:** 4.5x on the band prototype; multirow 2-2.9x cheaper than row-at-a-time; the real serving path is serialized at 353 rows/s.
- **TSR shortlist:** certificate-only r@25 .268 (heldout .310) vs rule prior .100; r@10 .190 vs .070; r@1 .066 vs .032. Pairwise reranking over the shortlist did not beat the generator under leave-one-type-out.
- **Memory-first capacity:** hashed n-gram tables at equal compute reach held-out BPB 1.7805 vs dense 1.9975 (super-gap-model-learning). This is the one capacity lever that moved a held-out metric past the seed spread.
- **Versioned prefix restore:** 0 stale restores, 50% vs 36.1% hit rate at 6 MiB, p50 TTFT 1.44 vs 9.53 ms.
- **Call fusion:** BFCL 29.07 -> 29.28 overall (+0.21 pp), all gains from rows with >= 2 partial calls, 0 losses.

## What is closed (measured)

Pointer-cardinality as semantic binding (held-out synonym F1 .3217, relational .4706, residual corrections .0218-.0280); bracketed aggregation (coverage .4889, median width 7); DMAV LME transfer (exact 0 vs flat .1778); extraction-rule retests (four substrates); dormant pool as memory (routing entropy unchanged); confidence-gated prefetch at .75 (held-out seed p50 0.73x, p99 0.275x); the S6 certificate stack (conjunction cancels); ASC-BV with the available verifier.

## Newest probe: a broad n-gram pool is not question-conditioned

`engram_answer_probe.py` (exit 0, 2m19s): a hashed n-gram lookup over evidence sentences, queried by question n-grams, reaches gold r@1 .13 / r@5 .314 / r@10 **.428**, against the fused pool .178 and contains_gold .256. The pre-registered .20 bar is passed. But the **shuffled-question control reaches r@10 .43**, so the pool is broad, not question-conditioned: extracting many values from many sentences contains gold regardless of the query. The mechanism is not established.

## Next direction (pre-registered)

Question-conditioned conditional memory. Test: same n-gram table, but require `r@10 >= .20` **and** `r@10 - shuffled_r@10 >= .10`; kill if the margin is < .05. Current margin is -.002, so the query-conditioned claim is killed and only the broad-pool artifact remains. A larger test is justified only if a new keying scheme (entity/attribute slots rather than raw n-grams) clears the margin.

The alternative direction is the true idle-wall-time trace: the confidence-gated prefetch failure was caused by virtual idle time, so a workload trace with real gaps and real idle CPU is required before any further speculation work.

## Code/Lean in this cycle

- Code: `engram_answer_probe.py`, exit 0, r@10 .428 vs shuffled .43.
- Lean: `Speculation.lean` and `ConfidenceGate.lean` rechecked, exit 0 (Lean 4.37.1 core, no GUI). No new theorem is claimed for the n-gram probe; it is a measurement, not a mathematical identity.

## Residual

- One saved run; `contains_gold` is lexical; the n-gram probe's candidate extractor is heuristic and its control is a single shuffle seed.
- The pool-conditional table is from one run and should be re-measured before being treated as a law.
- Most decode gains are substitutes inside one bandwidth/KV budget; no serving candidate has been promoted end-to-end.

## Cycle-28 update: typed question conditioning is killed

The pre-registered next direction was question-conditioned conditional memory
with a shuffled-control margin >= .10 r@10 (kill if margin < .05). I tested the
typed version: the n-gram pool plus an answer-type filter and a question-verb
match.

Command: `python3 typed_engram_probe.py`, exit 0, 7.1 s, 500 rows.

| Metric | Value |
|---|---|
| r@1 / r@5 / r@10 | .144 / .376 / **.500** |
| shuffled-content control r@10 (same type filter) | **.498** |
| margin | **.002** |
| pre-registered survive (margin >= .10) | false |
| pre-registered kill (margin < .05) | **true** |

Typing and verb matching raise the absolute number (.428 -> .500) but the
control rises identically (.430 -> .498). The boosts are not content-
conditioned; they mostly encode the answer-type prior, which the control keeps.
Verdict: **killed** for this keying scheme. No larger test is justified. A
future attempt would need a keying scheme whose shuffled control cannot share
the signal (e.g., exact entity-attribute slot matching), and it must clear the
same margin.
