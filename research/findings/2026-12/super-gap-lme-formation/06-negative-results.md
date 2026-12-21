# 06 - Negative results and stopped lines

These are measured failures, recorded so the next agent does not repeat them.

## N1 - Counterfactual stability is not a correctness signal (DAR, cheap form)

Prototype `dar.py`, 82 numeric cases with generic numeric atoms, operands
selected by session relevance, operator from question shape.

| Measurement | Value |
|---|---|
| base accuracy | .232 |
| AUC of leave-one-out stability for correctness | .444 (dev .259, test .642) |
| fully stable answers that are correct | 0/5 |
| ablations that land on the gold value | .071 (112 flips) |
| base rate of a correct answer | .232 |
| cross-binding agreement AUC (5 binding rules) | .472 |

Reading: removing an operand usually makes the answer *worse*, so a flip is
evidence against the new value, not for it. Agreement across wrong bindings is
not evidence either. The premise of "rehearse the counterfactual and keep what
survives" fails when the operand set is mis-bound - stability certifies the
wrong thing. It could revive only with a semantic verifier that knows which
operand is gold-relevant, which is the original problem. **Stopped.**

## N2 - Surface-form typing does not buy selectability

On 100 cases, filtering the pool by expected answer form (number, date, short,
list, sentence inferred from the question) cut mean candidates 2118 -> 659,
lowered pool recall .52 -> .39, and left r@25 at .20 (unchanged). Typing must
come from the operator that produced the candidate, not from the string.

## N3 - Object-phrase and category binding fail

`bind.py`, 32 money cases: nearest-noun object relevance scored .000 pool recall
(both for selecting operands and for expanding to the object's session). The
nearest-noun heuristic picks up function words and the wrong entity. Authority
filtering is the only binding signal that worked (.594 vs .281).

## N4 - Dedupe is not the missing aggregate lever

`bind.py`: user-stated amounts and user-stated deduped amounts give identical
pool recall (.594) and prior accuracy (.281). By the time authority filtering
has run, duplicate mentions are mostly gone. The duplicate-amount trap ($40 bike
lights mentioned twice) is real but rare relative to the binding error.

## N5 - More supply, less selection

Adding the bounded n-gram window view raised exact pool recall .464 -> .514 but
lowered r@25 .118 -> .098. Without a ranker that reads candidate type, a wider
pool is a worse pool. This is the same sign as the fused-pool finding (.178
recall, .007 emitted) at a different level.

## N6 - Constrained decoding has no independent value here

Form-only EM losses on 500 saved rows: **0**. A grammar that fixes form cannot
recover points that are not lost to form; it is a delivery layer for
manufactured values (finding 04), not a gain of its own.
