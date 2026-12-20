# Experiments - Coverage vs utilization

## E1 (run in-house, highest priority) - the 2x2 on Rebar's current LongMemEval run

For each of the 500 questions:

1. `covered`: are all gold evidence turns present in the packed context?
2. `path_covered`: on a 60-item annotated sample, are the turns that establish
   order/dependency present?
3. `correct`: EM / judge.

Report:

| | correct | wrong |
|---|---|---|
| covered | A | B |
| not covered | C | D |

If D >> B, coverage is the bottleneck. If B >> D, utilization is.

**Prediction from the literature:** D > B on multi-session and temporal items;
B > D on aggregation-heavy items.

## E2 (run in-house) - coverage vs k

Sweep k in {10, 20, 50, 100} and plot coverage and utilization separately.
If coverage keeps rising while accuracy flattens or falls, the extra evidence is
hurting utilization (stale/distractor), and an authority filter should be applied.

## E3 (run in-house) - reader swap at fixed coverage

Freeze the packed contexts for 100 covered questions and swap the reader
(two model sizes). Report the delta. This is Proxiima's reader-portability test
and tells you whether the remaining loss is reader or retrieval.

## E4 (plan) - path coverage annotation protocol

Define, for each of 60 questions, the minimal supporting path (turns + relations).
Two annotators; report agreement. Then compute P(path | result) for Rebar and
compare to the 9.62-62.34% range in the literature.
