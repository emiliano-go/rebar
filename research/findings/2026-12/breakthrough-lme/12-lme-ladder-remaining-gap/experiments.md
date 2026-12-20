# Experiments

## Prototype: three-way error budget on saved rows

**Purpose.** Attribute Rebar's LME error to retrieval, reading, aggregation, answer shape or measurement, so the next organ is chosen by share rather than by intuition.

**Design.**

1. For each of the 500 saved rows, classify the first failing stage in order: (a) gold session not retrieved; (b) gold session retrieved but no cited span contains gold; (c) cited span contains gold but the answer is wrong; (d) answer is a valid paraphrase judged wrong by EM but right by the independent judge; (e) the independent judge is wrong (audit 20 cases by hand).
2. Within (c), split by intent (aggregate vs lookup vs preference vs temporal) and by failure (wrong value, missing slot, stale value, wrong unit).
3. Report the share of the 51.3% independent-judge score each stage explains.

**Metrics.** Error share per stage; per-type; headroom estimate if that stage were perfect.

**Controls.** Two independent coders on 50 rows; report disagreement.

**Falsifiable prediction.** Stage (c) dominates (>= 40% of errors), with (a) below 15%. If (a) dominates instead, retrieval is still the constraint and the coverage probe's flat likelihood ratio needs re-examination.

## Prototype: decision table for the next organ

**Purpose.** Make the strategic call explicit and revisable.

| Observation | Choose |
|---|---|
| (c) dominates, aggregate intents | aggregate table + verifier (finding 05) |
| (c) dominates, lookup intents | second-opinion repair (01) / influence ledger (03) |
| (b) dominates | evidence organization and grounding gate (02) |
| (a) dominates | retrieval channels (existing qa-retrieval findings) |
| (d) large | tiered scorer (07) before any organ work |
| preference block large | rubric composer (10) |
| abstention block large | explicit abstention policy |

**Falsifiable prediction.** With the current numbers, (c) and the preference block dominate, so the next two organs are the aggregate table and the rubric composer; the scorer is needed in parallel to see the gains.

## Prototype: judge-comparability ladder

**Purpose.** Place Rebar on the published ladder without pretending the judges match.

**Design.** Score the same 100 saved Rebar answers with EM, F1, the local proxy, the independent judge, and (if available) a second independent judge. Plot each against the published systems' reported judge. Report the rank interval that survives all instruments.

**Metrics.** Span between instruments per system; overlap of Rebar's interval with the ladder.

**Falsifiable prediction.** Rebar's interval overlaps the full-context class (60-66) but not the 88+ systems on any instrument. If even the most lenient instrument puts it below 70, the reader is the binding constraint and organ work should be judged by cost per point, not by benchmark rank.
