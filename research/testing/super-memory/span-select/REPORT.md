# Span selection on gold-in-store rows: exact negative; commit-policy curve for the judge

Date 2026-12-21. Worktree `/data/agent-work/wt-memory-next`. CPU, saved rows.
Pre-registration: `PRE-REGISTRATION.md`. Code: `span_select.py`, raw
`results.json`.

## Span selection (pre-registered)

Population: 261 answerable rows where the SQuAD-normalised gold is verbatim in
the store (the earlier stricter normaliser gave 258; the difference is article
handling). Gold-blind candidates: top-4 question-overlap windows (32 tokens),
stopword-bounded spans of length 1-8. Selector: L2 logistic on 7 features,
5-fold CV by row, override threshold chosen in-fold for EM with fallback.

| Quantity | Value |
|---|---|
| rows | 261 |
| candidate recall (gold among candidates) | **.5402** |
| mean candidates/row | 308.0 |
| subset baseline EM | .4061 |
| selector top-1 EM | **.0498** |
| override coverage | .0000 |
| overall EM with fallback | .2617 (unchanged) |
| judge with fallback | .3574 (unchanged) |
| answered | 384 (unchanged) |

Gates: G1 candidate recall >= .80 **fail** (.5402); G2 selector >= subset
baseline + .10 **fail** (.0498 vs .4061); G3 overall >= .36 **fail** (.2617);
G4 no drop, pass trivially because the in-fold threshold never fires.

The negative is sharp: the reader already gets 40.6% of the gold-in-store rows
right, the candidate generator misses gold on 46% of them, and the learned
selector ranks a correct span first only 5% of the time. Exact-copy candidates
plus a cheap selector do not fix span selection at this data size; the
selector is worse than doing nothing, and the pre-registered policy correctly
refuses to override.

## Commit policy for the judge (operationalising calibration)

Policy: commit when the local judge says yes (or when f1 >= tau), escalate
everything else to the independent judge. Realised accuracy against the
independent labels is .5221 for every tau by construction (escalated rows are
judged), so the only trade is committed precision vs escalation cost, on the
113 paired rows:

| tau | committed | coverage | committed precision | escalated | realised acc |
|---|---|---|---|---|---|
| local yes only | 44 | .389 | **.9773** | 69 | .5221 (61.1% cost) |
| .7 | 46 | .407 | .9783 | 67 | .5221 (59.3% cost) |
| .5 | 50 | .442 | .9400 | 63 | .5221 (55.8% cost) |
| .2 | 62 | .549 | .8710 | 51 | .5221 (45.1% cost) |
| commit all | 113 | 1.000 | .5221 | 0 | .5221 (0% cost) |

The local yes is a .977-precision commit at 38.9% coverage; escalating the
rest buys the independent judge's accuracy at 61.1% of its cost. A tau of .2
cuts escalation to 45.1% but lowers committed precision to .871.

## Measured / modeled / open

- Measured: candidate recall, selector EM, override coverage, realised
  accuracy/coverage of the commit policy on the 113 paired rows.
- Modeled: none claimed; the .5221 realised figure is the independent judge's
  own label rate, not truth.
- Open: a better candidate generator (gold missing on 46%) and a stronger
  selector; a held-out larger paired set for the commit policy.
