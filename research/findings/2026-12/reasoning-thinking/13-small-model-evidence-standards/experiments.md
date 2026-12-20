# Experiments for 13-small-model-evidence-standards

## Goal

Make every Rebar reasoning claim falsifiable: a protocol that can return a null, and does.

## Design

A standing evaluation card for any reasoning organ change:

- Seeds: >=5 training seeds (or a stated reason), with per-seed results and the spread.
- Anchors: base checkpoint and rules-only pipeline.
- Metrics: pass@1, pass@k (k = deployed budget and 16/64), official BFCL, LME EM/F1, battery recall/precision, abstention.
- Slices: compound, dependent, negation, single; question type for LME.
- Format audit: markdown rate, answer length, strict vs flexible accuracy.
- Training telemetry: zero-reward-variance group fraction, importance ratio mean, entropy, response length.
- Judges: >=2 families, raw scores, agreement reported.
- Statistics: paired McNemar with BH correction; effect size with CI.

## Procedure

1. Fill the card before the run, including the smallest effect that would change a decision.
2. Pre-register the comparison set and the stopping point.
3. Run, then report every arm, including ones that failed or were abandoned, with the same card.
4. If the card cannot be filled (e.g., one seed only), label the result "exploratory" and do not put it in the INDEX as a finding.

## Controls and leakage

- Held-out cases by problem/document, never by turn.
- No tuning on the test slice; if tuned, say so and report the untuned number too.
- Filtering and threshold choices need multiple-comparison correction.
- Report the number of cases, not only percentages.
- Re-run a suspicious jump (>5 points) with forensics before believing it.

## Cheap CPU pre-check

For any existing result table, compute a paired McNemar from the per-case outcomes (if stored) and the seed spread. A five-line script over the JSON artifacts in `research/results/` decides whether the stored claim is already noise-dominated. Do this for the think and vote artifacts before citing them.

## Expected outcome

Most historical Rebar reasoning gains that lack per-case paired data will be labeled exploratory; the ones with paired data (the 15/12 ON/OFF pair, the composed probe arms) will survive. The immediate value is a list of which existing claims are load-bearing and which need re-measurement.
