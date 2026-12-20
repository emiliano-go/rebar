# Experiments - Protocol, not property

## E1 (executed, CPU) - variance decomposition of a Rebar-style LME slice

Purpose: show that scorer choice can rival or exceed the effect of an organ under test.

- Data: 200 saved LME answers from one run, stratified by question type.
- Scorers: (a) exact match, (b) token F1 with a fixed threshold, (c) local LLM judge
  with the current rubric, (d) the same judge with anchors reversed, (e) the same
  judge with a different score scale (0-100 instead of 1-5).
- Analysis: per-item pass/fail matrix; report per-scorer pass rate, the rank of each
  scorer's ranking of the same 20 systems (or of 20 bootstrap resamples of items),
  and a two-way variance decomposition (item x scorer).
- Decision rule: if the scorer component of variance exceeds the organ effect
  (measured in E2 of finding 06), no organ can be promoted on a single scorer.

## E2 (executed, CPU) - harness bridging

- Take one baseline checkpoint. Score it with the old harness and the new harness.
- Take one candidate. Score it with both.
- Report the 2x2: baseline_old, baseline_new, candidate_old, candidate_new. The
  organ effect is the difference of differences; the harness effect is the mean
  off-diagonal shift.
- Decision rule: if |harness effect| > |organ effect|, report the comparison as
  undecided until repeats shrink the interval.

## E3 (plan) - protocol card

For every reported LME/BFCL number, record: judge model and version, scoring prompt
hash, rubric text hash, scale, threshold, answer parser, harness commit, decoding
parameters (temperature, top-p, max tokens), repeat count, and the dataset revision.
Reject any run missing a field that is known to matter (scoring mode, harness).

