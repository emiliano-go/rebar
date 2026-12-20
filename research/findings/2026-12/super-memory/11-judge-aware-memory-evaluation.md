# 11 - Judge-aware memory evaluation: a certified triple for state, answer and contamination

**Claim.** A memory score should be a triple with intervals, not a single EM:

- `I`: intrinsic state accuracy - does the store/assembled state contain the queried
  attribute, the current value, and the complete set, at the right time?
- `E`: extrinsic answer accuracy under a certified equivalence tier and a
  judge-error-aware significance region.
- `C`: contamination-bounded clean score - what `E` could be if some of the gain is
  from benchmark exposure rather than memory.

The signed gaps `E - I` and `I - C` attribute the failure. `E > I` means the reader is
compensating for bad memory (false positive) or the state probe is too strict;
`E < I` means retrieval/answer formation is leaving usable state on the table (false
negative). `I - C` estimates contamination of the memory itself.

**Cross-domain inputs.**
- `super-memory` C7: FEB-30 (`2610.22209`) finds a 16-point average intrinsic/
  extrinsic divergence, 44% of trajectories disagreeing, and memory-operation
  classification correct only 20% of the time. MemStrata (`2610.05343`) reports 95.0
  source-aware vs 92.6 reference-only. MemConflict (`2605.20926`) separates black-box
  answer accuracy from white-box support hit/rank. MemTrace (`2606.17328`) reports
  Fresh/Saturated/delta-Forget.
- `novel-eval-systems/02` equivalence certification: tiered labels with false-accept
  control; `03` judge-error-aware significance: three-way verdict over unknown paired
  overlap and unknown judge error; `04` reachability-stratified partial identification:
  sharp interval under contamination (15% contamination gives width .176 and certifies
  no 3-4 point improvement); `01` conformalized escalation gain.
- `breakthrough-lme/07` and `18`: EM under-reports, a single judge over-reports, and
  judge variance can exceed system deltas.

**Novelty versus the first pass and siblings.** C7 states the divergence; JAME builds
the Rebar-compatible estimator and decision rule from it. The judge siblings certify
*answer equivalence* but not *memory state*; FEB-30 measures state but not with judge
error or contamination bounds. JAME is the cross: a per-row triple whose components
come from different instruments, with intervals that decide when an organ ranking is
real. It also turns the intrinsic score into an answer gate: if `I` is low on a
state-dependent question, do not let a confident reader answer.

**Mechanism.**

```
for each row:
  I = score_state(expected_facts, assembled_state)       # exact/partial per fact
  E = judge_tier(answer) in {T0,T1,T2,T3}                 # certified equivalence
  C = partial_identification(E, contamination_model)      # interval, not point
report per type:
  I_hat, E_hat [judge-error region], C_hat [clean-score interval]
  gap1 = E_hat - I_hat
  gap2 = I_hat - C_hat
decision:
  rank organ A over B only if lower_bound(E_A) > upper_bound(E_B)
  if I_hat < tau and question is state-dependent: route to expand/qualify/abstain
```

- State facts are derived from the question type: for a count, the expected set;
  for current value, the latest valid value; for preference, the applicable rule;
  for temporal, the interval.
- Judge error is estimated on a calibration sample and propagated as a region, not
  subtracted as a point.
- Contamination is a sensitivity parameter: report the interval for several
  contamination fractions rather than asserting one.

**Combinations.** JAME with CEA (08): the certificate's `S` level is the intrinsic
probe and `J` is the equivalence tier, so a certificate can carry the triple. JAME
with IIMT (09): the interval index exposes versions and taint, which makes state
scoring exact rather than reconstructed from text. JAME with OCM (first pass 7):
credit updates should use `I` when state is checkable and `E` only when it is not.

**Contradictions.**
- *Judge is more informative than EM vs judge is noisy.* Both are true: the judge
  reduces equivalence error but adds variance. JAME uses a tier plus an error region,
  so it can report "T2, but the comparison is Undetermined".
- *Memory quality and QA quality move together vs diverge.* FEB-30 shows they
  diverge; MemStrata shows source-aware judging changes the number. JAME keeps both
  and reports the gap rather than choosing.
- *Contamination is binary vs graded.* The partial-identification approach treats it
  as an unknown fraction with a sharp interval; that is more honest than a flag, and
  it may certify nothing at realistic contamination. That is a feature.
- *Intrinsic probes can be wrong.* If the expected state is mis-specified, `I` is
  invalid. Keep an `unknown` state label and report the specification's coverage.

**Expected LME effect.** No direct EM gain from measuring; but the answer gate
(`I < tau` -> expand/abstain) could raise precision on state-dependent rows, and the
ranking rule prevents shipping an organ that only wins by judge noise. Predict +1 to
+3 EM from the gate, and a changed organ ranking at least once.

**Falsifiable predictions.**
1. Per-type `gap1 = E - I` has a stable sign across bootstrap: positive for types
   where the reader compensates, negative where retrieval is the bottleneck.
2. At least one first-pass candidate ranking flips when compared by certified lower
   bounds instead of point EM.
3. At 15% contamination, no 3-4 point improvement is certifiable.
4. Rows with `I` low and `E` high are enriched for wrong-evidence/correct-answer
   patterns; manual inspection of ten such rows confirms compensation in most.
5. The answer gate raises precision at a coverage cost; if coverage falls below 20%,
   it is not worth shipping.

**Test assignment.** Cheapest test: compute the triple on the 120-case independent-
judge sample. `I` needs expected-state annotations (the expensive part: about one
hour for 120 rows), `E` uses existing judge labels, `C` is an interval sweep with an
assumed contamination grid. Metrics: per-type gaps, certified ranking, gate
precision/coverage. Pass: predictions 1, 3 and 5. Owner: a test agent with saved rows
and judge labels; no model.

**Risks.** State labels are laborious and may encode the answer; judge calibration is
small; contamination is unknown; the triple can be all intervals and no decision, which
is a legitimate but unsatisfying outcome.

**Implementation sketch.** A Python evaluator over saved rows: `state_score`,
`judge_region`, `clean_interval`, `certified_compare`; output a per-type table and a
ranking. No model, no product code.
