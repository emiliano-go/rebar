# 08 - Certified evidence admission: one certificate over pool, record, support and judge

**Claim.** The four gates of the first pass (pool, admissibility, support, judge) should
not be four independent heuristics. They are four levels of one certificate, and an
answer should be accepted only when the certificate passes at every level. The
practical payoff is not a new score but an answer to "which level removed the gold?"
The levels are:

- **P (pool)**: an audited interval on gold recall, with the bias sign from the
  capture-recapture determinant, not a point estimate from the pool alone.
- **A (admission)**: per-axis eligibility (principal, purpose, intent, consumer time),
  authority and currency, with a coverage ledger.
- **S (support)**: every demand in the question has a supporting record or an explicit
  gap; the support set is closed under the plan's AND/OR structure.
- **J (judge)**: a tiered equivalence label for the answer, with a bounded false-accept
  risk.

**Cross-domain inputs.**
- `novel-reasoning-systems/03` recall certificate: pool recall is unidentifiable from
  the pool alone; a uniform audit estimates shared misses `d`, and the sign of
  `a*d - b*c` says whether the pool-only estimate was optimistic. At detectability
  dispersion `alpha=4` the pool-only estimate is 38% below truth.
- `novel-eval-systems/02` equivalence-class certification: tiered equivalence with
  per-item certificates and false-accept control; T0-T2 certify with 0 false accepts
  and 67.4% fewer judge calls.
- `novel-eval-systems/03` judge-error-aware significance: with judge error `e=.207`,
  every one of 200 synthetic comparisons is Undetermined.
- `super-memory` 02/04 first pass: commit-time admissibility and the coverage ledger;
  plan-compiled retrieval and the insufficiency certificate.
- `2610.09348` BFR: direct sufficiency differs from annotated-support hits.
- `2612.25443` NER recall audit: no output-only method can correct shared misses.

**Novelty versus the first pass and siblings.** CAG (candidate 2) gates records but
does not certify that the pool can contain the answer. PCR (candidate 3) validates a
plan but does not close a proof over its demands. C7 (conclusion 7) says intrinsic and
extrinsic memory diverge but gives no estimator. The recall certificate prices the
pool but not admission, support or judge. CEA is the composition: a single
certificate object whose levels are audited, and a decision rule that reads the
lowest failing level. It is also the only one of the twelve candidates that makes
coverage loss *identifiable* rather than merely reported.

**Mechanism.**

```
certificate = {
  P: {recall_interval, d_hat, sign, audit_q, frame},
  A: {axes: {principal, purpose, intent, consumer_time},
      excluded_by_axis, gold_retained_estimate, authority_ok, currency_ok},
  S: {demands, supported, missing, closure: true|false, frontier},
  J: {tier: T0|T1|T2|T3, false_accept_bound, judge_calls}
}
decision =
  if not P.certified: expand_pool or abstain
  elif A has unresolved axis: route to next admissible support or qualify
  elif not S.closure: expand(missing demand) or qualify
  elif J.tier < T2: repair or abstain
  else: accept
```

The levels are ordered by *cost of being wrong*, not by pipeline order: P is
unidentifiable if skipped, A is irreversible if wrong (leakage), S is the most common
failure, J is the cheapest to fix by abstaining.

**Combinations.** P + A: an audited universe is also the frame for eligibility
estimation, so the audit sample can estimate what fraction of unretrieved items would
have been admissible. S + J: a support set that closes but whose answer is only T1
(equivalent after normalization) is a cheap accept; a T2 answer with a missing demand
is not. A + J: an inadmissible but judge-correct answer must be rejected, which is the
leakage case.

**Contradictions.**
- *Certify before ranking vs recall over precision.* Memanto (`2604.22085`) reports
  +20.4 points from raising `k` 10 -> 40, and DISCERN reports near-saturated recall
  pillars. CEA can say "don't rank an uncertifiable pool", which sounds like a
  coverage cut. Resolution: the certificate chooses between *expand* and *accept*; it
  does not impose a fixed precision policy. When P is uncertified, expand; when P is
  certified, stop paying for more rows.
- *Hard gates improve precision vs reduce accuracy.* CRT reduces wrong overwrites
  54 -> 4 but strict accuracy falls because it abstains. CEA's coverage ledger makes
  that trade a reported quantity; a gate that cannot show gold retention should not
  ship.
- *Intrinsic vs extrinsic.* A judge tier can certify an answer that the memory state
  does not support (generator compensation). CEA requires S before J, which blocks
  that case; if S is unavailable, the certificate is incomplete rather than passing.

**Expected LME effect.** Mostly precision and attribution, not coverage: +2 to +5
overall EM if the accepted set is 30-50% of rows at materially higher precision.
The largest per-type effect is expected on multi-session and knowledge update,
where S fails most often.

**Falsifiable predictions.**
1. On 120 saved rows, most certificate failures are at S, not P or J. If P or J
   dominates, the first-pass priority (pool/manufacture, judge calibration) is right
   and CEA adds less.
2. Accepted precision exceeds all-rows EM by at least 10 points at coverage >= 25%.
3. Per-level binding counts predict the per-type error profile: types with high S
   failure improve most from support expansion, types with high J failure from judge
   work.
4. If the audit frame is the pool itself, P's interval does not cover the true recall
   (the known failure of output-only estimation).

**Test assignment.** Cheapest test: offline certificate computation on the 120-case
independent-judge sample. Inputs already exist for S (gold sessions and answers), J
(judge labels), and P can be simulated by auditing the known gold universe. A is the
only new annotation (principal/time/authority per row), and can be approximated from
the session metadata. Metric: accepted precision, coverage, per-level binding. Pass:
prediction 2 with a bootstrap interval excluding zero. Owner: a test agent with no
model access; pure Python over saved rows.

**Risks.** The levels are not independent (P affects A's frame; S affects J's input);
the certificate can be vacuous if every level is "unknown"; the audit frame is
unknown in deployment; judge tiers are noisy. Keep an explicit `unknown` level and
never let it count as pass.

**Implementation sketch.** A `Certificate` struct with four optional levels and a
`binding_level()` method; deterministic checkers per level; a coverage ledger keyed
by axis; a replay harness over saved rows. No model change, no product code.
