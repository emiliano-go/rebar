# Candidate 5 - Calibrated commitment with qualified answers (CCSQA)

Bench: LME. Status: the parents are measured (AAP, JAME, the certificate
audit); the controller itself is a design.

## The failure it is built from

The answer-act policy (AAP) was the one memory organ whose *utility* improved:
paired utility +.052 [+.012, +.092] on 500 rows and +.094 [+.041, +.159] on the
85-row held-out split. It did so while **losing EM** (.200 versus .268 forced;
held-out .2353 versus .2588) because its acts were heuristics over a support
graph, not decisions over certified claims. Meanwhile:

- CEA's full certificate conjunction reached only 5% coverage at precision 1.0;
  the judge level alone reached 36.7% coverage at +48.6 points. The problem was
  the conjunction, not the levels.
- JAME showed the measurement is three numbers, not one: E = .566, I = .424,
  gap = +.186 [+.058, +.312]; a single judge score hides which layer failed.
- The certificate audit in this pass (candidate 1) found that archive-support
  tiers do **not** order by judge accuracy: T0 .40 (n=5), T1 .59 (n=39),
  T2 .74 (n=19), T3 .40 (n=50) - and EM orders differently (T1 .405 > T0 .351 >
  T2 .133). Support multiplicity is not authority.
- Naive type-directed truncation of answers lost EM (.2830 -> .2681): a
  surface rule without a certificate is a coin flip.

## Mechanism

1. **Certificate (proof).** Every candidate answer carries (value, demanded
   type, derivation, premise set, checked/unchecked premises, conflict set).
   Levels: `closed` (all premises checked, one value), `qualified` (two or more
   certified values conflict), `open` (a named premise is missing), `none`.
2. **Calibrated risk per level (learned small model).** A 3M-arm calibrator maps
   (level, type, support pattern, clock state, conflict shape) to P(correct),
   with a learn-then-test threshold on a synthetic calibration stream. The
   stream is generated from archives: sample a question whose answer a session
   states, then corrupt the evidence in controlled ways (drop the session, swap
   a near-miss value, add a distractor, change a date). The label is known by
   construction, so no benchmark answer is used.
3. **Commitment policy (decision).** Choose answer / qualify / ask / abstain by
   maximising expected utility under the calibrated risk, with an explicit
   abstention-risk target. `ask` must name the missing slot and the session
   that would fill it; a vague ask is treated as abstain.
4. **Qualified answer (state/memory).** When two certified values conflict, the
   answer is `primary (or alternative) - because <premise>; <discriminating
   question> would decide`. The alternative and the question come from the
   conflicting certificates, not from the model's prose.
5. **Type-constrained rendering (decoding constraint).** The final surface is
   generated *from the certificate's typed value*, not by truncating the
   reader's phrase. The negative realisation result is the reason: truncation
   needs the type and the derivation, or it eats "ago" and "each way".

## Novelty versus prior work

- AAP (super-memory finding 08/README) had four acts but no certificate and no
  calibration; CCSQA replaces its support graph with typed certificates.
- CEA tried to certify admission with a conjunction; CCSQA certifies the
  *answer*, and lets the level choose the act instead of requiring all levels.
- [TriCal (2612.11321)](https://arxiv.org/abs/2612.11321) jointly calibrates
  sampling and prediction sets for open-ended generation;
  [SHIFT-JEV (2610.34329)](https://arxiv.org/abs/2610.34329) certifies
  abstention under distribution shift with learn-then-test. Neither produces a
  structured qualified answer from conflicting certified premises.
- [ProbeGuard (2610.07570)](https://arxiv.org/abs/2610.07570) certifies
  abstention from how consensus formed; CCSQA uses premise provenance rather
  than vote trajectories, and answers instead of only abstaining.
- JAME is the evaluation; CCSQA is the policy that consumes its triple.

## Expected step change and falsifiable predictions

**Claim:** judge accuracy rises from .522 to **>=.62 at coverage >= .60**,
utility rises >= .15 over forced answering, and EM falls by at most 1 point.

- **P1 (certificate predicts).** With derivation-typed levels, judge accuracy
  is monotone in level with an AUC >= .75. *Falsified if* the ordering inverts
  again or AUC < .60 (the current support tiers fail this).
- **P2 (qualification is judged right).** When the primary is wrong but the
  alternative is right, the qualified answer is judged correct in >=50% of
  cases. *Falsified if* <25%.
- **P3 (no EM sacrifice).** EM is within 1 point of forced answering.
  *Falsified if* the drop exceeds 2 points (AAP dropped 2.3 on heldout).
- **P4 (ask is actionable).** A named missing slot raises the follow-up answer
  rate by >=15 points over a generic abstention. *Falsified if* <5.

## Residual

- The calibrator does not exist yet; P1 is the make-or-break and the measured
  support-only tiers already fail it.
- The independent judge is an LLM proxy, not the official judge; judge variance
  can exceed the claimed deltas (JAME's error bound is .095).
- Qualified answers may be scored as wrong by an exact-match scorer even when a
  judge accepts them; the dual report is honest but the product decision is not
  settled.
- Synthetic corruption may not match real LME failure modes, so calibration
  could be optimistic.
- The utility weights are a choice; AAP's positive utility and negative EM show
  how much the choice matters.
