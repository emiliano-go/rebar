# Candidate 1 - Witness-adjudicated multi-view answering (WAMVA)

Bench: LME. Status: partial prototype (the certificate audit and the answer
realisation are measured; the adjudicator and the active-discrimination loop
are designs).

## The failure it is built from

Multi-view answer generation is the strongest *supply* lever in the super
program, but this pass's 500-row run with `REBAR_MULTIVIEW=1` shows it is a
supply win that selection spends: end-to-end EM .2660 / F1 .3538 / judge .3638
versus the saved baseline .2617 / .3497 / .3574 - only +0.4 EM and +0.6 judge
points. The trace explains why:

| quantity (426 joined answerable rows) | value |
|---|---|
| gold in the multi-view candidate pool | **.383** (fused pool was .178) |
| gold among *verified* candidates | .366 |
| base answer correct | .312 |
| selected answer correct | **.286** (selection costs 2.6 points) |
| rows where a correct candidate existed but was not chosen | .096 |
| counterfactual max-authority selector | .167 |
| counterfactual max-support selector | .204 |
| reader-only selector | .312 |

Per-view precision: reader .45 (n=259), synthesis .82 (n=11), state .28 (n=71),
planned .25 (n=60), aggregate .18 (n=34), elapsed .15 (n=34), role .18 (n=94),
**ledger .04 (n=189)**, episodic .07 (n=15), consensus 0 (n=3). The ledger view
emits the most candidates after the reader and is almost always wrong, yet
184/189 of its candidates carry a verified verdict. Selection by authority is
worse than doing nothing, and the verification verdict carries almost no
information.

But two measurements in this pass say the *selection* premise is wrong:

1. **Agreement is not independence, and support is not authority.** Tiers built
   from archive support multiplicity do not order by independent-judge
   accuracy: T0 (multi-session support) .40, T1 (single) .59, T2 (no support,
   type-correct) **.74**, T3 (type mismatch / empty / invented) .40. Under EM
   the order is different again (T1 .405 > T0 .351 > T2 .133 > T3 .112). A
   certificate that counts agreement without knowing *why* the witnesses agree
   is not a certificate.
2. **Surface realisation without a derivation loses.** Truncating answers to
   the question's type ("2 months" -> "2", "3 days ago" -> "3 days", "stay on
   Oahu" -> "Oahu") changed 13 rows: 3 gains, 10 losses, EM .2830 -> .2681. The
   one gain was the only case where the removed words were a frame, not part of
   the value.

## Mechanism

1. **Witness ledger (state/memory).** Every view emits witnesses
   `(value, view, derivation, premise ids, span, confidence)`. Premises are
   ledger entries (a session turn, a dated statement, a computed aggregate),
   each with event/ingest/consumer clocks and authority. Two witnesses that
   cite the same premise are *one* witness with support 1, not two.
2. **Adjudicator (learned small model).** A 3M-arm scorer ranks
   (view, demand type, derivation kind, premise independence, clock state) by
   P(witness is correct), trained on synthetic corruptions of archives where
   the answer is known by construction. It never sees benchmark answers.
3. **Discriminating acquisition (retrieval/planning).** On disagreement, compile
   a plan for the *minimal separating evidence*: the session where the state
   changes, the date boundary between two events, the row where the count
   differs. Re-read only that evidence with the view that can consume it.
   Disagreement becomes an information request, not a vote.
4. **Certificate (proof).** A certificate closes when every premise is checked
   against the archive, the derivation type matches the question's demand, and
   no unchecked alternative remains. Conflict yields a qualified certificate;
   a missing premise yields an open frontier with its id.
5. **Constrained rendering (decoding constraint).** The answer surface is
   generated from the certificate's typed value under a type grammar. The
   measured realisation failure is the reason: the frame/unit distinction must
   come from the derivation, not from a regex over the reader's phrase.
6. **Commitment (state).** Answer a closed certificate, qualify a conflicting
   one, ask for an open one, abstain on none.

## Novelty versus prior work

- [DGMA (2612.21999)](https://arxiv.org/abs/2612.21999) treats multi-view
  agreement as an error stratifier; WAMVA collapses agreement by premise and
  treats disagreement as a query.
- Self-consistency and semantic entropy count samples/clusters; neither
  represents why two samples agree.
- [ProbeGuard (2610.07570)](https://arxiv.org/abs/2610.07570) reads process
  features of consensus formation; WAMVA reads the premise set of each
  witness, which is a stronger object than the vote trajectory.
- [PAGR (2609.06127)](https://arxiv.org/abs/2609.06127) separates certified
  knowledge from learned ranking with a sheaf-theoretic consistency measure;
  WAMVA adds active acquisition and an answer commitment.
- [SPLIT (2610.23255)](https://arxiv.org/abs/2610.23255) allocates test-time
  compute between samples and verification under imperfect verifiers; WAMVA's
  allocation is per disagreement and uses premise overlap rather than a
  difficulty prior.
- CEA's conjunction failed on coverage; WAMVA does not require every level to
  pass, it lets the weakest level route the next action.

## Expected step change and falsifiable predictions

**Claim:** WAMVA lifts LME EM from .2617 to **.38-.42** and the independent
judge from .522 to **.58-.62**, with >=35% of answerable rows certificate-closed
at judge accuracy >= .80.

- **P1 (closed certificates are right).** Judge accuracy on closed rows is
  >= .80 and coverage is >= 35% of answerable rows. *Falsified if* closed-tier
  judge accuracy <= .55 or coverage < 15%.
- **P2 (premise collapse matters).** Collapsing shared-premise agreement
  changes the witness ranking on >=15% of multi-witness rows, and judge
  accuracy on those rows improves by >=8 points. *Falsified if* the ranking
  changes on <5% or the change is net negative.
- **P3 (discrimination resolves).** Active acquisition resolves >=20% of
  2-witness disagreements with >=70% precision. *Falsified if* precision
  <= 50%.
- **P4 (rendering).** Certificate-typed rendering gains EM on rows where the
  reader's phrase contains the value plus a frame, without losing rows where
  the phrase is the value. *Falsified if* net EM is negative again.

## Residual

- The adjudicator and the acquisition planner do not exist yet; only the
  audit and the realisation were run.
- The audit's judge cells are small (n=5/39/19/50); the T2 > T1 inversion is
  not significant, only pointed.
- The archives used for support are the saved per-row session docs, so a
  witness's "premise" is a session, not a ledger entry; the real ledger has
  finer premises and may behave differently.
- Multi-view selection was measured in a 500-row run, but the per-view trace
  was not available for offline analysis, so no view-level decomposition was
  possible here.
- The independent judge is an LLM proxy; preference-type rows are EM 0 and
  judge .70, which is exactly where the choice of metric decides the verdict.
