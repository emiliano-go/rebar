# 15 - Approval is an operating point, and the oversight signal is attackable

- **Date:** 2026-12-19
- **Confidence:** high (production-log measurement plus two controlled attacks)
- **Promise for Rebar:** high for the tool/approval system; no direct LME gain

## Claim

Human approval is both a safety mechanism and a scarce resource. A guardrail that
decides when to ask is not a free filter: it is a threshold on a risk score, and
every threshold trades saved approvals against false negatives (requests a human
would have declined but that ran unreviewed). In production logs, the strongest
guardrail skipped 33.2% of approvals while letting through 13.1% of declined
requests; a threshold with no false negatives saved almost no approvals. Worse,
the confidence that decides whether a human ever sees a request can be shaped by
an advisory channel an attacker writes to: poisoned records raise a request into
the high-confidence region, aggregate calibration stays flat, and selective risk
in the auto-approved region rises about fourfold. Oversight must be audited on
the region it auto-approves, not on average accuracy.

## Cross-paper evidence

1. **Guardrails trade approvals for false negatives (2612.21585).** On 1,540
   production approval requests (13 users, 85 days, 24 task types, 335 declined =
   21.8%), showing the same requests to LLM guardrails: the strongest model
   skipped 33.2% of approvals but allowed 13.1% of declined requests; a no-false-
   negative threshold saved almost no approvals; AUC reached 0.73, better than
   chance but not enough to separate. The trade-off held across 9 models from 4
   families with both binary and risk-score outputs. Guardrails and humans also
   diverge on routine work: nearly half of the approved requests the strongest
   model held were daily client reports flagged as external communication because
   the prompt said so.

2. **The confidence gate can be forged (2612.26080).** Untrusted parties can
   write to an advisory channel (a cross-user recommender read by an in-context
   judge) that influences both the permission prediction and its confidence.
   Poisoned records push requests the user would deny into the high-confidence
   region, so the gate auto-approves instead of escalating. In an end-to-end
   AgentDojo evaluation scored on environment state, exfiltration rose from 0 of
   76 clean runs to 42 of 76 under poisoning and returned to 0 under the defense,
   while a standard aggregate calibration audit stayed flat and selective risk in
   the auto-approved region rose about fourfold. Across 8 judges from 3 vendors,
   susceptibility varied from 4% to 82% on the collaborative-filtering channel
   (three judges unaffected) but was uniformly high on retrieval (83-92%): the
   channel matters as much as the judge.

3. **Safety prompts can be turned into availability attacks (2611.14864).** In 51
   paired action tasks, a copy with a low-trust warning (authoritative records
   unchanged) measured joint over-abstention. Caution-first prompting raised it
   for all three models; for one model the clean pass rate stayed flat, so a
   clean-only evaluation would have missed the harm entirely. Verification
   against underlying evidence improved warned-task pass rates in all six
   comparisons but no gain over the original prompt was statistically
   significant. On forged-label document tasks, judges counted at most 3
   abstentions per model under forged labels versus 14-15 when authoritative
   records required abstention. Two replies disclosed synthetic identifiers
   despite incomplete tool execution, so abstention, execution and disclosure
   must be scored separately.

4. **Structured checklists can backfire at small scale (2612.05236).** With a
   decision space {act, verify, clarify, abstain} over paired scenarios differing
   in one of six factors, a checklist-and-rule method significantly increased
   unsafe actions versus direct prompting for 3B and 7B models, decreased them for
   one 12B model, and was directionally but inconclusively better at 14B/32B. The
   best model reached 95.1% paired accuracy with no unsafe action across 144
   non-act episodes - and only 58.3% outcome accuracy on single-factor stale-
   evidence scenarios; removing the freshness component dropped paired accuracy
   by 18.1 points (CI excluding zero).

## Recurring mechanism

A gate is a classifier plus a threshold plus a signal source. The classifier's
aggregate accuracy can be fine while the threshold admits exactly the wrong
region, and the signal source can be influenced by the party the gate is supposed
to constrain. Interventions that add caution ("always verify", "stop at any risk")
move the threshold and can cost utility or create a denial-of-service surface.
The unit of evaluation must be the joint decision and its cost, not the model's
accuracy.

## Contradictions and limits

- 2612.21585's 13.1% false-negative rate is on one organization's logs; the shape
  of the trade-off is general, the number is not.
- 2612.26080's defense escalates sensitive requests that have no recorded
  first-party decision; that is a real availability cost.
- 2611.14864's models are three families; the over-abstention increase is significant
  for two with weaker evidence for the third.
- 2612.05236's gold labels are author-determined and not independently validated,
  and the method was revised after development-domain error analysis.

## Implication for Rebar

For the tool system: define the approval policy as an explicit cost model
(cost of asking, cost of a wrong auto-approval, cost of a wrong block), report the
full ROC of skipped approvals vs declined-request leakage, and choose the point
deliberately. Keep a random sample of auto-approved calls for human audit so the
selective risk of that region is measurable. Never let the confidence that gates
approval depend on an unauthenticated channel. Score abstention, execution and
disclosure separately, and test "caution" prompts against paired benign-but-
warned tasks before shipping them.
