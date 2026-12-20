# Grounding is not verification

## Claim

An answer that appears in the retrieved evidence is not thereby correct. On
Rebar's saved rows the prediction is found in its own cited spans 70.5% of the
time while the gold answer is found there only 34.4%: the reader is mostly
grounded, and often grounded in the wrong place. Grounding should be a
necessary condition in a verifier, never the verdict. A correct answer needs
support from at least two independent representations of the evidence, or an
explicit compatibility check against the question's demand.

## Mechanism

- Relevance is item-level; answering needs a set that jointly establishes the
  facts, relations, temporal conditions and state constraints of the question
  (BiDE-Mem). A grounded span satisfies none of that by itself.
- Evidence coverage proxies (Gold Hit, Turn Hit) are necessary but not
  sufficient: in BFR's delivery-time example each date alone has Gold Hit 1 and
  neither yields the five-day answer; only the pair does.
- Evidence recall and downstream accuracy rank systems differently, so a
  selector that preserves answer-bearing turns can still leave the reader
  unable to use them (CoRA-Bench).
- The delivered context may not contain the gold turns at all; leaderboard
  rows are not an audit of what was read (2612.25039).
- Final answer selection over multiple trajectories should compare
  *candidate-level evidence representations*, not raw trajectories or answer
  strings (STEC). Grouping by normalized answer identity is itself a cheap
  equivalence step.
- Repair works when a verifier has a precondition that must hold afterwards
  (DGMA); a verifier that only checks "is this text in the context" has no
  power to reject a wrong copy.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| Local probe, 241 rows with evidence spans | Gold answer present in cited evidence 34.4%; prediction present 70.5%; EM 23.2%. |
| Local probe, 67 of those with an independent judge label | Error 22.7% when gold is in evidence vs 60.0% when it is not; error 55.3% when the prediction is in evidence vs 37.9% when it is not (base 47.8%). |
| Local probe, joint EM | gold-in and pred-in: EM .630 (n=73); gold-in only: 0 (n=10); pred-in only: 0 (n=97); neither: .164 (n=61). |
| Local probe, gate simulation | Requiring gold-in and pred-in keeps 19/67 at precision .895 (recall 17/35 correct); gold-in alone keeps 22/67 at .773; either keeps 41/67 at .415; no gate is .522. |
| 2611.32088 BiDE-Mem | Retrieval coverage 93.68% with 85.26 accuracy (Mnemis); ReadAgent 99.87% prompt coverage with 74.48 accuracy; combined oracle evidence recovers 54.8% of valid initially wrong cases. |
| 2610.09348 BFR | LME-S judged 72.4 -> 82.2; Turn Hit 91.4; a hit does not establish sufficiency. |
| 2611.10238 CoRA-Bench | Dense retrieval 0.993 answer-bearing-turn recall on LME at 64K, yet method rankings differ between evidence recall and accuracy. |
| 2612.25039 | A text matcher found none of one PersonaMem-v2 category's 509 dev gold turns in the delivered context. |

## Recurring pattern and effect sizes

- Evidence presence buys 20-40 points of error reduction (60.0% -> 22.7% here),
  but the joint condition buys precision .895 vs .522 for the same reader.
- Pred-in-evidence alone is anti-informative: the reader's citation is a
  plausible-span detector, not a correctness detector.
- The oracle intervention in BiDE-Mem recovers only 54.8% of errors, so even
  perfect evidence leaves a large reader-side residual.

## Contradictions and limits

- The 67-case judge subset is small; per-cell EM numbers on 241 rows use EM,
  not the independent judge.
- `pred_in` is measured against *cited* spans, not all retrieved context: the
  system may cite what it used, so this measures citation self-consistency
  rather than availability.
- Lexical containment underestimates paraphrase, so gold-in is a lower bound.
- On another sample, gold-in-evidence may correlate with correctness more
  strongly; the direction of the pred-in effect is the robust part.

## Transfer to Rebar

**Organ:** extend the echo gate from "value came from the user's words" to
`support_views(value) >= 2`, where the views are the verbatim span, the
ledger/claim record, and the session-level text. A single view is a citation;
two views are a verification. Add a demand-compatibility check (does the value
have the type the question asks for: date, count, duration, entity, preference)
and a conflict check (does another retrieved record state a different value for
the same slot?).

**Expected effect:** the joint gate raises answer precision from .522 to .895
on the probe subset at the cost of recalling 17 of 35 correct answers. That
cost is the thing to fix with a repair path, not by loosening the gate.

**Risks:** two views can share an extraction error (both derived from the same
imprint); prefer one verbatim and one structured view. A gate that only ever
abstains lowers coverage, so pair it with the rescue policy in finding 01.
