# 01 - Manufacture widens the pool but not its selectability

## Claim

On the LME-S evidence sessions, a typed multi-view generator produces the exact
gold answer somewhere in its pool for **51.4%** of the 500 cases, including
56.4% of multi-session and 57.7% of knowledge-update. Yet a rule-based
lexical/type prior selects it in the top 25 for only **9.8%**. Manufacturing does
not fail at the answer algebra; it fails at **operand binding and typed
scoring**. A pool that is richer is worth nothing unless the candidate carries
the type certificate of the program that produced it.

## What was measured

Prototype: `research/prototypes/super-gap-lme-formation/frb.py`.
The LongMemEval oracle file contains only the evidence sessions (1.90 sessions
per case; `haystack_session_ids` equals `answer_session_ids` for all 500), so
there is one arm: formation given the right sessions. This isolates formation
from retrieval by construction.

Candidate views: span (sentences, clauses, entities, list items), window
(answer-shaped n-grams from sentences with >= 2 question terms), render (quote
strip, abbreviation expand/contract), numeric (atoms and sum/deduped-sum/count/
max/min/diff over authority- and relevance-filtered subsets), set (enumeration
union), version (earliest/latest), temporal (pairwise day differences,
since-question duration, dates), count (distinct entities).
Matching is strict answer-level equality after the harness normalization
(`longmemeval_run.norm`), numeric equality within .51 of the same unit, date
equality, or token-F1 >= .8 for long golds. The gold is used only for scoring
after the pool is frozen.

| Generator | mean candidates | exact pool recall | r@1 | r@5 | r@10 | r@25 |
|---|---|---|---|---|---|---|
| views without window | 1482 | .464 | .032 | .060 | .080 | **.118** |
| views with window (v3) | 1844 | **.514** | .032 | .058 | .070 | .098 |

Per type, v3:

| Type | n | pool recall | r@25 | verbatim rate |
|---|---|---|---|---|
| temporal-reasoning | 133 | .481 | .218 | .278 |
| multi-session | 133 | **.564** | .038 | .376 |
| knowledge-update | 78 | .577 | .090 | .744 |
| single-session-user | 70 | .600 | .100 | .814 |
| single-session-assistant | 56 | .554 | .018 | .554 |
| single-session-preference | 30 | **.000** | .000 | .000 |

Verbatim rates are the gold string appearing in the same evidence. The
manufactured pool beats verbatim on the two non-extractive blocks
(multi-session +.19, temporal +.20), ties single-session-assistant, and
under-recovers the short verbatim golds of knowledge-update and single-session-
user because the span extractor does not produce multi-word noun phrases.
Adding the window view raised pool recall .464 -> .514 but *lowered* r@25
.118 -> .098: more supply, worse selection. Preference is a total miss - the
generator has no rubric view.

## The binding ablation

Prototype: `bind.py`, 32 money-answer cases (dev = first 40% by qid hash,
test = rest). Operands are selected by a rule, then a fixed operator set
(sum, deduped sum, max, min, count, latest, max-min) is applied. Pool recall is
"gold equals some operator output"; prior is "the operator chosen from question
shape is right".

| Rule | all-32 pool | all-32 prior | test-20 pool | test-20 prior |
|---|---|---|---|---|
| all amounts | .281 | .125 | .350 | .100 |
| user-stated | **.594** | .281 | **.750** | .300 |
| user + dedupe | .594 | .281 | .750 | .300 |
| user + sentence relevance | .562 | **.344** | .600 | .300 |
| user + session relevance | .562 | .344 | .600 | .300 |
| object-phrase relevance | .000 | .000 | .000 | .000 |
| category expansion | .000 | .000 | .000 | .000 |

**Authority (who stated it) is the strongest single binder** (+31 points of pool
recall over all amounts). Topical filtering trades a little pool for a better
operator prior. Object-phrase binding and session-level category expansion fail
outright: the nearest-noun heuristic is noise, and expanding to a whole session
pulls in every distractor amount. Dedupe does not move these cases because the
authority filter already removes most duplicate mentions.

## Negative results

- **Surface-form typing does not buy selectability.** On 100 cases, filtering the
  pool by expected answer form cut candidates 2118 -> 659 but left r@25 at .20
  and lowered pool recall .52 -> .39. Typing must come from the operator, not
  the string.
- **Counterfactual stability is not a correctness signal at this binding
  quality** (`dar.py`): leave-one-out ablations of the operand set give AUC .44
  for correctness, and ablations land on gold 7.1% of the time against a 23.2%
  base rate. Cross-binding agreement gives AUC .47. Removing an operand usually
  makes the answer worse, not better. See `06-negative-results.md`.

## Why it matters

The current fused pool has .178 gold recall and emits .7% of it. This probe says
a richer generator reaches .514 exact recall on the same sessions, and .564 on
multi-session, where the system currently gets .098 EM. The gap between .514 and
.098 is not a supply problem; it is a scoring problem. It also bounds the payoff
of a selector: a perfect ranker over this pool is worth .514 EM, and a realistic
typed ranker between .10 and .51.

## Contradictions and limits

- Strict matching undercounts: a gold embedded in a longer correct sentence is a
  miss here even though a compressor could recover it.
- The prior is a hand-written rule set, not a trained ranker. Sibling finding 06
  measures what a learned listwise ranker can do; this probe only bounds the
  pool.
- The binding ablation's 32 money cases are too few for per-type claims, and
  the dev/test split is by hash, not by type.
- r@k is computed over a candidate list ranked by a prior that was written in
  this session; it is a lower bound on a trained ranker, not a ceiling.

## Falsifiable predictions

1. A typed ranker trained on saved rows (features: operator type, operand
   authority, program depth, view agreement) reaches r@10 >= .25 on this pool.
   If it stays below .15, the pool's extra recall is not exploitable and the
   manufacture route is dead.
2. Adding a rubric view for preference raises that block's pool recall from 0
   to >= .5; if the rubric view adds candidates but recall stays under .2, the
   golds are not derivable from the profile.
3. Authority-filtered operand binding beats object-phrase binding on 100
   held-out numeric cases by >= 15 points of pool recall.
